# smal-memory-llm

A language model whose long-range memory is a **small, fixed-size learned slot store** instead of a key/value
cache that grows with the context. The model writes into a few hundred slots as it reads, and later tokens read
facts back out of those slots, so the memory costs the same at 1,000 tokens as at 1,000,000.

This repo holds verbatim snapshots of the code of several research runs, one folder per run. The newest is
**sh51**, a 1.3B-parameter model training now. It is research code, not a library: the comments record what was
tried, what was measured, and what failed.

## The runs

| folder | model | parameters | trunk | memories written at | data, batch |
|---|---|---|---|---|---|
| `sh51/` | sh51 (current run) | 1.30B dense | 32 layers, d_model 1536, d_ff 5760 | layers 14, 19, 25; 6 heads x 384 slots; 2 queries per head | FineWeb-Edu 100B streamed, 737,280 tokens per update, always 1,024-token windows |
| `sh50/` | sh50 | 1.38B (MoE) | 16 layers, d_model 1536, 4 experts top-2 (width 3072) | layers 6, 9, 12; 32-token block writes, sign fill; 4 queries | FineWeb-Edu, length curriculum 128 -> 1024 |
| `sh48b/` | sh48b | 3.0B (MoE) | 18 layers, d_model 3584, 4 experts top-2 (width 2496) | layers 4, 8, 12; 4 queries | FineWeb-Edu, 245,760 tokens per update, curriculum |
| `sh47r/` | sh47r | 1.47B (MoE) | 16 layers, d_model 2496, 4 experts top-2 (width 1728) | layers 5, 8, 12; 4 queries | FineWeb-Edu, 245,760 tokens per update, curriculum |
| `sh36/` | sh36 | MoE | 18 layers, d_model 2048, 4 experts top-2 (width 1408) | layers 4, 8, 12; 4 queries | FineWeb-Edu, 245,760 tokens per update, curriculum, data-parallel on 4 GPUs |
| `gqa25/` | sh25 | 734.5M (MoE) | 12 layers, d_model 2048 | layer 6 (plus an encoder memory at layer 2) | FineWeb-Edu sample-10BT, 65,536 tokens per step, on one RTX 3060 |

Each run folder holds the trainer (`train_sh.py`), the model (`memlm_sh.py` for the shared memory, `memlm_kv.py` /
`memlm_m5.py` for the language model), the kernels it imports, the needle probe (`needle_pl_lm.py`, or `needle_pl.py` in sh36 and sh47r) and the exact
shell script that launched the run (`run_*.sh`). Only the files the trainer actually imports are included; the
CUDA sources of the memory kernels are in `sh50/poolcu2/` and `sh51/poolcu2/` and are compiled at runtime.

What sh51 adds over sh50: a dense trunk twice as deep, a per-fact read gate (`--sh_rgate 1`: the gate scales each
stored fact's match score, 0.7 cosine or more counts in full), fp32 master weights with bf16 compute, 2 queries per
head, and streamed FineWeb-Edu 100B data (`fwe_fetch.py`, `fwe_stream.py`). Note: `gqa57` (sh51) also fixes a bug
in the earlier trainers, where the gradients of the parameters kept in fp32 (dim < 2: norms, biases, gates) were never
zeroed between updates, so sh36, sh47r, sh48b and sh50 stepped those parameters on a running sum of gradients.

sh47r's folder is the code as it was before an automated debugger made a small tokenizer patch to it during the run.

## Needle results

Every needle score of sh51 is in `sh51/needle_results.csv` (one row per 100 updates, described in
`sh51/needle_results.md`), and sh50's recovered scores are in `sh50/needle_results.csv`. The probe plants a 4-digit
code and asks for it 64 to 1,024 tokens later; `digits_total` counts the code's number tokens predicted right, out of 3,048.

## The sh25 model

| | |
|---|---|
| Parameters | 734.5M (output head tied to the embedding); ~527M active per token |
| Trunk | 12 layers, d_model 2048, mixture-of-experts FFN (4 experts, top-2) + 2 dense layers before the stack |
| Shared memory | written at layer 6: 6 heads x 192 slots x (128-dim key + 128-dim value), read by every later layer; plus an encoder memory written at layer 2 (96 slots); 442,368 numbers in total |
| Local attention | a 16-token rolling window in every layer, 4 K/V heads x 128, each read by 4 queries |
| Write | hard (argmax) slot address with a straight-through / detached address gradient, a learned per-token write gate and free-row preference |
| Read | cosine attention over the slots with a learned per-token read sharpness |
| Tokens | GPT-2 BPE, FineWeb-Edu (sample-10BT), 65,536 tokens per optimizer step, length curriculum 128 -> 1024 |
| Kernel | a custom CUDA slot-scan kernel (`gqa25/slotkern_cuda.py`, compiled at runtime), ~5-12x faster than the Triton version it replaced |

Lineage: sh22 (from scratch) -> sh23 (adds per-token read sharpness, branched at step 2,985) -> sh25 (adds 4 queries
per window head, branched at step 9,486). Each branch is bitwise-identical to its parent at the switch; the
conversion scripts (`convert_*.py`) re-index the optimizer state onto the new parameters.

## Layout

```
gqa25/            the model, trainer, kernels and tests for the current run
  memlm_sh.py       shared slot memory (write, read, storage quantisation)
  memlm_kv.py       slot-memory language model (built on memlm_kv_base.py / memlm_m5.py)
  train_sh.py       trainer (curriculum, retrieval-task mix, WSD schedule, checkpointing)
  slotkern_*.py     slot-scan kernels: torch reference, Triton, CUDA
  run_sh25.sh       the exact command line of the current run; run_shN.sh are the earlier arms, kept as history
  guard_sh25.sh     respawn + stall watchdog that resumes from the rolling checkpoint
  needle_pl.py      the main recall probe (fact planted N tokens back, scored against a different-fact control)
  test_*.py         kernel/model correctness tests against float64 references
kvu/              probe and analysis scripts (digit-only needle scoring with a paired bootstrap, CUDA tests, profiling)
data_prep/        FineWeb-Edu -> GPT-2 BPE uint16 shards, and the document-boundary index
```

## Running it

Requirements as used: Python 3.12, PyTorch 2.13 (CUDA 13.0), Triton 3.7, numpy, tiktoken, datasets
(`fla` is only needed for the older delta-rule mixer in `memlm_m5.py`).

1. `python data_prep/prep_data.py` (or `prep_fast.py`) to stream and tokenise the data, then `python data_prep/build_index.py`.
2. `bash gqa25/run_sh25.sh`.

For the newer runs, the `run_*.sh` in each folder is the command line; the data for sh51 is fetched by
`sh51/fwe_fetch.py`. Paths are hard-coded to the machine each run lived on (`/workspace/memprobe` on the rented GPUs)
and must be edited.

For sh25, paths are hard-coded to the machine the run lives on (`/home/paul/memprobe` for code and data, `/mnt/ssd/...` for
checkpoints); `MEMPROBE_ROOT` overrides the root in the scripts that read it. `run_sh25.sh` resumes from a checkpoint;
to train from scratch, start from `run_sh22.sh`, the last from-scratch arm.

## License

MIT + No Capture License (MITNC-1.1, SPDX `LicenseRef-MITNC-1.1`), see `LICENSE`. This is a source-available license, not an OSI open-source one.
