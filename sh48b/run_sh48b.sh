#!/bin/bash
# run_sh48b.sh (5 Dec 2026): sh48b = the sh47 design at 3 billion parameters, from update 0, on a vast.ai pod (one A100 40 GB, 32 GB container
# disk, a rented vast.ai pod). User, 4 Dec: "do this. on my model plus the rest of the optimisation. make the model 3 billion param.
# on 18 layer, with a memory at layer 4, 8 and 1[2]" ("this" = the readers keep only the row versions, not laid-out copies of the table).
# Model: d_model 3,584, 18 layers, expert hidden width 2,496 (2,996.6M parameters), memories written at layers 4, 8 and 12 (read by 4 / 4 / 6
# layers); everything else is sh47r's command line (run_sh47r.sh) unchanged: window 64, 6 heads x 384 rows x 128, a copy every 8 tokens,
# lr 1.25e-4 after 500 warm-up updates, same data mix, 8-bit AdamW, whole model bf16, and (unlike sh48) sh47r's UPDATE BATCH: 245,760
# tokens per update, so 40,690 updates = 10B tokens. Micro-batch 2,048 tokens x 120 (sh47r: 4,096 x 60; the 3B model needs the smaller
# micro-batch to leave room for the needle), so the expert balancer, which steps once per micro-batch, steps twice as often per token.
# Code: gqa49 = sh47r's code (gqa45 / gqa47a) + the seven speed switches of 3 Dec (gqa48) + slotkern_cuda_vr.py (4 Dec).
# Switches: KV_CUDA KV_FC KV_SNAP16 KV_GACC KV_ADJ KV_FUSE KV_ROPETAB = 1 and KV_VREAD (default 2: the table's copies exist only while they
# are read; between forward and backward only the row versions are kept; loss and gradients bitwise those of KV_VREAD=0).
# Where things live: data on the DISK (/workspace/memprobe/data, 14 GB); the rolling checkpoint (12 GB) on the RAM disk (/dev/shm/ckpt_sh48b):
# the 32 GB disk cannot hold it beside its .tmp, and a hard link in the needle queue needs the same file system.
# sh48b (5 Dec 2026) = sh48 restarted from update 0 with HALF its update batch, i.e. sh47r's 245,760 tokens per update (user, 5 Dec: "restart with the batch two time smaller"); everything else is sh48's. Derived from the sh48 script of the same name.
# So at equal UPDATES sh48b and sh47r have seen equal tokens: the 500-update warm-up, the gate clamp (until update 6,250) and every
# other setting counted in updates now mean the same tokens as in sh47r. 40,690 updates = 10B tokens; low-bit training from update 32,552.
set -u
: ${RELIFT:=0}
: ${TAG:=sh48b} ${TPM:=2048} ${ACCUM:=120} ${TOKENS:=1e10} ${STAGES:=128,256,512,1024} ${LOGEV:=5} ${CKEV:=50} ${BKEV:=0}
: ${CKDIR:=/dev/shm/ckpt_sh48b} ${BKDIR:=/workspace/memprobe/bank_sh48b_unused} ${LOG:=/workspace/memprobe/$TAG.log}
# Refuse to train on missing data (the guard stops after 3 fast exits); jarvispc can send it again with kvu/pod_sync_sh48b.sh.
nsh=$(ls /workspace/memprobe/data/shard_*.npy 2>/dev/null | wc -l)
if [ "$TAG" = sh48b ]; then need=87; else need=2; fi   # a smoke (another TAG) may run while the data is still arriving; the real run needs all of it
if [ "$nsh" -lt $need ] || [ ! -e /workspace/memprobe/data/docindex.npz ]; then echo "=== $(date -u +%FT%TZ) data incomplete ($nsh of 87 shards, need $need): not started ===" >> $LOG; exit 3; fi
# The real run must be 245,760 tokens per update (sh47r's); a smoke uses another TAG and a small ACCUM.
if [ "$TAG" = sh48b ] && [ $(( TPM * ACCUM )) -ne 245760 ]; then echo "=== $(date -u +%FT%TZ) TPM x ACCUM = $(( TPM * ACCUM )), not 245760: not started ===" >> $LOG; exit 3; fi
export MEMPROBE_ROOT=/workspace/memprobe MEMLM_MOD=memlm_sh
export TIKTOKEN_CACHE_DIR=/workspace/memprobe/tiktoken_cache
export KV_DETACH=1 KV_WQ=0 SLOT_ROPE=1 SLOT_ROPE_FRAC=0.5
# ALLOC_CONF: torch's card-memory allocator. With the default alone the 3B trainer held 30.1 GB at 2,048 tokens per micro-batch although it
# needs about 25.6 (cached blocks from the four sequence lengths), which left the needle (10.5 GB) no room; a garbage-collection
# threshold makes the allocator give unused cached blocks back before it grows past that share of the card.
# Measured 4 Dec (fresh 60-update trial, 2,048 tokens per micro-batch): 0.68 holds the trainer at 27.0 GB, peak 28.2 GB, no errors.
: ${ALLOC_CONF:=expandable_segments:True,garbage_collection_threshold:0.68}
export PYTORCH_CUDA_ALLOC_CONF=$ALLOC_CONF
export OMP_NUM_THREADS=8
export KV_CUDA=1 KV_FC=1 KV_SNAP16=1 KV_GACC=1 KV_ADJ=1 KV_FUSE=1 KV_ROPETAB=1 KV_VREAD=${KV_VREAD:-2}
# torch's NVRTC wrapper (used by the CUDA scan kernel) wants CUDA_HOME/include; the cu126 wheel keeps headers in nvidia/cuda_runtime (probe42 failed here).
if [ -z "${CUDA_HOME:-}" ]; then
  CH=$(/workspace/memprobe/.venv/bin/python3 -c "import nvidia,os; b=list(nvidia.__path__)[0]; c=[os.path.join(b,d) for d in ('cu13','cuda_runtime') if os.path.isdir(os.path.join(b,d,'include'))]; print(c[0] if c else '')" 2>/dev/null)
  [ -n "$CH" ] || { CH=/workspace/memprobe/cuda_home; mkdir -p "$CH/include"; }
  export CUDA_HOME=$CH
fi
: ${WORLD:=1}
export WORLD_SIZE=$WORLD MASTER_ADDR=127.0.0.1 MASTER_PORT=${MASTER_PORT:-29548}
cd /workspace/memprobe/gqa49 || exit 3
echo "=== $(date -u +%FT%TZ) launch run_sh48b.sh (vast pod, A100 40 GB, $WORLD rank, LR 1.25e-4, d_model 3584, 18 layers, expert width 2496, memories at 4,8,12, gqa49, KV_VREAD=$KV_VREAD, alloc $ALLOC_CONF) RELIFT=$RELIFT TAG=$TAG TPM=$TPM ACCUM=$ACCUM STAGES=$STAGES ===" >> $LOG
pids=()
for r in $(seq 0 $((WORLD-1))); do
  if [ $r -eq 0 ]; then out=$LOG; else out=${LOG%.log}.rank$r.log; fi
  rm -rf /workspace/memprobe/ti_cache_${TAG}_r$r; mkdir -p /workspace/memprobe/ti_cache_${TAG}_r$r
  RANK=$r LOCAL_RANK=$r TORCHINDUCTOR_CACHE_DIR=/workspace/memprobe/ti_cache_${TAG}_r$r /workspace/memprobe/.venv/bin/python3 -u train_sh.py --tag $TAG --amp bf16 --moe 1 --n_exp 4 --top_k 2 --compile 1 --d_model 3584 --layers 18 --heads 2 --dk 48 --dv 64 --lanes 1 --d_ff 2496 --n_slots 96 --slot_hard 1 --slot_hard_gate 0 --gate_init 0.42 --sh_gate_floor 0 --scan_chunk 256 --buf_stride 1 --kv_window 64 --kv_dim 128 --kv_heads 6 --tk_nq 1 --kv_nowin_from -1 --sh_pos 0 --sh_rel 0 --sh_rope 3 --sh_rope_frac 0.5 --sh_rope_wmin 6.2832 --sh_rope_wmax 47124 --sh_wq 1 --sh_wq_std 0 --sh_wq_sign -1 --sh_fr 32 --sh_frtok 0.6 --sh_frmax 2.0 --sh_vnorm 0 --sh_wq_detach 1 --sh_occbin 1 --sh_rsharp 2 --kv_nq 4 --sh_write 12 --sh_writes 4,8,12 --sh_heads 6 --sh_slots 384 --sh_kdim 128 --sh_dv 128 --sh_nq 4 --sh_stride 8 --sh_qbits 0 --sh_qgroup 16 --qat_bits 3 --qat_start_frac 0.8 --sh_enc_write -1 --comp_nb 5 --xbus 0 --comp_off 1 --tksel 1 --tksel_dk 32 --sel_heads 0 --gist_seed 20260905 --pre 2 --vocab 50304 --emit_ckpt 1 --kdecor 0 --krep 0 --krep_tau 0.85 --wbud 0 --lane_clamp 2.0 --lane_clamp_until 6250 --tokens $TOKENS --relift $RELIFT --relift_lr0 5e-5 --lr 1.25e-4 --warmup 500 --sched wsd --decay_frac 0.2 --stages $STAGES --ramp_frac 0.03 --p_synth 0.0 --p_synth_lo 0.0 --p_synth_hi 0.0 --p_synth_start 0.0 --p_synth_ramp 0.15 --ans_w 1 --stage_weight 1 --p_free 0.05 --tok_per_micro $TPM --accum $ACCUM --cap 2.0 --ce_fused 1 --log_every $LOGEV --eval_every 100000000 --eval_bs 1 --opt8bit 1 --ckpt_every $CKEV --ckpt_dir $CKDIR --bank_every $BKEV --bank_dir $BKDIR --tbias 2.0 --p_broad 0.10 --long_frac 0.50 --p_tasks 0.6 --p_mqar 0.2 --task_mix keyed_span:2,updated:1,tagged:1,list:1,multihop:1,reverse:1,pred:1,factgen:4 >> $out 2>&1 &
  pids+=($!)
done
echo "${pids[@]}" > /workspace/memprobe/$TAG.pids
wait -n; rc=$?
echo "=== $(date -u +%FT%TZ) one rank exited rc=$rc; stopping the others: ${pids[@]} ===" >> $LOG
for p in "${pids[@]}"; do kill $p 2>/dev/null; done
wait
exit $rc
