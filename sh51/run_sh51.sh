#!/bin/bash
# run_sh51.sh (27 Dec 2026): sh51 = dense 32-layer 1.30B memory LM (code gqa57), memories written at layers 14 / 19 / 25,
# per-fact soft read gate (--sh_rgate 1), fp32 master weights (--master32 1), bf16 compute, 8-bit AdamW.
# Data: FineWeb-Edu 100B GPT-2 shards streamed into /workspace/fwe100 by fwe_fetch.py (205 shards, each token once,
# held-out docs of /data/shard_0000.npy dropped), full 1024-token windows only (--stages 1024).
# Batch 737,280 tokens/update (2x sh50): TPM=4096 (default, 180 micro-batches, 24.3 GB peak, ~12,100 tok/s) or TPM=6144
# (120 micro-batches, 30.2 GB, ~12,740 tok/s, leaves ~8 GB: only if the needle loop fits beside it), lr 3.75e-4 (3x sh50), warmup 500,
# wsd with the cosine decay over the last 80% to 10%, 20e9 tokens (27,126 updates), checkpoint every 250.
# Memory/window settings are sh50's (run_sh50i.sh); MoE, curriculum and QAT flags dropped (dense, 1024 only, qat off).
# 27 Dec 2026 (user: "make it 2 query", both window and memory; "widen FFN to stay 1.3B"): --kv_nq 2 --sh_nq 2 --sh_stride 16
# (16-token read blocks x 2 queries = the 32 queries per block the grouped reader needs; with --sh_wblock 32 the snapshots are
# bit-identical to stride 8's, tested) and --d_ff 5760: 1,302.4M parameters (was 4 + 4 queries, d_ff 4224, 1,298.0M: run_sh51_nq4.sh).
# Speed (27 Dec, user: "make it go faster"): KV_FUSE=1 (one product for the projections that read a layer's input) and
# KV_ROPETAB=1 (rotation tables once per forward): 14,800 -> 15,700 tok/s; max-autotune and TPM 8192 gave nothing.
# 28 Dec: code gqa57m = gqa57 + three speed forks (compiled read glue, Triton sliding-window kernel KV_SWIN=1, fused snapshot
# allocation + stride-16 scan): 15,450-15,740 -> 17,100-17,240 tok/s alternating; loss within 2e-5, grads within init sensitivity.
# 28 Dec (user: "make it score the needle every 100 update"): --ckpt_every 100 (the needle loop scores every checkpoint).
cd /workspace/memprobe/gqa57m || exit 1
TPM=${TPM:-4096}; ACC=$((737280 / TPM)); [ $((ACC * TPM)) = 737280 ] && [ $((TPM % 1024)) = 0 ] || { echo "TPM must be a multiple of 1,024 that divides 737,280"; exit 1; }
export CUDA_HOME=/opt/memprobe-venv/lib/python3.12/site-packages/nvidia/cu13 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
exec env MEMPROBE_ROOT=/workspace/memprobe MEMLM_MOD=memlm_sh KV_CUDA=0 POOL_CUDA=1 KV_FUSE=1 KV_ROPETAB=1 KV_SWIN=1 /opt/memprobe-venv/bin/python -u train_sh.py \
  --layers 32 --moe 0 --d_model 1536 --d_ff 5760 --sh_writes 14,19,25 --sh_write 25 \
  --sh_signfill 1 --sh_wblock 32 --sh_rgate 1 --master32 1 --data fwe --fwe_root /workspace/fwe100 --fwe_nopen 4 --stages 1024 \
  --accum $ACC --tok_per_micro $TPM --tokens 20e9 --lr 3.75e-4 --warmup 500 --sched wsd --decay_frac 0.8 --min_lr_frac 0.1 \
  --relift 0 --qat_bits 0 --lane_clamp 0 --p_tasks 0.0 \
  --amp bf16 --ans_w 1 --bank_every 0 --buf_stride 1 --cap 2.0 --ce_fused 1 --comp_nb 5 --comp_off 1 --compile 1 --dk 48 --dv 64 --emit_ckpt 1 \
  --eval_bs 1 --eval_every 100000000 --gate_init 0.42 --gist_seed 20260905 --heads 2 --kdecor 0 --krep 0 --krep_tau 0.85 \
  --kv_dim 128 --kv_heads 6 --kv_nowin_from -1 --kv_nq 2 --kv_window 64 --lanes 1 --log_every 5 --long_frac 0.50 --n_slots 96 --opt8bit 1 \
  --p_broad 0.10 --p_free 0.05 --p_mqar 0.2 --p_synth 0.0 --p_synth_hi 0.0 --p_synth_lo 0.0 --p_synth_ramp 0.15 --p_synth_start 0.0 \
  --pre 2 --scan_chunk 256 --sel_heads 0 --sh_dv 128 --sh_enc_write -1 --sh_facts 8 --sh_fr 32 --sh_frmax 2.0 --sh_frtok 0.6 \
  --sh_gate_floor 0 --sh_heads 6 --sh_kdim 128 --sh_nq 2 --sh_occbin 1 --sh_pool 1 --sh_pool_add 43 --sh_pos 0 --sh_qbits 0 --sh_qgroup 16 \
  --sh_rel 0 --sh_rope 3 --sh_rope_frac 0.5 --sh_rope_wmax 47124 --sh_rope_wmin 6.2832 --sh_rope_sfrom 1000 --sh_rope_smul 8 \
  --sh_rsharp 2 --sh_slots 384 --sh_stride 16 --sh_vnorm 0 --sh_wq 1 --sh_wq_detach 1 --sh_wq_sign -1 --sh_wq_std 0 \
  --slot_hard 1 --slot_hard_gate 0 --stage_weight 1 --tbias 2.0 --ramp_frac 0.03 --tk_nq 1 --tksel 1 --tksel_dk 32 --top_k 2 \
  --vocab 50304 --wbud 0 --xbus 0 \
  --ckpt_dir /workspace/memprobe/ckpt_sh51 --ckpt_every 100 --bank_dir /workspace/memprobe/bank_sh51_unused --tag sh51
