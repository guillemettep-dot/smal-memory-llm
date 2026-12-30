#!/bin/bash
# sh36 (2026-11-15, FROM SCRATCH on a 4 x RTX 3090 vast.ai pod). Asked: "make it 18 layer with a memory at layer 4, 8 and 12 ...
# make its update batch 4 time bigger, and put the lr ... 25 percent bigger ... make each gpu run a model, and then they just all do the update ...
# make all the memory the same size as the main is right now".
# = sh35 (code gqa36 = gqa34 + --sh_writes) with: 18 layers; three shared memories written at layers 4, 8, 12 (0-based, as sh35's write@6), each
# 6 heads x 384 slots x (128+128) with 4 read queries per head, no encoder memory; 4 GPUs, each computing 61,440 tokens per update, gradients
# averaged once per update -> 245,760 tokens per update (sh35: 61,440); lr 1.25e-4 (sh35: 1e-4); warm-up 500 updates (the same 123M tokens as
# sh35's 2,000); lane_clamp_until 25000 -> 6250 (same tokens).  Everything else is sh35's command.
# One process per GPU (WORLD_SIZE/RANK/LOCAL_RANK); if any one exits, the others are stopped by PID and this script returns its exit code.
# run_sh36b.sh (16 Nov): 2048 tokens x 30 micro-batches per GPU instead of 3072 x 20 -- the run ran out of GPU memory twice at step ~918, as soon as 1,024-token sequences started (24 GB cards). Same 245,760 tokens per update, lr unchanged.
set -u
: ${TAG:=sh36} ${TPM:=2048} ${ACCUM:=120} ${TOKENS:=1e10} ${STAGES:=128,256,512,1024} ${WARMUP:=500} ${LOGEV:=5} ${CKEV:=50} ${BKEV:=250}
: ${CKDIR:=/root/memprobe/ckpt_sh36} ${BKDIR:=/root/memprobe/bank_sh36} ${LOG:=/root/memprobe/$TAG.log}
export MEMPROBE_ROOT=/root/memprobe MEMLM_MOD=memlm_sh
export TIKTOKEN_CACHE_DIR=/root/memprobe/data/tiktoken_cache
# 16 Nov (run_sh36e): /dev/shm is mounted noexec, so the compile cache cannot live there (run_sh36d would crash on import). Keep it on disk in its own folder and empty it at each launch so it cannot pile up (/tmp had reached 11 GB over several launches).
export TORCHINDUCTOR_CACHE_DIR=/root/ti_cache_sh36; rm -rf /root/ti_cache_sh36; mkdir -p /root/ti_cache_sh36
export KV_DETACH=1 KV_WQ=0 SLOT_ROPE=1 SLOT_ROPE_FRAC=0.5
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8
export KV_CUDA=1
export WORLD_SIZE=4 MASTER_ADDR=127.0.0.1 MASTER_PORT=${MASTER_PORT:-29536}
cd /root/memprobe/gqa36
echo "=== $(date -u +%FT%TZ) launch run_sh36e.sh TAG=$TAG TPM=$TPM ACCUM=$ACCUM (4 ranks) ===" >> $LOG
pids=()
for r in 0 1 2 3; do
  if [ $r -eq 0 ]; then out=$LOG; else out=${LOG%.log}.rank$r.log; fi
  RANK=$r LOCAL_RANK=$r /root/memprobe/.venv/bin/python3 -u train_sh.py --tag $TAG --amp bf16 --moe 1 --n_exp 4 --top_k 2 --compile 1 --d_model 2048 --layers 18 --heads 2 --dk 48 --dv 64 --lanes 1 --d_ff 1408 --n_slots 96 --slot_hard 1 --slot_hard_gate 0 --gate_init 0.42 --sh_gate_floor 0 --scan_chunk 256 --buf_stride 1 --kv_window 64 --kv_dim 128 --kv_heads 6 --tk_nq 1 --kv_nowin_from -1 --sh_pos 1 --sh_pos_nfreq 8 --sh_pos_wmin 16 --sh_pos_wmax 1024 --sh_pos_scale 16 --sh_wq 1 --sh_wq_std 0 --sh_wq_sign -1 --sh_fr 32 --sh_frtok 0.6 --sh_frmax 2.0 --sh_vnorm 0 --sh_wq_detach 1 --sh_occbin 1 --sh_rsharp 2 --kv_nq 4 --sh_write 12 --sh_writes 4,8,12 --sh_heads 6 --sh_slots 384 --sh_kdim 128 --sh_dv 128 --sh_nq 4 --sh_stride 8 --sh_qbits 0 --sh_qgroup 16 --qat_bits 3 --qat_start_frac 0.8 --sh_enc_write -1 --comp_nb 5 --xbus 0 --comp_off 1 --tksel 1 --tksel_dk 32 --sel_heads 0 --gist_seed 20260905 --pre 2 --vocab 50304 --emit_ckpt 1 --kdecor 0 --krep 0 --krep_tau 0.85 --wbud 0 --lane_clamp 2.0 --lane_clamp_until 6250 --tokens $TOKENS --lr 1.25e-4 --warmup $WARMUP --sched wsd --decay_frac 0.2 --stages $STAGES --ramp_frac 0.03 --p_synth 0.0 --p_synth_lo 0.0 --p_synth_hi 0.0 --p_synth_start 0.0 --p_synth_ramp 0.15 --ans_w 1 --stage_weight 1 --p_free 0.05 --tok_per_micro $TPM --accum $ACCUM --cap 2.0 --ce_fused 1 --log_every $LOGEV --eval_every 100000000 --eval_bs 1 --opt8bit 1 --ckpt_every $CKEV --ckpt_dir $CKDIR --bank_every $BKEV --bank_dir $BKDIR --tbias 2.0 --p_broad 0.10 --long_frac 0.50 --p_tasks 0.6 --p_mqar 0.2 --task_mix keyed_span:2,updated:1,tagged:1,list:1,multihop:1,reverse:1,pred:1,factgen:4 >> $out 2>&1 &
  pids+=($!)
done
echo "${pids[@]}" > /root/memprobe/$TAG.pids
wait -n; rc=$?
echo "=== $(date -u +%FT%TZ) one rank exited rc=$rc; stopping the others: ${pids[@]} ===" >> $LOG
for p in "${pids[@]}"; do kill $p 2>/dev/null; done
wait
exit $rc
