#!/bin/bash
# run_sh47r.sh (26 Nov 2026): sh47 RESTARTED FROM UPDATE 0 on a vast.ai pod (one A100 40 GB, 32 GB container disk, no volume), tag sh47r.
# The first sh47 ran on Azure from 25 Nov 13:51 UTC to about update 1,250; the Azure machines were killed that evening and every checkpoint on
# them was lost (no copy had been made off them). User, 26 Nov: "restart sh 47 from 0".
# Same model, code (gqa45) and trainer arguments as run_sh47.sh: d_model 2,496, 16 layers, expert hidden width 1,728, memories written at layers
# 5, 8 and 12; 245,760 tokens per update, lr 1.25e-4, warm-up 500 updates, 40,690 updates = 10B tokens. What differs is where things live:
#   root /workspace/memprobe (was /home/azureuser/memprobe); data on the RAM disk; rolling checkpoint in /workspace/memprobe/ckpt_sh47r on the disk;
#   compile cache on the disk (/workspace/memprobe/ti_cache_<tag>_r0: the RAM disk is mounted noexec, compiled modules cannot be loaded from it);
#   tokenizer cache /workspace/memprobe/tiktoken_cache (filled by hand: the pod could not download it reliably); the micro-batch (TPM x ACCUM = 245,760) is what fits a
#   40 GB card and is passed in by the guard.
# The 32 GB disk cannot hold a bank of 6 GB checkpoints: kvu/needles47r.sh scores every 250th checkpoint straight from the rolling one and
# jarvispc mirrors it (kvu/mirror47r_pc.sh there).
# was: run_sh47.sh (25 Nov 2026, Azure).
set -u
: ${RELIFT:=0}
: ${TAG:=sh47r} ${TPM:=4096} ${ACCUM:=60} ${TOKENS:=1e10} ${STAGES:=128,256,512,1024} ${LOGEV:=5} ${CKEV:=50} ${BKEV:=0}
: ${CKDIR:=/workspace/memprobe/ckpt_sh47r} ${BKDIR:=/workspace/memprobe/bank_sh47r_unused} ${LOG:=/workspace/memprobe/$TAG.log}
# The training data lives on the pod's RAM disk (/dev/shm/memprobe_data, 14 GB, linked as /workspace/memprobe/data): a container restart empties it.
# Refuse to train on missing data (the guard stops after 3 fast exits); jarvispc can send it again with kvu/pod_sync47r.sh.
nsh=$(ls /workspace/memprobe/data/shard_*.npy 2>/dev/null | wc -l)
if [ "$TAG" = sh47r ]; then need=87; else need=2; fi   # a smoke (another TAG) may run while the data is still arriving; the real run needs all of it
if [ "$nsh" -lt $need ] || [ ! -e /workspace/memprobe/data/docindex.npz ]; then echo "=== $(date -u +%FT%TZ) data incomplete ($nsh of 87 shards, need $need): not started ===" >> $LOG; exit 3; fi
# The real run must be 245,760 tokens per update (the schedule arguments below assume it); the smoke uses another TAG and a small ACCUM.
if [ "$TAG" = sh47r ] && [ $(( TPM * ACCUM )) -ne 245760 ]; then echo "=== $(date -u +%FT%TZ) TPM x ACCUM = $(( TPM * ACCUM )), not 245760: not started ===" >> $LOG; exit 3; fi
export MEMPROBE_ROOT=/workspace/memprobe MEMLM_MOD=memlm_sh
export TIKTOKEN_CACHE_DIR=/workspace/memprobe/tiktoken_cache
export KV_DETACH=1 KV_WQ=0 SLOT_ROPE=1 SLOT_ROPE_FRAC=0.5
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8
export KV_CUDA=1
# torch's NVRTC wrapper (used by the CUDA scan kernel) wants CUDA_HOME/include; the cu126 wheel keeps headers in nvidia/cuda_runtime (probe42 failed here).
if [ -z "${CUDA_HOME:-}" ]; then
  CH=$(/workspace/memprobe/.venv/bin/python3 -c "import nvidia,os; b=list(nvidia.__path__)[0]; c=[os.path.join(b,d) for d in ('cu13','cuda_runtime') if os.path.isdir(os.path.join(b,d,'include'))]; print(c[0] if c else '')" 2>/dev/null)
  [ -n "$CH" ] || { CH=/workspace/memprobe/cuda_home; mkdir -p "$CH/include"; }
  export CUDA_HOME=$CH
fi
: ${WORLD:=1}
export WORLD_SIZE=$WORLD MASTER_ADDR=127.0.0.1 MASTER_PORT=${MASTER_PORT:-29548}
cd /workspace/memprobe/gqa45
echo "=== $(date -u +%FT%TZ) launch run_sh47r.sh (vast pod, A100 40 GB, $WORLD rank, LR 1.25e-4, d_model 2496, 16 layers, expert width 1728, memories at 5,8,12) RELIFT=$RELIFT TAG=$TAG TPM=$TPM ACCUM=$ACCUM STAGES=$STAGES ===" >> $LOG
pids=()
for r in $(seq 0 $((WORLD-1))); do
  if [ $r -eq 0 ]; then out=$LOG; else out=${LOG%.log}.rank$r.log; fi
  rm -rf /workspace/memprobe/ti_cache_${TAG}_r$r; mkdir -p /workspace/memprobe/ti_cache_${TAG}_r$r
  RANK=$r LOCAL_RANK=$r TORCHINDUCTOR_CACHE_DIR=/workspace/memprobe/ti_cache_${TAG}_r$r /workspace/memprobe/.venv/bin/python3 -u train_sh.py --tag $TAG --amp bf16 --moe 1 --n_exp 4 --top_k 2 --compile 1 --d_model 2496 --layers 16 --heads 2 --dk 48 --dv 64 --lanes 1 --d_ff 1728 --n_slots 96 --slot_hard 1 --slot_hard_gate 0 --gate_init 0.42 --sh_gate_floor 0 --scan_chunk 256 --buf_stride 1 --kv_window 64 --kv_dim 128 --kv_heads 6 --tk_nq 1 --kv_nowin_from -1 --sh_pos 0 --sh_rel 0 --sh_rope 3 --sh_rope_frac 0.5 --sh_rope_wmin 6.2832 --sh_rope_wmax 47124 --sh_wq 1 --sh_wq_std 0 --sh_wq_sign -1 --sh_fr 32 --sh_frtok 0.6 --sh_frmax 2.0 --sh_vnorm 0 --sh_wq_detach 1 --sh_occbin 1 --sh_rsharp 2 --kv_nq 4 --sh_write 12 --sh_writes 5,8,12 --sh_heads 6 --sh_slots 384 --sh_kdim 128 --sh_dv 128 --sh_nq 4 --sh_stride 8 --sh_qbits 0 --sh_qgroup 16 --qat_bits 3 --qat_start_frac 0.8 --sh_enc_write -1 --comp_nb 5 --xbus 0 --comp_off 1 --tksel 1 --tksel_dk 32 --sel_heads 0 --gist_seed 20260905 --pre 2 --vocab 50304 --emit_ckpt 1 --kdecor 0 --krep 0 --krep_tau 0.85 --wbud 0 --lane_clamp 2.0 --lane_clamp_until 6250 --tokens $TOKENS --relift $RELIFT --relift_lr0 5e-5 --lr 1.25e-4 --warmup 500 --sched wsd --decay_frac 0.2 --stages $STAGES --ramp_frac 0.03 --p_synth 0.0 --p_synth_lo 0.0 --p_synth_hi 0.0 --p_synth_start 0.0 --p_synth_ramp 0.15 --ans_w 1 --stage_weight 1 --p_free 0.05 --tok_per_micro $TPM --accum $ACCUM --cap 2.0 --ce_fused 1 --log_every $LOGEV --eval_every 100000000 --eval_bs 1 --opt8bit 1 --ckpt_every $CKEV --ckpt_dir $CKDIR --bank_every $BKEV --bank_dir $BKDIR --tbias 2.0 --p_broad 0.10 --long_frac 0.50 --p_tasks 0.6 --p_mqar 0.2 --task_mix keyed_span:2,updated:1,tagged:1,list:1,multihop:1,reverse:1,pred:1,factgen:4 >> $out 2>&1 &
  pids+=($!)
done
echo "${pids[@]}" > /workspace/memprobe/$TAG.pids
wait -n; rc=$?
echo "=== $(date -u +%FT%TZ) one rank exited rc=$rc; stopping the others: ${pids[@]} ===" >> $LOG
for p in "${pids[@]}"; do kill $p 2>/dev/null; done
wait
exit $rc
