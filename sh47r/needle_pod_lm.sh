#!/bin/bash
# needle_pod_lm.sh STEP CKPT NAMEPREFIX (27 Nov; needle_pod.sh with gqa45/needle_pl_lm.py, which casts the weights to bfloat16 BEFORE moving them to the card: 7.4 GB peak instead of 9.1, result bit-identical on update 750, kvu/lmtest47r.out): runs the needle on one checkpoint on the pod's A100,
# beside the trainer. Same script (gqa45/needle_pl.py), seed, 256 trials and distances as every other needle. Output:
# needle_out/needle_<NAMEPREFIX>_STEP_gpu_pl.json + .log. Refuses to overwrite.
R=/workspace/memprobe; cd $R || exit 1; S=$1; F=$2; N=${3:?needle_pod_lm.sh STEP CKPT NAMEPREFIX}_$S; PY=$R/.venv/bin/python3
case "$S" in ''|*[!0-9]*) echo "usage: needle_pod_lm.sh STEP CKPT NAMEPREFIX"; exit 1;; esac
[ -e "$F" ] || { echo "no such checkpoint: $F"; exit 1; }
mkdir -p needle_out; OUTJ=$R/needle_out/needle_${N}_gpu_pl.json; LOG=$R/needle_out/needle_${N}_gpu_pl.log
[ -e $OUTJ ] && { echo "exists $OUTJ"; exit 1; }; [ -e $LOG ] && { echo "exists $LOG"; exit 1; }
echo "$(date -u +%T) start $N on GPU 0"
CH=$($PY -c "import nvidia,os; b=list(nvidia.__path__)[0]; c=[os.path.join(b,d) for d in ('cu13','cuda_runtime') if os.path.isdir(os.path.join(b,d,'include'))]; print(c[0] if c else '')" 2>/dev/null)
[ -n "$CH" ] || CH=/usr/local/cuda
export CUDA_HOME=$CH
( cd $R/gqa45 && env MEMPROBE_ROOT=$R MEMLM_MOD=memlm_sh KV_DETACH=1 KV_WQ=0 SLOT_ROPE=1 SLOT_ROPE_FRAC=0.5 KV_CUDA=1 CUDA_VISIBLE_DEVICES=0 \
  TIKTOKEN_CACHE_DIR=$R/tiktoken_cache PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8 \
  DEV=cuda TRAIN_MAXLEN=1024 DISTS=64,128,256,512,768,1024 TRIALS=256 CKPT=$F OUT=$OUTJ $PY -u needle_pl_lm.py > $LOG 2>&1 < /dev/null )
rc=$?; echo "$(date -u +%T) $N rc=$rc"; [ $rc = 0 ] || { tail -5 $LOG; exit 1; }
$PY kvu/npl_check.py $OUTJ && echo NDONE
