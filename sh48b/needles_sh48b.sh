#!/bin/bash
# sh48b (5 Dec 2026) = sh48 restarted from update 0 with HALF its update batch, i.e. sh47r's 245,760 tokens per update (user, 5 Dec: "restart with the batch two time smaller"); everything else is sh48's. Derived from the sh48 script of the same name.
# sh48b: needle every 250 updates (= 61M tokens, sh47r's spacing in updates AND tokens), rolling checkpoint every 50 updates; no early
# first mirror (FIRST=-1) because sh48's last checkpoint shares the RAM disk until the PC has it.
# needles_sh48b.sh (5 Dec 2026; from needles_sh48.sh; calls kvu/needle_pod_sh48.sh): needle on every 250th update of sh48b
# (one sh48b update = 245,760 tokens = one sh47r update, so every 250 updates is sh47r's needle spacing in updates and tokens; the trainer saves every CKEV = 50 updates), taken straight from the trainer's rolling checkpoint, and the hand-off
# of that same checkpoint to jarvispc's mirror loop (kvu/mirror_sh48b_pc.sh there).
# One checkpoint is 12 GB, so nothing is banked here; the rolling checkpoint and this queue are on the RAM disk (39 GB), same file system. When the rolling checkpoint holds a multiple of EVERY
# (or the very first checkpoint, step FIRST, which is mirrored but not scored), this loop hard-links it into the queue: the link keeps that state
# alive after the trainer writes its next checkpoint. It writes the file's sha256 beside it (the PC checks its copy against it), scores it, and
# releases the link once it is scored AND the PC has marked it mirrored (<name>.mirrored), or when a newer one is queued. So at most ONE held
# state exists besides the rolling one: rolling 12 + its .tmp 12 + one held 12 = 36 of the RAM disk's 39 GB (the data is on the disk).
# Releasing a link deletes no checkpoint that is not either superseded on the PC's mirror or still the trainer's own rolling file.
: ${R:=/workspace/memprobe} ${TAG:=sh48b} ${MINFREE:?needles_sh48b.sh needs MINFREE} ${POLL:=15} ${EVERY:=250} ${FIRST:=-1} ${CKEV:=50}
CK=/dev/shm/ckpt_$TAG/${TAG}_ckpt.pt; Q=/dev/shm/needle_q_$TAG; O=$R/needle_out; PY=$R/.venv/bin/python3; LOG=$R/$TAG.log
mkdir -p $Q $O; cd $R || exit 1; last=""
echo "$(date -u +%F_%T) needles_sh48b.sh started (pid $$): needle every $EVERY updates, first mirror at update $FIRST"
step_in() {   # the update number stored inside a checkpoint; memory-mapped first (cheap), a plain load if that fails
  local v; v=$(CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 $PY -c "import torch; print(int(torch.load('$1',map_location='cpu',weights_only=False,mmap=True)['step']))" 2>/dev/null | tail -1)
  case "$v" in ''|*[!0-9]*) v=$(CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 $PY -c "import torch; print(int(torch.load('$1',map_location='cpu',weights_only=False)['step']))" 2>/dev/null | tail -1);; esac
  echo "$v"; }
done_or_skipped() { [ -e $O/needle_${TAG}_${1}_gpu_pl.json ] || [ -e $O/needle_${TAG}_${1}_gpu_pl.log ] || [ -e $O/needle_${TAG}_${1}_gpu_pl.skipped ]; }
release() { rm -f "$Q/${TAG}_step${1}_full.pt" "$Q/${TAG}_step${1}.sha256" "$Q/${TAG}_step${1}.mirrored"; echo "$(date -u +%F_%T) released update $1 ($2)"; }
while true; do
  m=$(stat -c %Y $CK 2>/dev/null)
  if [ -n "$m" ] && [ "$m" != "$last" ] && [ ! -e $CK.tmp ]; then
    s=$(grep "^step" $LOG | tail -1 | awk '{print $2}' | cut -d/ -f1); s=$(( ${s:-0} / CKEV * CKEV ))
    if { [ $(( s % EVERY )) = 0 ] || [ "$s" = "$FIRST" ]; } && [ "$s" -gt 0 ] && ! done_or_skipped $s && [ ! -e $Q/${TAG}_step${s}_full.pt ] && [ ! -e $Q/${TAG}_step${s}.seen ]; then
      rm -f $Q/incoming.pt; ln $CK $Q/incoming.pt
      st=$(step_in $Q/incoming.pt)
      if [ -n "$st" ] && { [ $(( st % EVERY )) = 0 ] || [ "$st" = "$FIRST" ]; } && ! done_or_skipped $st && [ ! -e $Q/${TAG}_step${st}_full.pt ] && [ ! -e $Q/${TAG}_step${st}.seen ]; then
        for f in $Q/${TAG}_step*_full.pt; do [ -e "$f" ] || continue; o=${f##*/${TAG}_step}; release ${o%_full.pt} "update $st arrived"; done
        mv $Q/incoming.pt $Q/${TAG}_step${st}_full.pt
        ( cd $Q && sha256sum ${TAG}_step${st}_full.pt > ${TAG}_step${st}.sha256.tmp && mv ${TAG}_step${st}.sha256.tmp ${TAG}_step${st}.sha256 )
        : > $Q/${TAG}_step${st}.seen
        echo "$(date -u +%F_%T) queued update $st"
      else rm -f $Q/incoming.pt; echo "$(date -u +%F_%T) the checkpoint holds update '$st' (log said $s): not queued"; fi
    fi
    last="$m"
  fi
  for f in $Q/${TAG}_step*_full.pt; do
    [ -e "$f" ] || continue
    s=${f##*/${TAG}_step}; s=${s%_full.pt}
    case "$s" in ''|*[!0-9]*) continue;; esac
    if [ $(( s % EVERY )) = 0 ] && ! done_or_skipped $s; then
      free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 | tr -dc 0-9)
      if [ -n "$free" ] && [ "$free" -ge "$MINFREE" ]; then
        bash $R/kvu/needle_pod_sh48.sh $s $f $TAG; rc=$?
        [ $rc = 0 ] && NEEDLE_DIR=$O/ $PY $R/kvu/digcnt_env.py ${TAG}_${s}_gpu
        echo "$(date -u +%F_%T) NDONE $s rc=$rc"
      else
        echo "$(date -u +%F_%T) SKIPPED update $s: only '${free}' MiB free on the card (need $MINFREE)" | tee $O/needle_${TAG}_${s}_gpu_pl.skipped
      fi
    fi
    if { [ $(( s % EVERY )) != 0 ] || done_or_skipped $s; } && [ -e $Q/${TAG}_step${s}.mirrored ]; then release $s "scored and mirrored"; fi
  done
  sleep $POLL
done
