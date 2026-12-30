#!/bin/bash
# launch_sh51.sh N (27 Dec 2026): start sh51 run N (N=1 fresh; later N resume from ckpt_sh51/sh51_ckpt.pt).  Starts the FineWeb-Edu
# fetcher if it is not running (pid sh51/fetch.pid), then the trainer (run_sh51.sh, TPM 6144 = 120 micro-batches of 6,144 tokens,
# 29.4 GB on the card with 2+2 queries, leaving room for the needle loop's ~6.3 GB).  Log sh51/sh51_rN.log, pid sh51/sh51_rN.pid.  Refuses to reuse a log name
# or to start while the previous trainer is alive.
R=/workspace/memprobe; N=${1:?run number}; D=$R/sh51; mkdir -p $D; LOG=$D/sh51_r$N.log; PID=$D/sh51_r$N.pid
[ -e $LOG ] && { echo "exists $LOG"; exit 1; }
if [ $N -gt 1 ]; then O=$(cat $D/sh51_r$((N-1)).pid); kill -0 $O 2>/dev/null && { echo "old trainer $O still alive"; exit 1; }; fi
[ -e $R/ckpt_sh51/sh51_ckpt.pt.tmp ] && { echo "a checkpoint is being written"; exit 1; }
if ! { [ -e $D/fetch.pid ] && grep -q fetch_loop_sh51 /proc/$(cat $D/fetch.pid)/cmdline 2>/dev/null; }; then   # review: check the pid IS the fetch loop
  mkdir -p /workspace/fwe100
  setsid nohup bash $R/gqa57/fetch_loop_sh51.sh > /dev/null 2>&1 < /dev/null &
  sleep 2; echo "fetch loop pid $(cat $D/fetch.pid)"
fi
t0=$(date +%s); until [ $(ls /workspace/fwe100/edu_fineweb_train_*.bin 2>/dev/null | wc -l) -ge 4 ]; do sleep 5; [ $(( $(date +%s) - t0 )) -gt 1800 ] && { echo "no 4 shards after 30 min: see /workspace/fwe100/fetch.log"; exit 1; }; done   # the stream opens 4 shards
TPM=${TPM:-6144} setsid nohup bash $R/gqa57m/run_sh51.sh > $LOG 2>&1 < /dev/null &
echo $! > $PID; echo "started sh51 r$N, pid $(cat $PID), log $LOG"
