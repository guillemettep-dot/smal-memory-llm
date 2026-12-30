#!/bin/bash
# launch_sh50d.sh N SCRIPT (23 Dec 2026): resume sh50 from its rolling checkpoint with sh50k/SCRIPT (run_sh50d.sh = the 8e9 restart, run_sh50e.sh later).
# Log sh50/sh50_rN.log, pid sh50/sh50_rN.pid (the trainer itself: the run script execs it).  Refuses to reuse a log name,
# and refuses while the previous trainer (sh50_r$((N-1)).pid) is alive.
R=/workspace/memprobe; N=${1:?run number}; LOG=$R/sh50/sh50_r$N.log; PID=$R/sh50/sh50_r$N.pid
[ -e $LOG ] && { echo "exists $LOG"; exit 1; }
O=$(cat $R/sh50/sh50_r$((N-1)).pid); kill -0 $O 2>/dev/null && { echo "old trainer $O still alive"; exit 1; }
[ -e $R/ckpt_sh50/sh50_ckpt.pt.tmp ] && { echo "a checkpoint is being written"; exit 1; }
setsid nohup sh $R/sh50k/${2:?script} > $LOG 2>&1 < /dev/null &
echo $! > $PID; echo "started sh50 r$N, pid $(cat $PID), log $LOG"
