#!/bin/bash
# start47r_pod.sh TPM ACCUM [MINFREE] (26 Nov, vast pod): the real start of sh47r from update 0 (see run_sh47r.sh). Starts the guard (runs run_sh47r.sh
# with this micro-batch, restarts it after a crash) and the needle loop (kvu/needles47r.sh: scores every 250th checkpoint and hands it to the PC's
# mirror). Refuses unless: TPM x ACCUM = 245,760 with TPM a multiple of 1,024, nothing of sh47r is in place, the scripts and all the data are
# there, the disk has room for the checkpoints, no smoke trainer is alive and nothing holds the card.
T=$1; A=$2; MF=${3:-10500}
for p in "$T" "$A" "$MF"; do case "$p" in ''|*[!0-9]*) echo "usage: start47r_pod.sh TPM ACCUM [MINFREE]"; exit 1;; esac; done
[ $(( T * A )) = 245760 ] && [ $(( T % 1024 )) = 0 ] || { echo "TPM x ACCUM must be 245760 with TPM a multiple of 1024"; exit 1; }
R=/workspace/memprobe; C=$R/ckpt_sh47r
[ -e $R/sh47r.log ] && { echo "sh47r.log already exists"; exit 1; }
[ -e $R/sh47r.pids ] && { echo "sh47r.pids already exists"; exit 1; }
[ -z "$(ls -A $C 2>/dev/null)" ] || { echo "$C is not empty"; exit 1; }
[ -e $R/needle_q_sh47r ] && { echo "needle_q_sh47r already exists"; exit 1; }
for f in guard_sh47r.out needles47r.out guard_sh47r.pid needles47r.pid; do [ -e $R/kvu/$f ] && { echo "kvu/$f already exists"; exit 1; }; done
for f in run_sh47r.sh guard_sh47r.sh needles47r.sh needle_pod.sh digcnt_env.py npl_check.py; do [ -e $R/kvu/$f ] || { echo "kvu/$f is missing"; exit 1; }; done
for f in train_sh.py memlm_sh.py needle_pl.py slotkern_cuda.py; do [ -e $R/gqa45/$f ] || { echo "gqa45/$f is missing"; exit 1; }; done
n=$(ls $R/data/shard_*.npy 2>/dev/null | wc -l); [ "$n" = 87 ] && [ -e $R/data/docindex.npz ] || { echo "data incomplete: $n shards"; exit 1; }
[ -z "$(ls $R/needle_out 2>/dev/null | grep '^needle_sh47r_')" ] || { echo "needle_out already holds sh47r results"; exit 1; }
f=$(df --output=avail -BG / | tail -1 | tr -dc 0-9); [ -n "$f" ] && [ "$f" -ge 20 ] || { echo "only '$f' GB free on the disk (need 20 for the checkpoints)"; exit 1; }
for p in $(cat $R/sh47rsmoke*.pids 2>/dev/null); do kill -0 $p 2>/dev/null && { echo "smoke trainer $p is still running"; exit 1; }; done
u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -dc 0-9)
[ -n "$u" ] && [ "$u" -lt 2000 ] || { echo "the card holds '$u' MiB: something is on it"; exit 1; }
mkdir -p $C || exit 1
cd $R || exit 1
TPM=$T ACCUM=$A setsid nohup bash kvu/guard_sh47r.sh > kvu/guard_sh47r.out 2>&1 < /dev/null &
echo "guard pid $!" | tee kvu/guard_sh47r.pid
MINFREE=$MF setsid nohup bash kvu/needles47r.sh > kvu/needles47r.out 2>&1 < /dev/null &
echo "needles pid $!" | tee kvu/needles47r.pid
echo "TPM $T ACCUM $A MINFREE $MF"; echo STARTED
