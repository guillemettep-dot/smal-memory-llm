#!/bin/bash
# sh48b (5 Dec 2026) = sh48 restarted from update 0 with HALF its update batch, i.e. sh47r's 245,760 tokens per update (user, 5 Dec: "restart with the batch two time smaller"); everything else is sh48's. Derived from the sh48 script of the same name.
# sh48b: does NOT start a key guard (sh48's keyguard_sh48.sh keeps running for this pod; it must be alive). MINSHM (default 37) is the RAM-disk
# space required; 25 is enough while sh48's last checkpoint (12 GB) is still there, because the first held checkpoint is at update 250.
# start_sh48b.sh MINFREE TPM ACCUM (5 Dec 2026, vast pod): the real start of sh48b from update 0 (see run_sh48b.sh). Starts the guard (runs run_sh48b.sh
# with TPM x ACCUM = 245,760 tokens per update, sh47r's, and restarts it after a crash), the needle loop (kvu/needles_sh48b.sh: scores every 250th
# checkpoint and hands it to the PC's mirror) and the memory log. MINFREE = the free card memory in MiB the needle needs beside
# the trainer (measured in the smoke). Refuses unless nothing of sh48b is in place, the scripts and all the data are there, the disk has room for
# the checkpoints, no smoke trainer is alive and nothing holds the card.
MF=${1:?usage: start_sh48b.sh MINFREE TPM ACCUM}; TPM=${2:?TPM}; ACCUM=${3:?ACCUM}
for p in "$MF" "$TPM" "$ACCUM"; do case "$p" in ''|*[!0-9]*) echo "usage: start_sh48b.sh MINFREE TPM ACCUM"; exit 1;; esac; done
[ $(( TPM * ACCUM )) = 245760 ] || { echo "TPM x ACCUM = $(( TPM * ACCUM )), not 245760"; exit 1; }
R=/workspace/memprobe; C=/dev/shm/ckpt_sh48b; Q=/dev/shm/needle_q_sh48b
[ -e $R/sh48b.log ] && { echo "sh48b.log already exists"; exit 1; }
[ -e $R/sh48b.pids ] && { echo "sh48b.pids already exists"; exit 1; }
[ -z "$(ls -A $C 2>/dev/null)" ] || { echo "$C is not empty"; exit 1; }
[ -z "$(ls -A $Q 2>/dev/null)" ] || { echo "$Q is not empty"; exit 1; }
for f in guard_sh48b.out needles_sh48b.out guard_sh48b.pid needles_sh48b.pid memlog_sh48b.out memlog_sh48b.pid; do [ -e $R/kvu/$f ] && { echo "kvu/$f already exists"; exit 1; }; done
for f in run_sh48b.sh guard_sh48b.sh needles_sh48b.sh needle_pod_sh48.sh memlog_sh48b.sh keyguard_sh48.sh pc_mirror_key.pub digcnt_env.py npl_check.py; do [ -e $R/kvu/$f ] || { echo "kvu/$f is missing"; exit 1; }; done
for f in train_sh.py memlm_sh.py needle_pl_lm.py slotkern_cuda.py slotkern_cuda_fc.py slotkern_cuda_pb.py slotkern_cuda_s16.py slotkern_cuda_gacc.py slotkern_cuda_adj.py slotkern_cuda_vr.py; do [ -e $R/gqa49/$f ] || { echo "gqa49/$f is missing"; exit 1; }; done
[ ! -L $R/data ] && [ -d $R/data ] || { echo "data must be a real folder on the disk, not a link to the RAM disk"; exit 1; }
n=$(ls $R/data/shard_*.npy 2>/dev/null | wc -l); [ "$n" = 87 ] && [ -e $R/data/docindex.npz ] || { echo "data incomplete: $n shards"; exit 1; }
[ -z "$(ls $R/needle_out 2>/dev/null | grep '^needle_sh48b_')" ] || { echo "needle_out already holds sh48b results"; exit 1; }
MINSHM=${MINSHM:-37}; f=$(df --output=avail -BG /dev/shm | tail -1 | tr -dc 0-9); [ -n "$f" ] && [ "$f" -ge "$MINSHM" ] || { echo "only '$f' GB free on the RAM disk (need $MINSHM)"; exit 1; }
k=$(cat $R/kvu/keyguard_sh48.pid 2>/dev/null); tr '\0' ' ' < /proc/${k:-0}/cmdline 2>/dev/null | grep -q 'kvu/keyguard_sh48.sh' || { echo "sh48's key guard is not running (kvu/keyguard_sh48.pid)"; exit 1; }
for p in $(ps -eo pid,args | grep -E '[t]rain_sh\.py|kvu/[g]uard_sh48|kvu/[n]eedles_sh48|kvu/[r]un_sh48' | awk '{print $1}'); do echo "a trainer or run script is still running: pid $p"; exit 1; done
f=$(df --output=avail -BG / | tail -1 | tr -dc 0-9); [ -n "$f" ] && [ "$f" -ge 6 ] || { echo "only '$f' GB free on the disk (need 6 for the compile cache and logs)"; exit 1; }
for p in $(cat $R/sh48smoke*.pids 2>/dev/null); do kill -0 $p 2>/dev/null && { echo "smoke trainer $p is still running"; exit 1; }; done
u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -dc 0-9)
[ -n "$u" ] && [ "$u" -lt 2000 ] || { echo "the card holds '$u' MiB: something is on it"; exit 1; }
mkdir -p $C $Q || exit 1
cd $R || exit 1
setsid nohup bash kvu/memlog_sh48b.sh > kvu/memlog_sh48b.out 2>&1 < /dev/null &
echo $! > kvu/memlog_sh48b.pid; echo "memlog pid $!"
TPM=$TPM ACCUM=$ACCUM setsid nohup bash kvu/guard_sh48b.sh > kvu/guard_sh48b.out 2>&1 < /dev/null &
echo $! > kvu/guard_sh48b.pid; echo "guard pid $!"
MINFREE=$MF setsid nohup bash kvu/needles_sh48b.sh > kvu/needles_sh48b.out 2>&1 < /dev/null &
echo $! > kvu/needles_sh48b.pid; echo "needles pid $!"
echo "TPM $TPM ACCUM $ACCUM MINFREE $MF MINSHM $MINSHM; key guard (sh48's) pid $k"; echo STARTED
