#!/bin/sh
# run_sh50i.sh (24 Dec 2026; user: "ok, continue the run with a bigget of 20 billion token"): run_sh50g.sh (gqa56, sign fill, accum 45)
# with the plan raised to 20e9 tokens, the cosine decay over the LAST 80% kept (from 4e9 tokens to the end), resumed from the forced
# checkpoint of update 19424 (6,192,906,240 tokens; the 8e9 plan had it at lr 3.3217e-05; the new plan puts it 13.7% into
# its decay, lr 1.199e-04).  Virtual decay start d0 = 13475 so that p = (s - d0)/(total - d0) equals the token fraction from 19424 on:
#   --tokens 20967506920 (56878 updates, ends at 19,999,948,800 tokens)   --decay_frac 0.763080628714   --qat_start_frac 0.236919371286 (= d0; no-op)
# The corpus is 7.1e9 tokens: 20e9 = ~2.8 passes of random windows.
# run_sh50i.sh = run_sh50h.sh without the glide (relift 0): for every resume after the restart's first 250 updates.
# run_sh50g.sh (23 Dec 2026; user: "make the ru 8 billion token. restart from the last checkpoint", then "No, decay over 80
# percent"): run_sh50c.sh (gqa56, sign fill, accum 45) with the plan raised to 8.0e9 tokens and the cosine decay over the LAST 80%
# (from 1.6e9 tokens to the end).  Resumed from the forced checkpoint of update 12911 (3,791,953,920 tokens), which the new plan puts
# 34.2% into its decay (lr 9.546e-05).  The trainer counts the schedule in UPDATES and updates 0-7,873 were 245,760 tokens,
# so d0 is a VIRTUAL start, chosen so that from update 12911 on p = (s - d0)/(total - d0) equals the token fraction exactly:
#   --tokens 8967537640 (24326 updates, ends at 7,999,979,520 tokens)   --decay_frac 0.713660281181 (d0 = 6965)
#   --qat_start_frac 0.286339718819 (= d0; QAT does nothing on pool memory)
# run_sh50d.sh / run_sh50e.sh (decay over the last 20%) were a misreading: never used for training (r4 stopped while compiling).
# run_sh50g.sh = run_sh50f.sh without the glide (relift 0): for every resume after the restart's first 250 updates.
# run_sh50c.sh (22 Dec 2026; user: "put rest as sign in the model. one bit for the sign, not 2"): run_sh50b.sh on the gqa56 code
# with --sh_signfill 1: the readers see every fact's cut dims as one bit (sign, +1 / -1) times one scale per fact (the mean |x|
# of its cut dims), keys and values; straight-through gradient on the sign (poolcu2/reader_g.cu SF).  Nothing else changed:
# the schedule arguments below are run_sh50b.sh's (derived at update 7,874; the plan in updates does not move).
# run_sh50b.sh (22 Dec 2026; user: "make the learning batch 1.5 time higher"): run_sh50.sh with the update batch x1.5,
# 8 sequences x accum 45 x 1,024 = 368,640 tokens per update (was accum 30 = 245,760).  lr 1.25e-4 unchanged.
# The schedule counts UPDATES (total = tokens / tokens per update), so three arguments are re-derived to keep the plan IN
# TOKENS from the resume point 7874 (= 1,935,114,240 tokens done): the run still ends at 4.0e9 tokens (13475 updates in all),
# and the lr decay and the 3-bit memory training (QAT) still start at 3.2e9 tokens (update 11305), as in run_sh50.sh.
#   --tokens 4967425000  (= 13475 updates x 368,640)   --decay_frac 0.161001855288   --qat_start_frac 0.838998144712
# Everything else is run_sh50.sh's.  Resumes from ckpt_sh50/sh50_ckpt.pt (model, optimizer, data stream).
cd /workspace/memprobe/gqa56
export CUDA_HOME=/opt/memprobe-venv/lib/python3.12/site-packages/nvidia/cu13 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TIKTOKEN_CACHE_DIR=/workspace/memprobe/tiktoken_cache
exec env MEMPROBE_ROOT=/workspace/memprobe MEMLM_MOD=memlm_sh KV_CUDA=0 POOL_CUDA=1 /opt/memprobe-venv/bin/python -u train_sh.py --accum 45 --amp bf16 --ans_w 1 --bank_dir /workspace/memprobe/bank_sh50_unused --bank_every 0 --buf_stride 1 --cap 2.0 --ce_fused 1 --ckpt_dir /workspace/memprobe/ckpt_sh50 --ckpt_every 250 --comp_nb 5 --comp_off 1 --compile 1 --d_ff 3072 --d_model 1536 --decay_frac 0.763080628714 --dk 48 --dv 64 --emit_ckpt 1 --eval_bs 1 --eval_every 100000000 --gate_init 0.42 --gist_seed 20260905 --heads 2 --kdecor 0 --krep 0 --krep_tau 0.85 --kv_dim 128 --kv_heads 6 --kv_nowin_from -1 --kv_nq 4 --kv_window 64 --lane_clamp 2.0 --lane_clamp_until 6250 --lanes 1 --layers 16 --log_every 5 --long_frac 0.50 --lr 1.25e-4 --moe 1 --n_exp 4 --n_slots 96 --opt8bit 1 --p_broad 0.10 --p_free 0.05 --p_mqar 0.2 --p_synth 0.0 --p_synth_hi 0.0 --p_synth_lo 0.0 --p_synth_ramp 0.15 --p_synth_start 0.0 --p_tasks 0.6 --pre 2 --qat_bits 3 --qat_start_frac 0.236919371286 --ramp_frac 0.03 --relift 0 --relift_lr0 5e-5 --scan_chunk 256 --sched wsd --sel_heads 0 --sh_dv 128 --sh_enc_write -1 --sh_facts 8 --sh_fr 32 --sh_frmax 2.0 --sh_frtok 0.6 --sh_gate_floor 0 --sh_heads 6 --sh_kdim 128 --sh_nq 4 --sh_occbin 1 --sh_pool 1 --sh_pool_add 43 --sh_pos 0 --sh_qbits 0 --sh_qgroup 16 --sh_rel 0 --sh_rope 3 --sh_rope_frac 0.5 --sh_rope_wmax 47124 --sh_rope_wmin 6.2832 --sh_rope_sfrom 1000 --sh_rope_smul 8 --sh_wblock 32 --sh_signfill 1 --sh_rsharp 2 --sh_slots 384 --sh_stride 8 --sh_vnorm 0 --sh_wq 1 --sh_wq_detach 1 --sh_wq_sign -1 --sh_wq_std 0 --sh_write 12 --sh_writes 6,9,12 --slot_hard 1 --slot_hard_gate 0 --stage_weight 1 --stages 128,256,512,1024 --tag sh50 --task_mix keyed_span:2,updated:1,tagged:1,list:1,multihop:1,reverse:1,pred:1,factgen:4 --tbias 2.0 --tk_nq 1 --tksel 1 --tksel_dk 32 --tok_per_micro ${TPM:-8192} --tokens 20967506920 --top_k 2 --vocab 50304 --warmup 500 --wbud 0 --xbus 0 
