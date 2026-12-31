# sh51 needle results

`needle_results.csv` lists every needle score of sh51, one row per scored checkpoint (every 100 updates).

The probe is `needle_pl_lm.py`: a fact "The access code for X is NNNN." (codes 1000-9998) is planted in the text and
its cue comes back 64, 128, 256, 512, 768 or 1,024 tokens later, 256 trials per distance. The answer " NNNN." is
teacher-forced; a trial scores the answer's number tokens that the model predicts exactly (argmax).

Columns:

| column | meaning |
|---|---|
| `update`, `tokens_b` | training update and tokens seen (billions; 737,280 tokens per update) |
| `pod` | the machine the run was on: A (updates 0-605), B (600-6,040), C (from 5,900). Each move resumed from the last checkpoint copied off the old machine |
| `scored_at` | UTC time the score was logged |
| `digits_<d>` | number tokens right at distance d, out of 508 (most codes are 2 tokens, 256 trials) |
| `digits_total` | sum over the 6 distances, out of 3,048 |
| `exact_<d>`, `exact_total` | trials with the whole code right, out of 256 per distance / 1,536 in all |
| `ctl_digits_<d>` | the same count when a DIFFERENT code was planted (chance level, ~4 of 508) |
| `lift_<d>` | nats of answer loss saved versus the control. Not comparable across runs at different loss levels; use the digit counts |

Updates 5,900 and 6,000 have two rows. At 5,900 it is the same checkpoint scored on pods B and C, and the scores
are identical. At 6,000 they are two separate trainings of updates 5,900-6,000 on the same data, one per pod; B's
checkpoint was lost with that pod, and the run continues from C's.
