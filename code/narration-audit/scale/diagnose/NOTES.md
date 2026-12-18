# Relay access loss diagnostics

This is an evaluation of the existing 448 × 256 narration run. No weights were updated. The 3,709 held-out captions come from 47 parents, in 183 banks. All 36,812 prediction states are included. Rows are token weighted unless restricted to one state per caption. The original validation losses reproduced within 1e-6 at initialization, step 8,000 and step 8,803. The final step is called best because it minimizes the logged validation loss.

## What the comparisons mean

Loss is the mean over four heads of the negative log of the probability mass on the gold chunk, after excluding adjacent chunks. Uniform is the corresponding analytic equal-logit loss. Recall ranks all chunks including neighbors by the mean head probability. A lower loss can coexist with lower recall. None of these are language modeling loss or QA scores.

- best_pre covers the first four states, through prediction of the first token after the three-token prefix The camera wearer. best_later includes all remaining states, and best_last is the state predicting the last token.
- cross replaces non-gold scores with scores for chunks sampled without replacement from other validation parents. The gold score, bank size, query and neighbor mask stay fixed. Values average three draws. This changes evaluation difficulty. It does not test training with cross-video negatives.
- full_end includes the complete target as an extra diagnostic query. Its earlier states are a causality check. blank removes history. wrong rotates histories within each bank. matched rows require that a rotated caption has a distinct target, history and gold chunk. wrong_target retains the correct history but rotates the target.
- Temperature tests multiply pooled chunk logits by beta, after within-chunk logsumexp. Intervals are percentile bootstrap intervals over 47 parent videos with 4,000 draws, conditional on the sampled distractors.
- within.log compares last-state retrieval with the eight nearest or eight farthest distractors within the same bank, excluding immediate neighbors. All 3,709 captions qualify. The word comparison is a separate two-choice test on 1,477 captions from 38 parents. Each distractor sharing a non-stopword after the first verb with the target is paired with a labeled distractor at exactly the same distance on the opposite side that shares no such word. Results average eligible pairs per caption. Word overlap is a proxy for similarity. Neither test determines how many negatives are actually valid positives.

The estimates cannot attribute the entire loss to a single cause. A mask change during training needs its own run. For reproduction use the original licensed local validation rows, frame caches, Qwen3-VL checkpoints, the project video_memory package and fast.py. No weights, video frames, or caption text are included.
