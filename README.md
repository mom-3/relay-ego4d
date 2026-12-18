# Relay video memory · 16 December 2026

Relay lets a vision-language decoder retrieve video frames from an external memory at each generation step. This research archive includes visual pretraining, supervised fine-tuning, reinforcement learning and evaluation code. Licensed data and checkpoints are excluded. Start with the results below, then [the experiment handoff](HANDOFF.md) for the code and the remaining work.

Run `python3 tools/verify.py` from this directory with Python 3.10 or later. It checks the training records, the matched questions, accuracy, truncations and median latencies without a GPU, private data or network access.

## What transferred?

After 500 QA updates, a visually pretrained memory retrieved annotated evidence first for **137 of 510** questions, versus **94** from scratch. By update 2,906 the counts were **195 vs 189**. At the end of training the answer accuracy difference was **+0.98 percentage points** (paired video bootstrap 95% interval −1.99 to +4.12). One run per initialization supports an early retrieval benefit. A lasting answer accuracy gain remains uncertain.

[Eight matched checkpoints](results/ego-transfer-8.csv) · [Early checkpoints](results/ego-sft-transfer510.csv) · [Training and evaluation guide](HANDOFF.md)

## Ego4D QA

The [primary comparison](results/ego510-sonnet.csv) uses the same 510 held-out questions for each method. The larger 574-question analysis in the historical report also includes 64 development questions. Do not pool those into held-out claims. Nonempty answers were scored with Claude Sonnet 5 and the original text rubric. Empty answers count as wrong. The [second judge audit](results/ego-judge-audit.csv) uses different instructions.

| Method | Correct / 510 | Accuracy | Median TTFT | Median end-to-end |
|---|---:|---:|---:|---:|
| Scratch SFT | 164 | 32.16% | 31.1 ms | 2.75 s |
| Pretrained + SFT | 169 | 33.14% | 34.1 ms | 3.03 s |
| Relay RL | 164 | 32.16% | 33.4 ms | 2.83 s |
| Memory off | 117 | 22.94% | 31.1 ms | 2.84 s |
| Shuffled | 109 | 21.37% | 32.0 ms | 2.82 s |
| RAG@16 | 301 | 59.02% | 626.2 ms | 4.49 s |
| Context | 311 | 60.98% | 3,115.8 ms | 5.74 s |

[Per-question scores and timings](results/ego-per-question.csv) include diagnostic arms with narrower coverage. The per-question files use a truncated SHA-256 of the video ID for paired analysis.

## HourVideo Dev

[24 videos, 511 questions](results/HourVideo-unseen.csv) have no video ID overlap with Relay pretraining, SFT or RL rollouts. This is a subset of HourVideo Dev. The five-choice chance level is 20%. **There is no completed empty-bank measurement on HourVideo.** An earlier presentation label calling that line “no memory” is incorrect.

![HourVideo accuracy and median time to first generated token](results/hourvideo-511.png)

Relay RL scored 123/511 (24.07%) at 47 ms median TTFT. RAG@8 scored 129/511 (25.24%) at 326.9 ms. The paired accuracy gap of −1.17 points has a video-bootstrap 95% interval of −7.14 to +4.42. This comparison does not establish equivalence. 125 Relay responses reached the 1,024-token limit.

- [Full two-method summary](results/hourvideo-summary.csv) and [paired differences](results/hourvideo-comparison.csv) cover Relay RL and RAG@2 on 50 videos and 1,182 questions.
- [Last matched snapshot](results/hourvideo-live.csv) also compares all six methods on their intersection of 44 videos and 1,043 questions. The 24 unseen videos are included in that intersection.
- [Per-question metrics](results/hourvideo-per-question.csv) contain 6,899 completed method-question pairs, including partially covered arms. [Nine missing video-method outputs](results/hourvideo-missing.csv) account for 193 missing pairs. Blank latency cells indicate unavailable comparable measurements.

TTFT measures time to the first generated token including reasoning, excluding offline indexing. The four extended baselines used single-question prefill followed by batched decoding. Only the two original arms have comparable unbatched end-to-end latency. One RAG result is up to six seconds of video. Recent 768 covers up to 9.6 minutes. Each method used sampled decoding with temperature 0.6, top-p 0.95, top-k 20 and 1,024 output tokens. Truncated answers count as incorrect.

## Training curves

| Stage | Archived records | W&B |
|---|---|
| Visual pretraining, 125,504 updates | [492 training windows and 67 validations](results/Relay-pretrain.csv) |
| Joint SFT, 46,485 examples | [2,906 updates and eight validations](results/Relay-sft.csv) |
| Scratch SFT | [Training log](results/training/scratch.jsonl) |
| RL, 50 updates | [Updates, rollouts and development scores](results/training/rl.jsonl) |

Both W&B runs are historical imports, verified by reading back every logged numeric field. The archived CSV files retain original optimizer steps without interpolation. [Head diagnostics](results/diagnostics/) and [superseded runs](results/legacy/) are separate from the primary comparisons.
