# Learning to Retrieve from Long-Horizon Video E2E

[Paper](deliverables/T04_SLLM_Final_Paper.pdf) · [Slides](deliverables/T04_SLLM_Final_Presentation.pdf) · [LaTeX](paper/) · [Experiment logs](results/)

**Where did the robot put the mug?**

| Moving the mug | On the left shelf | Door closed |
| :---: | :---: | :---: |
| ![Robot arm holding the red mug](figures/mug-5.png) | ![Red mug on the left shelf](figures/mug-7.png) | ![Closed cabinet hiding the mug](figures/mug-8.png) |

Once the door closes, the camera can no longer see the mug. Relay stores frame features so the decoder can look back at earlier observations as it answers.

## HourVideo results

On 511 questions from 24 unseen HourVideo Dev videos, Relay generated its first token in **47 ms** at the median. RAG@16 took **636 ms** and answered **20 more questions correctly**.

[![HourVideo accuracy versus latency. Relay is the green star. The blue line connects RAG budgets 2, 4, 8 and 16 to the 768-frame window baseline.](results/hourvideo-511.svg)](results/hourvideo-511.pdf)

| Method | Median TTFT (ms) | Correct / 511 | Accuracy | Truncated |
| --- | ---: | ---: | ---: | ---: |
| sliding window atten | 4,145.2 | 152 | 29.75% | 28 |
| RAG@2 | 107.9 | 107 | 20.94% | 179 |
| RAG@4 | 188.1 | 127 | 24.85% | 138 |
| RAG@8 | 326.9 | 129 | 25.24% | 101 |
| RAG@16 | 635.9 | 143 | 27.98% | 66 |
| Relay RL | 47.0 | 123 | 24.07% | 125 |

[Time to first token](code/runtime/hourvideo/bench.py) includes online retrieval, prompt preparation, prefill and the first sampled token. It excludes video indexing. The first token may be part of the model's reasoning.

Truncated answers count as incorrect. On the 348 questions where both systems finished, Relay got 110 right and RAG@16 got 113. The other 17 answers in the net gap came from [questions where only one system finished](results/paper-stats.txt).

The accuracy difference was −3.91 percentage points (Relay minus RAG@16). The 95% paired bootstrap interval spans −9.74 to +1.61 points across 10,000 video resamples with seed 42. The result leaves the accuracy ranking uncertain.

## Reproduce the table

Run with Python 3.10+ on a CPU. The scripts use the standard library and [per-question records](results/hourvideo-per-question.csv).

```bash
git clone https://github.com/mom-3/relay-ego4d.git
cd relay-ego4d
python3 tools/verify.py
python3 tools/main_result.py
python3 tools/paper_stats.py
```

The scripts verify IDs, seeds and logged metrics, then recompute the [main table](results/HourVideo-unseen.csv), confidence intervals and completion counts. Fresh inference requires [Ego4D video access](https://ego4d-data.org/docs/start-here/), [HourVideo access](https://huggingface.co/datasets/HourVideo/HourVideo), private manifests and trained checkpoints. See the [experiment guide](HANDOFF.md) for worker scripts and model revisions.

## Methods

![The writer encodes eight frames per clip. The decoder reads the resulting keys and values at layer 26.](figures/reader.png)

At layer 26, four attention heads each select 16 frames. The selection can change with every generated token.

| Method | Video available to the reader |
| --- | --- |
| [sliding window atten](code/eval574/longqa/full/fast/engine3.py) | The input is limited to the last 768 frames (9.6 minutes). The decoder uses standard attention within that prompt. |
| [RAG@K](code/runtime/hourvideo/evaluate_hour.py) | The top 2, 4, 8 or 16 six-second clips ranked by question similarity, then placed in chronological order |
| [Relay RL](code/archive/memory.py) | Frame keys and values from the available history, queried at each token |

All methods used the Qwen3-VL-2B-Thinking reader family in BF16 on one H100 per worker. Relay used fine-tuned weights. Each method sampled one response per question with the same [question-specific seed](code/runtime/hourvideo/sampling.py), temperature 0.6, top-p 0.95, top-k 20 and a 1,024-token limit. Prefill batch size was one.

The [worker stack](requirements.txt) used Python 3.12, PyTorch 2.9.0, CUDA 12.8 and Transformers 5.27.0. Total GPU-hours are unavailable.

## Visual pretraining and transfer

We added [visual pretraining](code/narration-audit/scale/formal-mean/) to test whether a frame query could teach retrieval before text supervision. Given one frame and a bank of 64 clips, the model learns to locate the source clip and reconstruct features for its other seven frames. After 125,504 updates, we [fine-tuned on 46,485 QA examples](code/archive/joint.py) and ran [50 RL updates](code/archive/rl.py).

On [510 held-out Ego4D questions](results/ego-transfer-8.csv), the pretrained reader ranked an annotated clip first 137 times after 500 supervised updates, versus 94 from scratch. By step 2,906 the counts were 195 and 189. [Final QA accuracy](results/ego510-sonnet.csv) was 33.14% versus 32.16%, with one run per initialization.

## Related work

The [paper](deliverables/T04_SLLM_Final_Paper.pdf) compares retrieval before generation (RAG, ReMEmbR), online compression (MA-LMM) and learned memory layers. The [HourVideo paper](https://arxiv.org/abs/2411.04998) reports 37.3% for Gemini Pro 1.5 on a different evaluation set. Our highest score on the 511-question subset was 29.75% with sliding window atten.

## Team

**T04** · Hongfei Zhang (hz3045) · [@mom-3](https://github.com/mom-3)

Columbia University · COMS E6998 008 Scaling LLMs · Fall 2026 · Dr. Kaoutar El Maghraoui

### Contribution statement

I'm the only person in this team, I give my self full score, I did a good job.

### AI tool use

OpenAI Codex assisted with code organization, literature review, writing, figures, slides and analysis scripts. We checked the tables against individual records. Claude Sonnet 5 scored nonempty Ego4D answers under a [rubric audit](results/ego-judge-audit.csv). HourVideo uses option correctness.

## License

[MIT](LICENSE) covers the project code. [Qwen3-VL-2B-Thinking](https://huggingface.co/Qwen/Qwen3-VL-2B-Thinking), [Qwen3-VL-Embedding-2B](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B) and the HourVideo dataset card list Apache-2.0. Ego4D video requires separate access.
