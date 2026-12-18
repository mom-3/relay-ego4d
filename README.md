# SLLM Final Project: Relay — Learning to Retrieve from Long-Horizon Video

> **Course** COMS E6998 008 Scaling LLMs: Systems, Optimization, and Emerging Paradigms, Columbia University  
> **Semester** Fall 2026  
> **Instructor** Dr. Kaoutar El Maghraoui

**How quickly can a model start answering a question about an hour of video?** On 511 matched HourVideo questions, Relay generated its first token in a median of **47 ms**. Retrieving 16 clips into the prompt took **636 ms** and yielded **20 more correct answers**. These timings assume the video has already been indexed.

## Team and links

**Team T04** · Hongfei Zhang (hz3045) · [@mom-3](https://github.com/mom-3) · **Theme** Efficient inference with external video memory

**Contribution statement — Hongfei Zhang**

I was the only member of Team T04. I developed Relay, ran the video-memory experiments, analyzed the results and presented the project. I give myself full credit for the project and think I did a good job.

| Resource | Location |
| --- | --- |
| Final paper | [T04_SLLM_Final_Paper.pdf](deliverables/T04_SLLM_Final_Paper.pdf) · [IEEEtran source](paper/) |
| Final presentation | [T04_SLLM_Final_Presentation.pdf](deliverables/T04_SLLM_Final_Presentation.pdf) · Public edition with illustrative frames |
| Repository | [mom-3/relay-ego4d](https://github.com/mom-3/relay-ego4d) |
| Training and evaluation | [Results guide](RESULTS.md) · [Logs and tables](results/) |
| Reproduction | [Main comparison](tools/main_result.py) · [Experiment guide](HANDOFF.md) |

## 1. Theme and questions

Once a robot closes a cabinet, answering “Where did I put the mug?” may require a view from minutes earlier. Feeding long video histories into a decoder increases prompt processing time. We ask how the latency and accuracy of token-level memory reads compare with retrieving clips before generation or supplying a recent video window. We also test whether learning to retrieve from video alone helps when the query becomes text.

The initial design called for a video bank that a language model could read. The final implementation adds visual pretraining and a matched latency study to separate learning to find evidence from the cost of reading it.

## 2. Map of the field

| Approach | Scaling question | Reference |
| --- | --- | --- |
| Egocentric perception | What past observations matter for a future task? | [Ego4D](https://arxiv.org/abs/2110.07058) |
| Retrieval-augmented generation | How can retrieved documents condition generation? | [RAG](https://arxiv.org/abs/2005.11401) |
| Online compression | How can a video stream fit a bounded memory? | [MA-LMM](https://arxiv.org/abs/2404.05726) |
| Long-context video understanding | How well can models use evidence spread across an hour? | [HourVideo](https://arxiv.org/abs/2411.04998) |
| Retrieval before generation | Which observations should enter the prompt? | [ReMEmbR](https://arxiv.org/abs/2409.13682) |
| Learned memory layers | Can a decoder read selected values as its hidden state changes? | [Memory Layers at Scale](https://arxiv.org/abs/2412.09764) |

## 3. Methods and setup

| Method | What the reader sees | Why include it | Implementation at revision 8939871 |
| --- | --- | --- | --- |
| Recent 768 | Up to the last 768 frames, about 9.6 minutes | Measure the cost of a large prompt without retrieval | [Window selection](code/eval574/longqa/full/fast/engine3.py) |
| RAG@2, 4, 8, 16 | The highest-scoring six-second clips in chronological order | Vary the evidence budget and prefill cost | [Original evaluator](code/runtime/hourvideo/evaluate_hour.py) · [Extended evaluator](code/eval574/longqa/full/fast/engine3.py) |
| Relay RL | An external bank of frame keys and visual values | Allow the reader to change its selection during generation | [Reader](code/runtime/hourvideo/) · [Training](code/archive/) |

**Relay.** A Qwen3-VL-Embedding-2B writer encodes eight frames per six-second clip. At decoder layer 26, each of four heads selects 16 frames for the current token. The reader adds a projection of their weighted values to the token state.

**Training.** [Visual pretraining](code/narration-audit/scale/formal-mean/) uses one frame to query 64 clips and predicts feature maps for the other seven frames of its source clip. The loss combines reconstruction with 0.1 times the source-clip retrieval loss. After 125,504 updates, text queries replace frame queries. [Joint fine-tuning](code/archive/joint.py) uses 46,485 QA examples over 2,906 updates with response and retrieval losses. [Reinforcement learning](code/archive/rl.py) adds 50 updates.

**Evaluation.** The main comparison uses 24 HourVideo Dev videos absent from recorded pretraining, SFT and RL rollouts. All six configurations share the same 511 questions, per-question random seeds, Qwen3-VL-2B-Thinking reader family and BF16 inference. Relay uses trained weights. The comparison measures whole systems, so it cannot isolate the effect of architecture alone.

- One NVIDIA H100 per evaluation worker. The [core worker dependencies](requirements.txt) record the available version pins. The archived environment used Python 3.12, PyTorch 2.9.0, CUDA 12.8 and Transformers 5.27.0. [Environment notes](HANDOFF.md) include model revisions and H200 training kernels. Training-log timestamps span 5.66 hours for pretraining, 9.84 for joint SFT and 3.77 for RL. These elapsed spans include pauses. Total GPU-hours were not recorded reliably.
- Each question gets one sampled response per method with temperature 0.6, top-p 0.95, top-k 20 and a 1,024-token cap. Sampling uses a [per-question stream derived from 1234](code/runtime/hourvideo/sampling.py). Seeds appear in the [question-level records](results/hourvideo-per-question.csv).
- [HourVideo](https://huggingface.co/datasets/HourVideo/HourVideo) gates access and lists Apache-2.0 for its dataset. The underlying videos require separate [Ego4D access](https://ego4d-data.org/docs/start-here/).

## 4. Results

[Matched HourVideo Dev results](results/HourVideo-unseen.csv). Lower time to first token (TTFT) and higher accuracy are better. Truncated responses count as incorrect.

| Method | Median TTFT (ms) | Correct / 511 | Accuracy | Truncated |
| --- | ---: | ---: | ---: | ---: |
| Recent 768 | 4,145.2 | 152 | 29.75% | 28 |
| RAG@2 | 107.9 | 107 | 20.94% | 179 |
| RAG@4 | 188.1 | 127 | 24.85% | 138 |
| RAG@8 | 326.9 | 129 | 25.24% | 101 |
| RAG@16 | 635.9 | 143 | 27.98% | 66 |
| Relay RL | 47.0 | 123 | 24.07% | 125 |

**Timing.** The [timer](code/runtime/hourvideo/bench.py) synchronizes CUDA around wall-clock readings. Timing includes online retrieval, prompt preparation, prefill and sampling the first token, which can be a reasoning token. Offline indexing is excluded. The original evaluator warms up with synthetic frames for both text and image options. The extended workers prefill one question at a time and batch subsequent decoding. Only Relay and RAG@2 have comparable unbatched end-to-end measurements.

**Uncertainty and checks.** RAG@16's median TTFT was **13.52 times** Relay's. Relay minus RAG@16 accuracy was **−3.91 percentage points**. A paired bootstrap resampling 24 videos with replacement 10,000 times (seed 42) yields a 95% interval of **−9.74 to +1.61 points**. The interval includes zero, so the accuracy difference is inconclusive. We check matched IDs, shared seeds, truncations, correct counts and median timings. The five-choice chance level is 20%. An empty-bank run failed before scoring.

**Comparison with published work.** The [HourVideo paper](https://arxiv.org/abs/2411.04998) reports 37.3% for Gemini Pro 1.5. Our highest observed accuracy was 29.75% with Recent 768. The model, video coverage and question subset differ, so the published figure provides context only.

## 5. Discussion

![HourVideo accuracy versus median time to first token](results/hourvideo-511.png)

Increasing the retrieval budget from two to sixteen clips raised observed accuracy by 7.04 points while adding 528 ms to median TTFT. Relay had the shortest delay before generation. For a robot waiting for a usable answer, the next measurement should include live indexing and time to the final answer. The 125 truncated Relay responses also warrant a longer-budget test.

**Where did the 20-answer gap arise?** [Paired completion counts](results/paper-stats.txt) show that on 348 questions where both finished, Relay answered 110 correctly and RAG@16 answered 113. Cases where only one finished account for the other 17 answers of the net gap. A longer decoding budget could change both methods, so this breakdown cannot predict the effect of lifting the cap.

**Does visual pretraining transfer?** On [510 held-out Ego4D questions](results/ego-transfer-8.csv), the pretrained reader ranked an annotated clip first 137 times after 500 supervised updates, versus 94 from scratch. By update 2,906 the counts were 195 and 189. [Final answer accuracy](results/ego510-sonnet.csv) was 33.14% versus 32.16%. With one run per initialization, the strongest evidence concerns early retrieval. The 64 development questions are excluded.

## 6. Repository layout

- [code/narration-audit/scale/](code/narration-audit/scale/) contains visual pretraining and pilot studies.
- [code/archive/](code/archive/) contains the final joint training and RL workers.
- [code/runtime/](code/runtime/) and [code/eval574/](code/eval574/) contain inference workers and evaluation scripts.
- [results/](results/) contains metrics, logs, figures and checkpoint checksums.
- [tools/](tools/) contains CPU verification and analysis scripts.

## 7. How to reproduce

Recompute Section 4 from the released per-question records in seconds on a CPU. Python 3.10+ and the standard library suffice.

```bash
git clone https://github.com/mom-3/relay-ego4d.git
cd relay-ego4d
python3 tools/verify.py
python3 tools/main_result.py
python3 tools/paper_stats.py
```

The first command after cloning and entering the repository checks training logs and both benchmarks. The second prints all six rows, the paired accuracy interval and the TTFT ratio. The third reproduces the completion breakdown, history groups, quartiles and intervals in [paper-stats.txt](results/paper-stats.txt).

**Rerunning inference** requires licensed video, the evaluation manifests, private checkpoints and a compatible CUDA environment. The public files support reanalysis. They cannot regenerate model outputs on their own. See [worker entry points and dependencies](HANDOFF.md) and [checkpoint hashes](results/checkpoints/).

## 8. AI tool use

| Tool | Use | Check |
| --- | --- | --- |
| OpenAI Codex | Code organization, literature review, paper and README drafting, figures, slides and [statistical analysis](tools/paper_stats.py) | Recomputed table entries from individual records and checked against archived summaries |
| Claude Sonnet 5 | Scored nonempty Ego4D answers using a text rubric | [Second judge audit](results/ego-judge-audit.csv) with different instructions. HourVideo uses option correctness. |

## 9. License and citation

Project code is released under the [MIT License](LICENSE). The [Qwen3-VL-2B-Thinking](https://huggingface.co/Qwen/Qwen3-VL-2B-Thinking) and [Qwen3-VL-Embedding-2B](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B) model cards list Apache-2.0. Model weights, private fine-tuned checkpoints and licensed videos are excluded. Dataset terms are described in Section 3.

```bibtex
@misc{relay2026sllm,
  title = {Relay: Learning to Retrieve from Long-Horizon Video},
  author = {Zhang, Hongfei},
  year = {2026},
  note = {SLLM Fall 2026 Final Project, Columbia University},
  url = {https://github.com/mom-3/relay-ego4d}
}
```
