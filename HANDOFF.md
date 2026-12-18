# Resuming Relay

See the [results overview](README.md) for matched evaluation results. This standalone snapshot omits private artifacts and replaces deployment identifiers with placeholders.

## Start here

1. Run `python3 tools/verify.py` from this directory. For the two training curves, plot the CSV columns against `step`. Blank fields mean the metric was not logged at that step. The pretraining windows are weighted by query count.
2. For an experiment, start from a fresh working directory. These are historical research scripts with relative imports, fixed local paths, checkpoint rotation and some module-level execution. Inspect the relevant entry point first. Use separate directories for runs with the same checkpoint filenames. None of the verification commands start a model, launch a VM or call a judge.
3. Locate the private data and weights below. This is a source and results archive. A Git clone alone cannot rerun the model. No active workers or automatic relaunch jobs are needed to read it.

## Where the work lives

| Path | Contents |
|---|---|
| [Early experiments](code/narration-audit/scale/) | Narration supervision, slot vs frame retrieval, aggregation, entropy diagnostics, visual Step 1/2, Mean QK, QA500 and earlier frozen-Writer SFT trials. See [pilot logs](results/pilots/). |
| [Formal pretraining](code/narration-audit/scale/formal-mean/) | `plan.py` selects 10,907 clips, constrained by the cleaned QA manifest. Training targets are visual. There are 685,397 six-second chunks, 5,483,176 queries and 125,504 updates. See `model.py`, `full.py`, the optimized `stream*.py` variants, `static_full.py`, and [profiling notes](code/narration-audit/scale/formal-mean/graph_notes.md). Shared base, data and video_memory dependencies were supplied from the Mean QK experiment. |
| [Joint training](code/archive/) | Final training source recovered from the worker. `joint.py` trains Reader, memory and Writer LM with frozen vision, batch 16, one epoch and global gradient norm limit 1. The LR schedule uses 145 warmup steps, a stable phase through 2,615 and exponential decay to 0.1 of peak. `restart.py` and checkpoint helpers retain the recovery path. The [earlier joint snapshot](code/narration-audit/scale/joint16/) has the plan and RL pool builders. |
| [RL](code/archive/rl.py) | 50 DAPO-style updates from final SFT, including vision. See [objective](code/archive/objective.py), [judge client](code/archive/client_judge.py) and [broker](code/judged/broker.py). RL training used its own 384-token rollout cap and development procedure. The later sampled evaluation used 1,024. |
| [Runtime sources](code/runtime/) | Python source extracted from the actual Ego4D evaluation, scratch training and HourVideo worker bundles. Separate copies keep worker-specific changes. For Ego4D see `ego/memory_eval.py`, `ego/rag_eval.py` and `ego/sampling.py`. |
| [Ego4D analysis](code/eval574/talk/sampled/) | Sampling, scoring, judge audits and comparison scripts. [Report builders](code/eval574/talk/) expect original private inputs. `results/legacy` contains earlier pilot and superseded baseline measurements. |
| [HourVideo](code/eval574/longqa/) | Exposure and question preparation, original two-arm evaluation, then the [parallel implementation](code/eval574/longqa/full/fast/) for RAG@4/8/16 and Recent 768. The extended workers used dispatch3, engine3 and split_attn with the common HourVideo bundle. |
| [W&B import](tools/wandb/) | Historical log conversion, upload and read-back checks. Requires wandb and WANDB_ENTITY. The published run IDs are deterministic. Existing runs must not be overwritten. Use a separate project for a new import. |

## Data, environment and provenance

- The original local recovery directory is `~/runs/ego4d-access`. Its `archive/` holds private `banks/`, `plan.json`, `rlpool.json`, `baseline.json`, and the checkpoint files. The initial weights `init.pt` match the SHA-256 of the formal pretraining `last.pt`. `preweights.pt` is the pre-decay SFT state, `final.pt` is step 2,906 and `rlfinal.pt` is RL step 50. [Checksums](results/checkpoints/) identify these files. The scratch checksum belongs to a different run. The hash of banks.sha256 identifies the local shard manifest.
- The original pretraining source was under `~/runs/vm4-20261204/narration-audit/scale/` on the old VM. Its recovered source is also available locally under `~/runs/ego4d-access/wb/snap/scale/`. Training and evaluation use different bank layouts. Keep each plan and its bank files together.
- Licensed Ego4D wave inputs, JPEG packs, question text, references, generated answers, raw judge caches, model parameters, secrets, cloud provisioning and watchdog state are not in this branch. The underlying repository also contains the video data generation and Phase 4 code. For HourVideo use the [official data access process](https://huggingface.co/datasets/HourVideo/HourVideo). Do not move licensed data into the repo.
- Workers used Python 3.12, PyTorch 2.9.0, torchvision 0.24.0 (CUDA 12.8), transformers 5.27.0, OpenCV headless, Pillow, Accelerate, Jinja2 and Google Cloud Storage. H200 kernels target SM90 and require nvcc. The evaluation used Qwen3-VL-Embedding-2B at `9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda` and Qwen3-VL-2B-Thinking at `33e0ad94c327808ebc7d3bbc97e78e600f1eeecd`. Local directories use these model names without the organization prefix.
- Pretraining expects its private plan, numbered JPEG banks and explicit `go` marker. Accelerator-specific variants require their matching native extensions. Joint SFT uses its own plan, init.pt and banks. RL also requires a working private judge socket. Check the paths in each source before use. Archived templates can reference retired cloud locations. Credentials are external. The packaged judge and dataset clients use environment variables.
- Only source compilation and archived results were checked during this export. The full training and inference pipelines were not rerun.

## Open questions and incomplete work

- Empty-bank HourVideo failed before the first scored batch. The [experimental worker](code/eval574/longqa/full/fast/off/off.py) allocated a BF16 cache, but received FP32 states at Store.update. On a future run, match each cache tensor to its actual prefill dtype, compare logits to the unbatched Reader, and verify all question IDs and seeds. Preserve the eight image-option questions. Compare true memory, empty memory and a mismatched video on the same 511 examples. The 20% line is a theoretical chance level only.
- For a complete six-method Dev table, finish only the [missing cells](results/hourvideo-missing.csv). Video keys are the first 16 lowercase hex characters of SHA-256 over the UTF-8 source video ID. Use the same per-question stream and the same 1,024-token budget before merging. Keep separate any longer-budget sensitivity study.
- Investigate clipping frequency and head redundancy using the gradient logs and [diagnostics](results/diagnostics/). Separate pretraining effects on retrieval from answer accuracy. Compare against KV-cache compression at matched GPU memory and measure live write cost as well as end-to-end latency.
