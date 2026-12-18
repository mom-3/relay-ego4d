# Ego4D narration verification pilot

The verifier uses Qwen/Qwen4-35B-A3B at c93e56b88723044caa5fb44d752795e41f7a0cc8. Its fixed eight-frame examples are the earlier audit samples 17 and 31. The prompt and strict boolean schema are in client.py. Model-visible inputs include two demonstrations, a third set of eight images and one claim. No filenames, times, split labels or control flags are given to the model. The controller keeps every original claim that receives three true flags. Model acceptance does not certify truth.

## Sampling

The source is the 10,000-row CPU-screened pilot. We select 1,000 distinct parents using seed 62553. The demonstration parents are excluded. A further 100 claims use another visually screened chunk at least four chunk indices away in the same clip, with at least one differently worded event. Another 100 claims use a different parent with no shared scenario labels. These are proxy negatives. A randomly substituted clip can still show the action. They measure acceptance of substitutions, not a labeled false-positive rate. An original claim can also be incorrect. The specific flag is about textual specificity alone.

## Reproduce

Use only licensed local training frames. For prepare.py use a working directory with ../sample.csv from the 32-example audit, ../cpu/work/pilot.tsv and ../cpu/work/screened.tsv from CPU screening, and the Ego4D metadata and two Wave 1 JPEG caches in ~/data. Run prepare.py with numpy to create frames/, examples.json and manifest.json. The included manifest can alternatively be used to locate each clip and chunk in the authorized caches. Do not send raw images to third-party inference endpoints.

Place a pinned Qwen4 snapshot in Qwen4/ using fetch.py with model.json. A CUDA 13.0 H200 with Python 3.12, development headers and vLLM 0.35.0rc1.dev881+gcfdd6fb5a was used. The vLLM command in serve.sh listens on localhost only. Activate env/ and run python client.py 12 2 to smoke test. After inspection run python client.py 1200 12. The client skips existing IDs in verdicts.jsonl. Use a clean directory if prompts or data change. Run python summarize.py --final to validate and regenerate pilot-verdicts.csv and accepted.jsonl. The accepted file excludes all controls. In the CSV, frames is the clip ID with a zero-based chunk index suffix. source_index is zero-based in the selected original list. Control results pair with the original having the same source_index.

## Placement experiment and output files

The CPU condition uses the vLLM default pinned host n-gram table. The GPU condition overrides --engram-config to keep the table in VRAM. Both use the same H200 in eu-west1, BF16 model, native NVFP4 KV cache, FP8 attention indexer cache, eager execution, prefix caching, temperature zero, thinking disabled, fixed examples and concurrency 12. Both use 24 warm-ups followed by the same 96 requests. The CPU server also had a 12-request smoke test before this benchmark. Cache state and request scheduling can vary. These short runs do not resolve speed differences of a few percent.

The final pilot uses the first 120 GPU results plus 1,080 additional GPU requests, all in the same process. CPU and repeat results are for diagnostics only. The repeat is on the already running GPU-only server. timing.py and repeat_check.py use the measured 96, not warm-ups. The comparison is end-to-end request throughput including client processing. Pricing in timing.py is an estimate at $2.301 per GPU-hour, excluding deployment, downloads, downtime and storage.

The source_index maps to an original ID by adding 1. pilot-verdicts.csv includes all three flags and all controls. paired.csv matches each substitution to its original. retained-for-review.csv only lists accepted originals, with three supplementary review indicators. Blank cells denote untested cases. accepted.jsonl preserves the raw model acceptance and includes disputed entries. Do not treat these as ground truth. Only the case text and identifiers are packaged. The private deployment is not required for reanalysis.

To replay the two placement measurements, run bash compare.sh cpuplace after launching serve.sh. Stop the first server and launch gpu.sh, then run bash compare.sh gpuplace. Initialize verdicts.jsonl with gpuplace/verdicts.jsonl in an empty scratch directory before running pilot.sh for the remaining requests. Finally use bash compare.sh repeat. Keep the included result directories separate when replaying.

## Findings

666 of 1,000 original pairs passed, 26 of 100 same-clip substitutions passed and 9 of 100 other-parent substitutions passed. In 21 same-clip pairs both the original and alternate time were accepted. Some events genuinely recur. For a unique-time retrieval task, do not assume the accepted original timestamp is the sole positive. The eight camera frames often fail to capture the transition between states. See visual-notes.md.

CPU table storage freed 38.15 GiB of model allocation (66.28 GiB vs 104.43 GiB). No substantial throughput penalty was observed. CPU and GPU decisions disagreed on 8/96, while two GPU-only passes disagreed on 7/96. This is not a controlled attribution to memory placement. Adaptive scheduling and finite precision can affect results. The last 1,080 GPU requests took 172.80 s, about 6.25 pairs/s or $0.102 per 1,000 at the quoted spot price, excluding cold start and validation overhead.

For deployment use Python 3.12, vLLM nightly commit cfdd6fb5a81a74fe654ba637e9851692336c6ee3, torch 2.14.0, transformers 5.27.1, ninja and Python development headers. Use the same GNU/Linux environment for the comparison scripts. Activation of the virtual environment is assumed by the helper scripts. The CUDA caches can take several minutes to build. The provided pinned model metadata is for weight verification. No credentials or live endpoints are included.
