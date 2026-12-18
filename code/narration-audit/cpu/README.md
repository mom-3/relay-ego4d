# Ego4D CPU screening

This run reads the local Ego4D v2 metadata, narration.json, cleaned QA parent IDs and the project's Wave 1 and 1b indexed JPEG caches. No video was downloaded or sent to an inference service. Model verification, semantic uniqueness, and annotation correctness remain untested on these candidates.

## Protocol

- Select parents with at least one explicit train flag in the four metadata splits. Reject any val, test, multi, grouped, stereo, concurrent, gapped or locally reserved validation parent. Skip marked redactions and 6 s either side. This is a metadata screen. Before training, reserve held-out parents across all experiments, including QA SFT.
- Match camera-wearer action statements with an English verb allowlist and at least one content word. Discard unsure text. Merge near repeats of the same normalized description within 3 seconds. For cached footage exclude matching repeated labels spanning more than 3 seconds within the same clip. When an event occurs in overlapping clips, keep the copy farthest from a chunk boundary. Different annotator paraphrases may remain.
- A narration timestamp is a point in the parent video. center_s is that point, not a measured event midpoint. offset_s is relative to the selected chunk. edge=1 if within 1 s of its start or end. The 8 decoded frames are sparse and the action can occur outside them.
- OpenCV uses all eight 448×256 JPEG frames per selected chunk. Reject decode/shape failure, at least six nearly blank frames, or max successive gray difference <0.35 at 112×64. Mark for review any blank frames, at least four dark/bright/low-contrast frames, lower median Laplacian variance <35, or max successive gray difference <2. No tuning against held-out labels. These heuristics cannot establish whether a described object is visible.
- Additional review flags route edge cases, some pronouns and generic movements out of the candidate pool. Candidates may still be false positives. Pilot uses seed 12319, round robin over parent videos with one narration per distinct clip and chunk, no QA or activity balancing. It is a verification queue, not gold data.
- missing.tsv lists timing and text only for parents without cached clips. For these the repeated-label test is parent-wide and the first/last three seconds are excluded. The older 377-parent shortlist required ten events per parent and excluded entire redacted videos. This sweep also includes sparse parents and uses interval filtering. Parents with only partial local caches are checked only inside cached clips.
- The source column records parent overlap with the QA dataset. new means outside the cleaned QA parents. Raw frames are never packaged.

## Reproduce

Use the supplied requirements.txt and a separate output directory. DATA points to the directory containing ego4d_meta and the Ego4D JPEG caches.

    python filter_text.py "$DATA" "$CLEANED_QA_JSONL" work
    python vision.py "$DATA" work
    python finish.py work

summary.json contains aggregate checks. screened.tsv and quality.csv join on clip and chunk. Only pilot.tsv is intended for a first small verification run. Keep all annotations under the applicable data terms.

## Verification cost scenarios

costs.csv compares only Qwen3-VL-8B-Instruct verification, one call per chunk. Assumptions are 8 independent 448×256 images at 112 tokens each plus 200 prompt tokens and 64 output tokens. A second scenario doubles the image token allowance to account for possible resizing. Token estimates are not API usage logs. Prices read 2026-12-12 from OpenRouter's endpoint API ($0.25/M input and $0.75/M output) and Nebius's spot API (us-central1 H200 $2.086 per GPU hour). No measured throughput for this model. Scenarios exclude storage, transfers, retries, tax and credit purchase fees. Running costs.py after finish.py reproduces costs.csv.
