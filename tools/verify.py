"""Recheck the published results with Python 3.10+ and no model or network."""
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def read(name):
    with (RESULTS / name).open(newline="") as handle:
        return list(csv.DictReader(handle))


def unique(rows, keys):
    result = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        assert key not in result, key
        result[key] = row
    return result


def check_metrics(summary, rows, score, latency, completed):
    assert len(rows) == int(summary.get("questions", summary.get("n")))
    hits = sum(int(r[score]) for r in rows)
    assert hits == int(summary.get("hits", summary.get("correct")))
    assert round(100 * hits / len(rows), 2) == float(summary["accuracy_pct"])
    assert sum(not completed(r) for r in rows) == int(summary["truncated"])
    assert round(statistics.median(float(r["ttft_ms"]) for r in rows), 1) == float(summary[latency])


def check_ego():
    data = read("ego-per-question.csv")
    unique(data, ["method", "id"])
    matched = None
    for summary in read("ego510-sonnet.csv"):
        rows = [r for r in data if r["method"] == summary["method"] and r["split"] != "original"]
        ids = {(r["video"], r["id"]) for r in rows}
        if matched is None:
            matched = ids
        assert len(ids) == 510 and ids == matched
        check_metrics(summary, rows, "score", "median_TTFT_ms", lambda r: r["finished"] == "True")
        assert round(statistics.median(float(r["e2e_ms"]) for r in rows), 1) == float(summary["median_E2E_ms"])
    print("Ego4D matched questions verified", len(matched))


def check_hour():
    data = read("hourvideo-per-question.csv")
    by_arm = defaultdict(dict)
    seeds = {}
    for (arm, video, idx), r in unique(data, ["arm", "video", "idx"]).items():
        assert seeds.setdefault((video, idx), r["draw_seed"]) == r["draw_seed"]
        assert not (int(r["hit"]) and int(r["truncated"]))
        by_arm[arm][video, idx] = r
    assert len(by_arm) == 6 and len(seeds) == 1182
    for m, rows in by_arm.items():
        missing = sum(int(r["questions"]) for r in read("hourvideo-missing.csv") if r["arm"] == m)
        assert missing + len(rows) == len(seeds)
    for s in read("hourvideo-live.csv"):
        arms = ["rl", "rag2"] if s["comparison"] == "pair" else list(by_arm)
        common = set.intersection(*(set(by_arm[m]) for m in arms))
        rows = [by_arm[s["method"]][k] for k in common]
        rows = [r for r in rows if s["subset"] in ("all", r["subset"])]
        assert len({r["video"] for r in rows}) == int(s["videos"])
        check_metrics(s, rows, "hit", "single_prefill_median_ms", lambda r: r["truncated"] == "0")
    assert read("HourVideo-unseen.csv") == [s for s in read("hourvideo-live.csv") if s["comparison"] == "all6" and s["subset"] == "unseen"]
    print("HourVideo verified", len(data), "method-question pairs")


def check_training():
    for stage, last, n in [("pretrain", 125504, 492), ("sft", 2906, 2906)]:
        steps = unique(read("Relay-" + stage + ".csv"), ["step"])
        train = [json.loads(line) for line in (RESULTS / "training" / (stage + ".jsonl")).read_text().splitlines()]
        assert train[-1]["step"] == last and train[-1]["split"] == "complete"
        assert sum(r["split"] == "train" for r in train) == n
        for r in train:
            if r["split"] in {"train", "val"}:
                row = steps[str(r["step"]),]
                for k, v in r.items():
                    if k not in ("step", "time", "at") and type(v) in (int, float):
                        assert float(row[r["split"] + "/" + k]) == v
    rl = [json.loads(line) for line in (RESULTS / "training/rl.jsonl").read_text().splitlines()]
    assert rl[-1]["event"] == "complete" and rl[-1]["step"] == 50
    print("Training records verified")


if __name__ == "__main__":
    check_training()
    check_ego()
    check_hour()
