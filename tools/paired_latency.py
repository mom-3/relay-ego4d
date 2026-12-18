"""Within-question comparisons on the matched unseen HourVideo cohort."""
from statistics import median, quantiles
from verify import read

arms = ("rl", "rag2", "rag4", "rag8", "rag16", "recent768")
data = {arm: {} for arm in arms}
for row in read("hourvideo-per-question.csv"):
    if row["subset"] == "unseen":
        data[row["arm"]][row["video"], row["idx"]] = row
keys = sorted(set.intersection(*(set(bank) for bank in data.values())))
assert len(keys) == 511

def compare(arm, metric):
    diff = [float(data[arm][k][metric]) - float(data["rl"][k][metric]) for k in keys]
    print(arm, metric, sum(t > 0 for t in diff), "Relay faster, quartiles in ms",
          *[round(q, 1) for q in quantiles(diff, n=4, method="inclusive")])

for arm in arms[1:]:
    compare(arm, "ttft_ms")
compare("rag2", "e2e_ms")
print("Relay faster than all five at TTFT", sum(
    all(float(data["rl"][k]["ttft_ms"]) < float(data[a][k]["ttft_ms"]) for a in arms[1:])
    for k in keys))
