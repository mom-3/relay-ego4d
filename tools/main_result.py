"""Recompute HourVideo results and paired video bootstrap using only Python."""
import random
from collections import Counter
from statistics import median
from verify import check_hour, read


def main():
    check_hour()
    methods = ('rl', 'rag2', 'rag4', 'rag8', 'rag16', 'recent768')
    data = {a: {} for a in methods}
    for r in read('hourvideo-per-question.csv'):
        if r['subset'] == 'unseen':
            data[r['arm']][r['video'], r['idx']] = r
    keys = sorted(set.intersection(*(set(d) for d in data.values())))
    sizes = Counter(v for v, _ in keys)
    assert len(keys) == 511 and len(sizes) == 24
    hits, times = {}, {}
    for a in methods:
        rows = [data[a][k] for k in keys]
        hits[a] = sum(int(r['hit']) for r in rows)
        times[a] = median(float(r['ttft_ms']) for r in rows)
        print(f'{a:10} {hits[a]}/511 {100*hits[a]/len(keys):.2f}%  {times[a]:.1f} ms')
    delta = Counter()
    for k in keys:
        delta[k[0]] += int(data['rl'][k]['hit']) - int(data['rag16'][k]['hit'])
    rng = random.Random(42)
    draws = []
    for _ in range(10000):
        videos = rng.choices(sorted(sizes), k=len(sizes))
        draws.append(100 * sum(delta[v] for v in videos) / sum(sizes[v] for v in videos))
    draws.sort()
    print(f"Relay minus RAG@16: {100*sum(delta.values())/len(keys):.2f} pp "
          f"(95% CI {draws[250]:.2f}, {draws[9749]:.2f}), "
          f"median TTFT ratio RAG@16 / Relay: {times['rag16']/times['rl']:.2f}x")


if __name__ == '__main__':
    main()
