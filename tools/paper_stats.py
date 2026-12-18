"""Paired uncertainty and completion analysis for the matched HourVideo cohort."""
from collections import Counter
from statistics import median, quantiles
from random import Random
from verify import read,check_hour


def main():
    check_hour()
    arms = ('rl','rag2','rag4','rag8','rag16','recent768')
    data = {a:{} for a in arms}
    for r in read('hourvideo-per-question.csv'):
        if r['subset']=='unseen':
            data[r['arm']][r['video'],r['idx']] = r
    keys = sorted(set.intersection(*(set(d) for d in data.values())))
    size = Counter(k[0] for k in keys)
    rng = Random(42)
    draws = [rng.choices(sorted(size), k=len(size)) for _ in range(10000)]
    def ci(scores):
        values = sorted(100*sum(scores[v] for v in vs)/sum(size[v] for v in vs) for vs in draws)
        return round(values[250],2), round(values[9749],2)
    for a in arms:
        rows = [data[a][k] for k in keys]
        scores = Counter()
        delta = Counter()
        for k,r in zip(keys,rows):
            scores[k[0]] += int(r['hit'])
            delta[k[0]] += int(data['rl'][k]['hit']) - int(r['hit'])
        times = [float(r['ttft_ms']) for r in rows]
        quart = quantiles(times,n=4,method='inclusive')
        print(a,'accuracy CI',ci(scores),'RL minus arm CI',ci(delta),'TTFT quartiles',*[round(x,1) for x in quart],
              'median prompt',median(int(r['prompt_tokens']) for r in rows),
              'completed accuracy',round(100*sum(scores.values())/sum(r['truncated']=='0' for r in rows),2))
    print('paired counts by truncation (Relay, RAG16), then hits')
    for i in '01':
        for j in '01':
            ks = [k for k in keys if data['rl'][k]['truncated']==i and data['rag16'][k]['truncated']==j]
            print(i,j,len(ks),*[sum(int(data[a][k]['hit']) for k in ks) for a in ['rl','rag16']])
    print('videos with fewer correct, equal, more correct for Relay than RAG16')
    d = Counter()
    for k in keys:
        d[k[0]] += int(data['rl'][k]['hit'])-int(data['rag16'][k]['hit'])
    print(Counter((x>0)-(x<0) for x in d.values()))
    print('chunks range',min(int(r['chunks']) for r in rows),max(int(r['chunks']) for r in rows))


def by_length():
    print('History in six-second chunks, questions, median TTFT and interquartile range (ms)')
    data = read('hourvideo-per-question.csv')
    for lo, hi in [(0,300),(300,500),(500,1000)]:
        for a in ('rl','rag2','rag16','recent768'):
            r = [x for x in data if x['subset']=='unseen' and x['arm']==a and lo<=int(x['chunks'])<hi]
            print(lo,hi,a,len(r),*[round(v,1) for v in quantiles([float(x['ttft_ms']) for x in r],n=4,method='inclusive')])


if __name__=='__main__':
    main()
    by_length()
