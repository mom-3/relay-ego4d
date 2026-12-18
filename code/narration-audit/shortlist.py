"""Metadata-only shortlist. No footage downloads. Run with python shortlist.py DATA_ROOT QA_JSONL."""
import json,ijson,sys,re,csv,collections
from pathlib import Path
D=Path(sys.argv[1]); qa={json.loads(l)['video_uid'] for l in open(sys.argv[2]) if l.strip()}
meta=json.load(open(D/'ego4d_meta/ego4d.json'))
videos={v['video_uid']:v for v in meta['videos']}
val={p.name.split('.')[0] for p in (D/'ego4d_val_chunks_jpeg').glob('*.idx.npy')}
blocked={c['video_uid'] for c in meta['clips'] if c['clip_uid'] in val}
blocked.update(v for v,m in videos.items() if any(z not in (None,'train') for k,z in m.items() if k.startswith('split_')))
# Conservative screen for concrete visible manipulations, deliberately low recall.
pat=re.compile(r'^#c\s+c\s+((?:picks?|puts?|places?|takes?|opens?|closes?|lifts?|drops?|holds?|turns?|pushes?|pulls?|inserts?|removes?|cuts?|slices?|chops?|pours?|stirs?|mixes?|washes?|wipes?|scrubs?|peels?|folds?|unfolds?|carries|moves?|grabs?|tightens?|loosens?|screws?|unscrews?|connects?|disconnects?|attaches?|detaches?|presses?|rolls?|ties|unties|writes?|draws?)\s+.+)$')
skip=set('a an the my his her its their some another one other to from into onto of on off in up over down out for with around at under it this that them something himself herself hands hand arms arm head left right both fingers finger back and side c'.split())
def normalize(x):
 if 'unsure' in x.lower():return
 z=pat.match(' '.join(x.lower().split()))
 if not z:return
 tok=re.findall('[a-z]+',z[1])
 if any(t not in skip and len(t)>2 for t in tok[1:]):return ' '.join(tok)
result=[]; counts=collections.Counter()
with open(D/'ego4d_meta/v2/annotations/narration.json','rb') as f:
 for v,r in ijson.kvitems(f,'',use_float=True):
  if v not in videos:continue
  m=videos[v];narr=[n for k,t in r.items() if k.startswith('narration_pass_') and t for n in t.get('narrations',[])]
  if not narr:continue
  counts['parents']+=1
  if v in qa:continue
  counts['outside']+=1
  if v in blocked or m['is_grouped'] or m['concurrent_sets'] or m['is_stereo'] or m['gaps'] or m['has_redacted_regions'] or m['redacted_intervals']:continue
  counts['eligible']+=1
  dur=m['duration_sec']; events=collections.defaultdict(list)
  for n in narr:
   t=n['timestamp_sec'];z=normalize(n['narration_text'])
   if z and 3<=t<=dur-3:events[z].append(t)
  times=sorted(min(ts) for ts in events.values() if max(ts)-min(ts)<=3)
  if len(times)<10:continue
  result.append((v,round(dur,2),len(times),len(set(int(t//6) for t in times)),int(any(m[k]=='train' for k in m if k.startswith('split_'))),' '.join((m.get('scenarios') or [''])[0].split())))
result.sort(key=lambda x:-x[3])
print(counts,len(result),sum(x[2] for x in result),sum(x[3] for x in result),sum(x[4] for x in result),sum(x[2] for x in result if x[4]))
with open('candidate_parents.csv','w') as f:
 w=csv.writer(f);w.writerow(['parent_uid','duration_s','text_candidates','distinct_6s_bins','explicit_train','scenario']);w.writerows(result)
