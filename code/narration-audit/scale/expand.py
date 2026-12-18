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
pat=re.compile(r'^#c\s+c\s+((?:picks?|puts?|places?|takes?|opens?|closes?|lifts?|drops?|holds?|turns?|pushes?|pulls?|inserts?|removes?|cuts?|slices?|chops?|pours?|stirs?|mixes?|washes?|wipes?|scrubs?|peels?|folds?|unfolds?|carries|moves?|grabs?|tightens?|loosens?|screws?|unscrews?|connects?|disconnects?|attaches?|detaches?|presses?|rolls?|ties|unties|writes?|draws?|touches|adjusts|throws|scoops|paints|dips|cleans|hits|passes|fixes|rubs|rinses|operates|shakes|spreads|applies|raises|flips|collects|arranges|stretches|scrolls|covers|swings|packs|hangs|measures|sweeps|sews|knits|straightens|digs|bends|switches|sprays|smoothens|rotates|returns|lowers|aligns|scrapes|squeezes|kneads|marks|drills|molds|adds|transfers|plucks|uproots|irons|taps|flattens|drags|breaks|trims|wraps|unrolls|unwraps|fastens|slides|installs|squeezes|snaps|stacks|fills|rakes|hammers|brushes|plugs|unplugs|unpacks|untangles|hooks|spins|empties|pins|smears|grinds|hangs|sticks|shifts|clips|releases|pulls|peels|loosens|cracks|burnishes|polishes|sands|replaces|slices|scratches|spoons|sifts|tucks|shuffles|flips|slides|tears|traces|loads|unloads|sets|fastens|separates|screws|discards|wets|scoops|screws|ties|welds|repairs|plants|threads|peels|tilts|scoops|joins)\s+.+)$')
skip=set('a an the my his her its their some another one other to from into onto of on off in up over down out for with around at under it this that them something himself herself hands hand arms arm head left right both fingers finger back and side c'.split())
def normalize(x):
 if 'unsure' in x.lower():return
 z=pat.match(' '.join(x.lower().split()))
 if not z:return
 tok=re.findall('[a-z]+',z[1])
 if any(t not in skip and len(t)>2 for t in tok[1:]):return ' '.join(tok)
import numpy as np, bisect
out=Path(sys.argv[3]);out.mkdir(exist_ok=True)
dirs={p.name.split('.')[0]:p.parent for p in D.glob('ego4d_wave1*_sft_chunks_jpeg/*.idx.npy')}
clips=collections.defaultdict(list)
for c in meta['clips']:
 if c['clip_uid'] in dirs:clips[c['video_uid']].append(c)
lim=collections.Counter()
fields='parent clip chunk center_s offset_s edge source pass text'.split()
with open(out/'cached.tsv','w') as f1,open(out/'missing.tsv','w') as f2,open(D/'ego4d_meta/v2/annotations/narration.json','rb') as f:
 w1,w2=[csv.writer(o,delimiter='\t') for o in (f1,f2)]
 for w in w1,w2:w.writerow(fields)
 for v,r in ijson.kvitems(f,'',use_float=True):
  if v not in videos:continue
  m=videos[v]
  if v in blocked or m['is_grouped'] or m['concurrent_sets'] or m['is_stereo'] or m['gaps']:continue
  if not any(m[k]=='train' for k in m if k.startswith('split_')):continue
  events=collections.defaultdict(list); dur=m['duration_sec']
  for p,d in r.items():
   if not p.startswith('narration_pass_') or not d:continue
   for n in d['narrations']:
    t=n['timestamp_sec'];x=n['narration_text'];z=normalize(x)
    lim['input']+=1
    if not z or t<0 or t>=dur:continue
    if m['has_redacted_regions'] and not m['redacted_intervals']:continue
    if any(i['start_sec']-6<=t<i['end_sec']+6 for i in m['redacted_intervals'] or []): continue
    events[z].append((t,p,' '.join(x.split())))
  windows=[]
  for c in clips[v]:
   uid=c['clip_uid'];b=np.load(dirs[uid]/(uid+'.bounds.npy'))
   start=c['video_start_sec'];end=min(c['video_end_sec'],start+b[-1,1])
   windows.append((start,end,uid,b))
  for z,a in events.items():
   a.sort(); times=[e[0] for e in a]; last=-100
   for t,p,x in a:
    if t-last<=3:continue
    last=t
    if not windows:
     if times[-1]-times[0]<=3 and 3<=t<=dur-3:
      w2.writerow([v,'','',round(t,4),'','','qa' if v in qa else 'new',p,x]);lim['missing']+=1
     continue
    opts=[]
    for start,end,uid,b in windows:
     if not start<=t<end:continue
     l=bisect.bisect_left(times,start);h=bisect.bisect_left(times,end)
     if times[h-1]-times[l]>3:continue
     y=t-start;j=int(np.searchsorted(b[:,0],y,side='right')-1)
     if j<0 or y>=b[j,1] or b[j,1]-b[j,0]<3:continue
     diff=y-b[j,0];edge=min(diff,b[j,1]-y)
     opts.append((edge,uid,j,diff))
    if opts:
     e,c,j,dt=max(opts);w1.writerow([v,c,j,round(t,4),round(dt,4),int(e<1),'qa' if v in qa else 'new',p,x]);lim['cached']+=1
print(lim)
