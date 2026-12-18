"""Utilities to reconstruct each true prediction event. No copy of licensed text or media is saved."""
import numpy as np, json, re, collections, csv, bisect
from pathlib import Path
from tokenizers import Tokenizer
A=Path(__file__).resolve().parent
S=A.parent
D=S/'diagnose'
data=Path.home()/'data'
rt=Tokenizer.from_file(str(next(Path.home().glob('.cache/huggingface/hub/models--Qwen--Qwen3-VL-2B-Thinking/snapshots/*/tokenizer.json'))))
paths={p.name.split('.')[0]:p.parent for p in data.glob('ego4d_wave1*_sft_chunks_jpeg/*.idx.npy')}
def bounds(c):return np.load(paths[c]/(c+'.bounds.npy'))
def read(n):
 with np.load(D/(n+'.npz')) as x:return [x[str(i)] for i in range(len(x))]
rows=json.load(open(D/'data.json'));tags=json.load(open(D/'tags.json'))
vp={r['id']:r for r in map(json.loads,open(S/'val.jsonl'))}
val=[vp[t[-1]] for group in tags for t in group]
parents=np.array([r['parent'] for r in val]); pid=np.unique(parents,return_inverse=True)[1]
tokens=[rt.encode(r['text'],add_special_tokens=False) for r in val]
L=np.array([len(t.ids) for t in tokens])
assert np.array_equal(L,np.concatenate(read('lengths')))
g=np.array([q[0] for (_,_,qs,_) in rows for q in qs])
assert np.array_equal(np.repeat(g,L),np.concatenate(read('gold')))
G=np.repeat(g,L);P=np.repeat(pid,L)
B=np.repeat(np.arange(len(rows)),[len(row[2]) for row in rows])
N=len(g);I=np.arange(N)
CB=np.array([min(64,len(bounds(c))-lo) for c,lo,qs,_ in rows])
C=CB[B]
for i,r in enumerate(val):
 c,lo,qs,_=rows[B[i]]
 assert c==r['clip'] and lo+g[i]==r['chunk']
assert len({tuple(t.ids[:3]) for t in tokens})==1
assert np.array_equal(np.array(tokens[0].ids[:3]),rt.encode('The camera wearer',add_special_tokens=False).ids)
def logits(name,collapse=False):
 arr=read(name);assert all(s.shape[2]==c for s,c in zip(arr,CB))
 out=[]
 for s in arr:
  if collapse:s=s.mean(1)
  out.append(np.pad(s,[(0,0)]*(s.ndim-1)+[(0,64-s.shape[-1])],constant_values=-np.inf))
 return np.concatenate(out)
def results(x,y=g,mask=True):
 # returns per-head mean masked NLL and unmasked R1 using the mean probability
 a=x.astype(np.float64)
 if x.ndim==2:a=a[:,None,:]
 ix=np.arange(len(y))
 t=np.exp(a-a[ix,:,y][:,:,None])
 p=(t/t.sum(2,keepdims=True)).mean(1)
 if mask:t*=np.abs(np.arange(64)[None,None,:]-y[:,None,None])!=1
 return np.log(t.sum(2)).mean(1), ((p>p[ix,y,None]).sum(1)==0).astype(float)
def boot(y,p=pid):
 u,b=np.unique(p,return_inverse=True);m=len(u)
 samples=np.random.default_rng(42026).integers(0,m,(4000,m))
 t=np.bincount(b,weights=y)[samples].sum(1)/np.bincount(b)[samples].sum(1)
 return np.round([np.mean(y),*np.quantile(t,[.025,.975])],5)
def auc(delta):return (delta>0)+.5*(delta==0)
def summary(x):return np.round([x.mean(),*np.quantile(x,[0,.25,.5,.75,1])],5)
def parts(text):
 wordlist=list(re.finditer("[a-z]+",text.lower()))
 return wordlist[3], [w for w in wordlist[4:] if w[0] not in skip and len(w[0])>1]
skip=set('a an the my his her its their some another one other to from into onto of on off in up over down out for with around at under it this that them something himself herself hands hand arms arm head left right both fingers finger back and side c he she they then as by away front across towards toward along about above inside outside towards which wearing beside middle'.split())
v=np.array([parts(r['text'])[0][0] for r in val])
cues=[tuple(w[0] for w in parts(r['text'])[1]) for r in val]
def seen_count(i,word):
 return int(np.searchsorted([b for a,b in tokens[i].offsets],word.end(),side='left')+1)
nverb=np.array([seen_count(i,parts(r['text'])[0]) for i,r in enumerate(val)])
ncue=np.array([seen_count(i,parts(r['text'])[1][0]) if cues[i] else L[i]+1 for i,r in enumerate(val)])
start=np.cumsum(L+1)-L-1
end=start+L
def corrected(x,y): # pairwise assignment using centered difference of margins
 i,j=y
 return (x[i,g[i]]-x[i,g[j]])+(x[j,g[j]]-x[j,g[i]])
