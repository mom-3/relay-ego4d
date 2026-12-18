from pathlib import Path as P
import shutil,os,csv,re,zipfile,hashlib
root=P.home()/'paper-overleaf';src=P('/mnt/data/relay-talk')
paper=root/'paper.md';assets=root/'figures/ego4d';data=root/'data/ego4d'
start='<!-- relay-results-start -->';end='<!-- relay-results-end -->'
def refresh():
 old=paper.read_text();a,tail=old.split(start);prev,b=tail.split(end)
 if P('last-section').exists() and prev!=P('last-section').read_text():raise ValueError('User edits in generated section')
 def copy(f,d):
  if not f.exists() or not f.stat().st_size:return False
  path=d/f.name
  if not path.exists() or path.read_bytes()!=f.read_bytes():
   tmp=path.with_suffix(path.suffix+'.partial');shutil.copyfile(f,tmp);tmp.replace(path)
  return True
 content=[]
 for key,title in [('transfer','Full SFT transfer comparison'),('pareto','Matched accuracy and latency'),('scaling','Sensitivity to additional clips'),('dynamic','Multi-hop example with median retrieval movement')]:
  if all(copy(src/(key+'.'+ext),assets) for ext in ('png','pdf')):
   content.append(f'### {title}\n\n![{title}](figures/ego4d/{key}.png)\n\n[Vector figure](figures/ego4d/{key}.pdf)')
 for key,title in [('transfer','Full SFT measurements'),('scores','Accuracy, truncation and timing by subset'),('paired-deltas','Paired differences with video-level bootstrap intervals'),('retrieval-movement','Retrieval movement on multi-hop questions'),('dynamic-weights','Read weights for the median example')]:
  if copy(src/(key+'.csv'),data):content.append(f'[{title}](data/ego4d/{key}.csv)')
 hv=P('/mnt/data/hourvideo-summary.csv')
 if P('../longqa/full/verified').exists() and copy(hv,data) and copy(hv.with_name('hourvideo-comparison.csv'),data):
  content.append('### HourVideo Dev\n\n[Accuracy and latency](data/ego4d/hourvideo-summary.csv) · [Paired differences](data/ego4d/hourvideo-comparison.csv)')
 section='\n'+'\n\n'.join(content)+'\n' if content else prev
 text=a+start+section+end+b
 links=sorted({x for x in re.findall(r'\]\(([^)]+)\)',text) if not x.startswith('https://')})
 assert all((root/p).is_file() and p.startswith(('figures/ego4d/','data/ego4d/')) for p in links)
 if section!=prev:
  tmp=paper.with_suffix('.md.partial');tmp.write_text(text);assert paper.read_text()==old;tmp.replace(paper)
 P('last-section').write_text(section)
 dest=src.parent
 for p in links:copy(root/p, (dest/P(p).parent)) if (dest/P(p).parent).exists() else None
 md=dest/'paper.md'
 if not md.exists() or md.read_text()!=text:md.write_text(text)
 with zipfile.ZipFile(dest/'ego4d-paper.tmp','w',zipfile.ZIP_DEFLATED) as z:
  for p in ['paper.md']+links:z.write(root/p,p)
 (dest/'ego4d-paper.tmp').replace(dest/'ego4d-paper.zip')
 print('Verified',len(links),'relative links',flush=True)
if __name__=='__main__':
 for folder in ['figures','data']:(src.parent/folder/'ego4d').mkdir(parents=True,exist_ok=True)
 refresh()
