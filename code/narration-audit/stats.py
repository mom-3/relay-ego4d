exec(open('sheets.py').read().split('rng=random')[0])
tot=collections.Counter(); labels=collections.Counter();overlap=collections.Counter()
for v,cs in group.items():
 parents=set()
 for c in cs:
  b=np.load(dirs[c]/(c+'.bounds.npy')); off=m[c]['video_start_sec']
  tmax=min(b[-1,1],m[c]['video_end_sec']-off)
  tot['clips']+=1;tot['chunks']+=len(b);tot['duration_gap_gt1']+=abs(b[-1,1]-(m[c]['video_end_sec']-off))>1
  slots=collections.defaultdict(set); items=[];have=set()
  for i,(t,p,x) in enumerate(by.get(v,[])):
   y=t-off
   if 0<=y<tmax:
    j=int(y//6); assert b[j,0]<=y<b[j,1]+1e-4
    z=' '.join(re.findall(r'\w+',x.lower()))
    items.append((z,j,y,p));have.add(j);slots[z].add(j);parents.add(i);labels[z]+=1
  tot['events']+=len(items);tot['annotatedclips']+=bool(items);tot['chunks_with_narr']+=len(have)
  tot['new_chunks']+=sum((c,j) not in q for j in have)
  keep=set()
  for z,j,y,p in items:
   unsure='unsure' in z
   repeat=len(slots[z])>1
   tot['unsure']+=unsure;tot['other']+=z.startswith('o ');tot['repeat_multiple_chunks']+=repeat
   tot['edge_1s']+=min(y-b[j,0],b[j,1]-y)<1
   if not unsure and not repeat and z.startswith('c ') and len(z.split())>=5:keep.add(j)
  tot['candidate_chunks']+=len(keep);tot['new_candidate']+=sum((c,j) not in q for j in keep)
 tot['parent_events']+=len(parents);tot['parents_covered']+=bool(parents)
print(tot);print(labels.most_common(8));print(len(by),len(q))
