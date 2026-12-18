from figures import *
with tarfile.open('sample.tar') as f:r=json.load(f.extractfile('trace/2880.json'))
a=np.asarray(r['trace']);g=refs[r['id']]['gold_chunk_ids']
vocab={v:k for k,v in json.load(open('../vocab.json')).items()}
ticks=[];labels=[]
for j,tok in enumerate(r['tokens']):
 word=vocab.get(tok,'').replace('Ġ','').strip()
 if word.isascii() and word.isalpha() and len(word)>2 and (not ticks or j-ticks[-1]>=len(a)/10):
  ticks.append(j);labels.append(word)
print(g,st.mean(a[:,g].sum(1)),np.unique(a.argmax(1),return_counts=True),labels)
fig,ax=plt.subplots(figsize=(12,6))
im=ax.imshow(a.T,origin='lower',aspect='auto',cmap='Blues',vmin=0,vmax=1)
for j,k in enumerate(g):ax.axhline(k,color=orange,lw=1.4,ls='--')
ax.scatter(np.arange(len(a)),a.argmax(1),s=6,color='#075985',zorder=2)
ax.grid(False);ax.set_xticks(ticks,[f'{w}\n{t+1}'for w,t in zip(labels,ticks)],fontsize=10)
ax.set(xlabel='Generated token and step',ylabel='Clip index (6 seconds each)')
fig.colorbar(im,ax=ax,label='Read weight averaged over four heads')
fig.text(.05,.020,'Relay answer   /   The blue bucket and the white bucket',fontsize=12,weight='bold',color=blue)
fig.text(.56,.020,'Reference   /   A blue and white mop bucket and a mop',fontsize=11,color=orange)
save(fig,'example-2880','Retrieval shifts while the answer misses an item',r['question']+'     •     Dots mark the top read. Orange marks the annotated clip.')
