from figures import *
with tarfile.open('sample.tar') as f:r=json.load(f.extractfile('trace/2849.json'))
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
ax.grid(False);ax.set_xticks(ticks,[f'{w}\n{t+1}'for w,t in zip(labels,ticks)],fontsize=10)
ax.set(xlabel='Generated token and step',ylabel='Clip index (6 seconds each)')
fig.colorbar(im,ax=ax,label='Read weight averaged over four heads')
fig.text(.05,.020,'Relay answer   /   A washing machine',fontsize=12,weight='bold',color=blue)
fig.text(.49,.020,'Orange lines mark the two annotated clips',fontsize=11,color=orange)
save(fig,'example-2849','Where does Relay read as it answers?',r['question'])
