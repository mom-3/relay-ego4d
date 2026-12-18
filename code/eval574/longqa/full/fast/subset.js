const fs=require('fs'),PptxGenJS=require('pptxgenjs'),p=new PptxGenJS()
p.layout='LAYOUT_WIDE'
p.title='Relay | HourVideo'
p.author='Relay'
p.theme={headFontFace:'Arial',bodyFontFace:'Arial',lang:'en-US'}
const ink='15242F',mut='485C69',g='136240',gray='DDE5EA',blue='526F87'
const rows=fs.readFileSync('/mnt/data/hourvideo-live.csv','utf8').trim().split(/\r?\n/).slice(1).map(l=>l.split(','))
const names={rl:'Relay RL',rag2:'RAG@2',rag4:'RAG@4',rag8:'RAG@8',rag16:'RAG@16',recent768:'Recent 768'}
{
const r=rows.filter(v=>v[0]=='all6'&&v[1]=='unseen').map(a=>({label:names[a[2]],ms:+a[8],acc:100*a[5]/a[4],n:+a[4],v:+a[3]})).sort((a,b)=>a.ms-b.ms)
const s=p.addSlide()
const t=(v,x,y,w,h,sz=16,c=ink,b=false,align='left')=>s.addText(v,{x,y,w,h,margin:0,fontFace:'Arial',fontSize:sz,color:c,bold:b,align,valign:'middle',paraSpaceAfter:0,paraSpaceBefore:0})
const line=(x,y,x2,y2,color=gray,width=1,dashType='solid')=>s.addShape(p.ShapeType.line,{x:Math.min(x,x2),y:Math.min(y,y2),w:Math.abs(x2-x),h:Math.abs(y2-y),flipV:y2<y,line:{color,width,dashType}})
t('HourVideo on videos unseen in Relay training',.65,.32,12.15,.6,31)
t('Dev subset'+'   •   '+r[0].v+' videos   •   '+r[0].n.toLocaleString('en-US')+' questions   •   Five choices per question',.68,1,12,.38,17,mut)
const hi=Math.ceil((Math.max(...r.map(a=>a.acc))+2.8)/4)*4,lo=Math.min(16,Math.floor((Math.min(...r.map(a=>a.acc))-2.8)/4)*4)
const X=x=>1.5+Math.log10(x/30)/Math.log10(8000/30)*10.8,Y=y=>5.75-(y-lo)/(hi-lo)*3.65
t('Accuracy',.69,1.59,2,.29,15,mut,true)
for(let y=lo;y<=hi;y+=4){
 line(1.5,Y(y),12.33,Y(y),y===20?'859CA8':gray,y===20?1.5:1,y===20?'dash':'solid')
 t(y+'%',.48,Y(y)-.17,.88,.34,14,mut,false,'right')
}
t('Chance',11.25,Y(20)+.035,1.07,.3,13,mut,false,'right')
for(let x of [50,100,200,500,1000,2000,5000])t(x.toLocaleString('en-US'),X(x)-.5,5.82,1,.32,14,mut,false,'center')
t('Median time to first token in ms, log scale',2.7,6.2,8,.4,16,ink,true,'center')
let last=null
for(const a of r)if(!last||a.acc>last.acc){
 if(last)line(X(last.ms),Y(last.acc),X(a.ms),Y(a.acc),'85A3AF',2)
 last=a
}
r.forEach((a,i)=>{
const x=X(a.ms),y=Y(a.acc),c=i===0?g:i===5?'914716':blue
s.addShape(p.ShapeType.ellipse,{x:x-.098,y:y-.098,w:.196,h:.196,fill:{color:c},line:{color:'FFFFFF',width:1}})
t(a.label,x-.91,y-.64+(i===1?.125:0),1.82,.28,14,c,true,'center')
t(a.acc.toFixed(1)+'%',x-.65,y-.38+(i===1?.095:0),1.3,.24,13,c,false,'center')
})
t('H100   •   Indexing excluded   •   Up to 1,024 generated tokens   •   Truncated answers count as incorrect',.68,6.82,12.1,.35,14,mut)
s.addNotes('Relay reached 24.07% at 47 ms, compared with 25.24% at 327 ms for RAG@8. All five paired accuracy difference intervals include zero in a bootstrap over videos. This does not establish equal accuracy. The most useful points are toward the upper left. Latency is measured to the first generated token, including reasoning. The chart uses point estimates. Truncations score zero. Recent 768 is a sliding window of up to 9.6 minutes.')
}
for(const grp of ['unseen']){
const a=rows.filter(v=>v[0]=='all6'&&v[1]===grp)
if(a.length!==6)continue
const s=p.addSlide()
const txt=(v,x,y,w,h,sz=18,c=ink,b=false,align='left')=>s.addText(v,{x,y,w,h,margin:0,fontFace:'Arial',fontSize:sz,color:c,bold:b,align,valign:'middle',paraSpaceAfter:0,paraSpaceBefore:0})
function rect(x,y,w,h,c){s.addShape(p.ShapeType.rect,{x,y,w,h,line:{transparency:100},fill:{color:c}})}
const complete=+a[0][3]===(grp=='all'?50:24)
txt(grp=='all'?'HourVideo accuracy and time to first token':'HourVideo on videos unseen in Relay training',.65,.35,12.15,.6,31)
txt((complete?'':'Interim results   •   ')+a[0][3]+' videos   •   '+Number(a[0][4]).toLocaleString('en-US')+' questions   •   Same questions for every method',.68,1.08,12,.4,17,mut)
txt('Method',.72,1.83,2.1,.34,16,mut,true)
txt('Accuracy',3.02,1.83,1.78,.34,16,mut,true,'right')
txt('Truncated',5.01,1.83,1.62,.34,16,mut,true,'right')
txt('Median time to first token',7.16,1.83,5.31,.34,16,mut,true)
rect(.66,2.29,11.99,.015,gray)
for(const [i,r] of a.entries()){
 const y=2.39+i*.58,c=i===0?g:ink
 if(i===0)rect(.66,y-.035,12,.54,'E8F5EC')
 txt(names[r[2]],.72,y,2.21,.43,18,c,i===0)
 txt((100*r[5]/r[4]).toFixed(1)+'%',2.9,y,1.9,.43,18,c,true,'right')
 txt((100*+r[7]/+r[4]).toFixed(1)+'%',5,y,1.62,.43,17,c,false,'right')
 const t=Number(r[8])
 rect(7.17,y+.192,3.57,.025,gray)
 const x=7.18+Math.log10(t/20)/Math.log10(10000/20)*3.56
 s.addShape(p.ShapeType.ellipse,{x:x-.085,y:y+.125,w:.17,h:.17,fill:{color:i===0?g:blue},line:{transparency:100}})
 txt(t.toLocaleString('en-US',{maximumFractionDigits:0})+' ms',10.77,y,1.63,.43,17,c,i===0,'right')
}
rect(.66,5.89,12,.015,gray)
txt('Recent 768 uses the latest 9.6 minutes of available video. RAG@K retrieves up to K six-second clips.',.68,6.1,12.1,.45,16)
txt('H100 per worker   •   Log time scale   •   Indexing excluded   •   Truncated answers count as incorrect',.68,6.79,12.12,.39,14,mut)
s.addNotes('The evaluation uses five-choice HourVideo dev questions. Chance accuracy is 20%. Each question has a 1,024 token budget and uses sampled decoding. The first token is timed per question before any batch decoding. Latency excludes offline indexing. We used different decoding batches across methods, so compare prefill time only. The screen shows results for questions available for every method. The exposure split is based on the video IDs in the project manifest.')
}
p.writeFile({fileName:'/mnt/data/HourVideo-511.pptx'})
