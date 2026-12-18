const P=require('pptxgenjs'),p=new P();p.layout='LAYOUT_WIDE';const s=p.addSlide()
const ink='15242F',mut='435B6C',g='136240'
function t(text,x,y,w,h,sz,c=ink,bold=false){s.addText(text,{x,y,w,h,margin:0,fontFace:'Arial',fontSize:sz,color:c,bold,valign:'middle',paraSpaceAfter:0,paraSpaceBefore:0})}
function line(y){s.addShape(p.ShapeType.rect,{x:.68,y,w:11.98,h:.015,line:{transparency:100},fill:{color:'D9E4EB'}})}
t('Relay is fast, but trails RAG@16 by 3.9 points on HourVideo.',.68,1.24,12,.53,24,g,true)
t('What limits the result',.69,2.14,5.45,.38,18,mut,true)
t('Next experiment',6.92,2.14,5.5,.38,18,mut,true)
const pairs=[
['Relay scored 24.1% on 511 questions. RAG@16 scored 28.0%.','Scale up QA training with questions that require evidence from distant events.'],
['Visual pretraining uses a frame as the query. At test time, the query is text.','Pretrain with paired text and video queries that point to the same event.'],
['The RAG comparison leaves out models that compress the KV cache.','Compare against KV cache compression at the same GPU memory budget.']]
pairs.forEach(([a,b],i)=>{let y=2.67+i*1.3;line(y);t(a,.69,y+.11,5.48,1.03,18);t('→',6.25,y+.11,.49,1.03,23,g,true);t(b,6.92,y+.11,5.65,1.03,18)})
line(6.57);t('HourVideo   •   24 videos unseen in Relay training   •   Five answer choices per question',.69,6.82,12,.31,14,mut)
p.writeFile({fileName:'crit.pptx'})
