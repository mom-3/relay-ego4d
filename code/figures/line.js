const pptxgen=require('pptxgenjs'),p=new pptxgen()
p.layout='LAYOUT_WIDE';p.title='Relay | Learning to retrieve from video';p.author='Relay';p.theme={headFontFace:'Arial',bodyFontFace:'Arial',lang:'en-US'}
const ink='15242F',mut='485C69',green='DDF4E2',g='136240',yellow='FFF0BB',y='785500',soft='F1F5F7',gray='C3CDD1',blue='D8EAF8',coral='AA402A',white='FFFFFF'
let s,num=0
function text(a,x,y,w,h,sz=20,o={}){s.addText(a,{x,y,w,h,margin:0,fontFace:'Arial',fontSize:sz,color:ink,align:'left',valign:'middle',paraSpaceAfter:0,paraSpaceBefore:0,breakLine:false,...o})}
function rect(x,y,w,h,c,stroke=c,l=1){s.addShape(p.ShapeType.rect,{x,y,w,h,line:{color:stroke,width:l},fill:{color:c}})}
function line(x,y,X,Y,color=mut,arrow=false,width=1.5){s.addShape(p.ShapeType.line,{x:Math.min(x,X),y:Math.min(y,Y),w:Math.abs(x-X),h:Math.abs(y-Y),flipV:Y<y,flipH:X<x,line:{color,width,...(arrow?{endArrowType:'triangle'}:{})}})}
function arr(...a){line(...a.slice(0,4),a[4]||mut,true,1.8)}
function center(a,x,y,w,h,sz=19,c=ink,b=false){text(a,x,y,w,h,sz,{align:'center',color:c,bold:b})}
function box(a,x,Y,w,h,fill=white,stroke=gray,sz=18,col=ink){rect(x,Y,w,h,fill,stroke);center(a,x+.03,Y,w-.06,h,sz,col)}
function img(i,x,y,w){s.addImage({path:'scene'+i+'.png',x,y,w,h:w*9/16,altText:i==8?'Closed cupboard':i==7?'Red mug on the left shelf':'Robot placing a red mug on a shelf'})}
function page(a){s=p.addSlide();num++;if(a)text(a,.66,.44,12.12,.68,33)}
page('Visual pretraining helps text queries find video clips')
text('How often does the model rank a supporting clip first for a text question?',.68,1.18,12.1,.5,21,{color:mut})
const slate='536F89', Y=v=>5.55-v*.109
for(const v of [0,10,20,30]){
 line(1.64,Y(v),9.32,Y(v),v===0?'8FA1AE':'D6E0E4',false,1)
 text(v+'%',.54,Y(v)-.21,.86,.42,16,{align:'right',color:mut})
}
for(const [a,b,c,lab] of [[12.55,26.86,g,'Pretrained memory'],[3.14,18.43,slate,'Random initialization']]){
 line(2.42,Y(a),8.76,Y(b),c,false,3.6)
 for(const [x,v] of [[2.42,a],[8.76,b]]){
  s.addShape(p.ShapeType.ellipse,{x:x-.1,y:Y(v)-.1,w:.2,h:.2,line:{color:white,width:1},fill:{color:c}})
 }
 center(a.toFixed(2)+'%',1.59,Y(a)-.54,1.52,.38,18,c,true)
 text(b.toFixed(2)+'%',9.55,Y(b)-.44,3.2,.45,24,{color:c,bold:true})
 text(lab,9.55,Y(b)+.03,3.38,.42,17,{color:c})
}
for (const [x,n] of [[2.42,100],[8.76,500]]) center(n+' SFT steps',x-1.2,5.66,2.4,.38,17,mut)
text('At 500 steps, visual pretraining raised retrieval R@1 by 8.43 percentage points.',.68,6.24,12.15,.42,20,{bold:true})
text('Ego4D    •    510 held-out questions across 45 videos    •    Two measured checkpoints per run',.68,6.84,12.14,.32,14,{color:mut})
p.writeFile({fileName:'line-only.pptx'})
