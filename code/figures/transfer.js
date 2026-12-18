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
text('How often does a text question retrieve a supporting clip first?',.68,1.21,12,.46,22,{color:mut})
const slate='94A8B6'
const bar=(y,value,c)=>{rect(2.72,y,7.8*value/30,.49,c);text(value.toFixed(2)+'%',2.92+7.8*value/30,y-.02,1.42,.51,18,{bold:true,color:c===g?g:ink})}
rect(2.72,2.06,.24,.24,g);text('Visually pretrained memory',3.07,1.96,4,.43,17)
rect(7.48,2.06,.24,.24,slate);text('Randomly initialized memory',7.84,1.96,4.6,.43,17)
for(const [y,n,a,b,delta] of [[2.8,100,12.5490196,3.1372549,'+9.41 pp'],[4.47,500,26.8627451,18.4313725,'+8.43 pp']]){
text(n+' SFT steps',.57,y+.26,1.96,.54,18,{align:'right',bold:true})
bar(y,a,g);bar(y+.59,b,slate);center(delta,10.88,y+.23,1.8,.58,23,g,true)
}
line(2.72,2.7,2.72,5.67,mut,false,1)
line(.68,6.02,12.64,6.02,gray,false,1)
text('After 500 steps, pretraining helped the model rank a supporting clip first on 43 more questions.',.68,6.24,12.1,.45,18,{bold:true})
text('Ego4D    •    510 held-out questions across 45 videos    •    Prompt R@1    •    One run per initialization',.68,6.84,12.14,.32,14,{color:mut})
p.writeFile({fileName:'transfer-only.pptx'})
