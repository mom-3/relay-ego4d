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
page('Visual pretraining speeds up early retrieval learning')
text('How often does a text question rank a supporting clip first?',.68,1.17,12,.48,21,{color:mut})
const rows=require('fs').readFileSync('/mnt/data/ego-transfer-8.csv','utf8').trim().split('\n').slice(1).map(r=>r.split(','))
const X=n=>1.45+n*8.25/3000,Y=v=>5.55-v*8.15
for (let i=0;i<=40;i+=10){
 line(1.45,Y(i/100),9.7,Y(i/100),i?'D6E0E4':'8FA1AE',false,1)
 text(i+'%',.44,Y(i/100)-.2,.83,.4,15,{align:'right',color:mut})
}
for (let n=0;n<=3000;n+=500)center(n.toLocaleString('en-US'),X(n)-.52,5.64,1.04,.33,14,mut)
center('SFT steps',10.08,5.64,1.4,.33,14,mut)
for(const [arm,c,lab,pos] of [['Scratch','536F89','Random initialization',3.28],['Pretrained',g,'Pretrained memory',2.15]]){
 let pts=rows.filter(r=>r[1]===arm).map(r=>[X(+r[0]),Y(+r[3]),+r[3]])
 pts.slice(1).forEach(([x,y],i)=>line(pts[i][0],pts[i][1],x,y,c,false,2.65))
 for(const [x,y] of pts)s.addShape(p.ShapeType.ellipse,{x:x-.062,y:y-.062,w:.124,h:.124,line:{color:c,width:.3},fill:{color:c}})
 const [x,y,v]=pts.at(-1)
 line(x+.05,y,10.01,pos+.2,c,false,1)
 text((v*100).toFixed(2)+'%',10.14,pos,2.5,.41,21,{color:c,bold:true})
 text(lab,10.14,pos+.43,3.1,.36,15,{color:c})
}
text('The R@1 lead shrank from 8.43 percentage points at step 500 to 1.18 at step 2,906.',.68,6.23,12.2,.46,19,{bold:true})
text('Ego4D    •    510 held-out questions across 45 videos    •    Eight measured checkpoints per run',.68,6.84,12.14,.32,14,{color:mut})
p.writeFile({fileName:'eight-only.pptx'})
