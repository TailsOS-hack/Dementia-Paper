// WHV-E3 is a read-only experiment on copies. This view never invokes a model.
import {$,state,percent,el,text,ramp,address,labelAt,clamp} from './data.js';
import {plane} from './slices.js';

const codes=['original','foreground','tissue'];
const edits=['signal','anatomy','joint'];
const editLabels=['MRI signal','Anatomy','Both'];
const frac=x=>Number.isFinite(x)&&x>=0&&x<=1;
const vec=(v,n,test)=>Array.isArray(v)&&v.length===n&&v.every(test);
const equal=(x,y)=>Math.abs(x-y)<1e-10;
const average=v=>v.reduce((a,b)=>a+b,0)/v.length;
const validBlock=id=>Number.isInteger(id)&&id>=0&&id<4096;
const validDrop=v=>Number.isFinite(v)&&Math.abs(v)<=1;
const axisNames=['Axial','Coronal','Sagittal'];
let experiment=null;
function number(x){
 const v=Math.abs(100*x);
 if(!v)return '0';
 if(v<.00001)return v.toExponential(1).replace('e-','e−');
 return v.toFixed(v<.001?5:v<.01?4:v<.1?3:2);
}
const signed=x=>(x>0?'+':x<0?'−':'')+number(x);
const diffLabel=x=>x>0?'Larger drop in highlights':x<0?'Smaller drop in highlights':'Same change in both';
const measure=x=>x>0?'a drop of '+number(x)+' points':x<0?'a rise of '+number(x)+' points':'no change';
const beyond=(q,d)=>q.map((v,i)=>clamp(Math.round(v),0,d[i]-1));

export function validExperiment(s){
 const config=s?.experiment;
 if(!s?.heat||!['template','scan'].includes(s.mode)||!(s.analysis||s.illustration)||
    config?.version!=='WHV-E3'||!config.views||!vec(config.frame,4,r=>vec(r,4,Number.isFinite)))return false;
 const matrix=config.frame;
 for(let i=0;i<3;i++){
  if(matrix[i][i]<=0||matrix[i][i]>2||matrix[i].slice(0,3).some((v,j)=>i!==j&&Math.abs(v)>1e-9))return false;
 }
 if(!matrix[3].every((v,i)=>equal(v,i===3?1:0)))return false;
 const refs=s.mapViews?.map(t=>t.key)||['original'];
 if(!refs.includes('original')||!refs.includes(s.mapKey)||Object.keys(config.views).length!==refs.length)return false;
 for(const key of refs){
  const v=config.views[key];if(!codes.includes(key)||!v)return false;
  if(['support','amount','map'].includes(v.unavailable))continue;
  const n=v.sets?.[0]?.length;
  if(!Number.isInteger(n)||n<1||n>2048||!vec(v.sets,6,a=>vec(a,n,validBlock)&&new Set(a).size===n))return false;
  const included=new Set(v.sets[0]);
  if(v.sets.slice(1).some(a=>a.some(i=>included.has(i))))return false;
  if(!vec(v.fractions,6,frac)||!vec(v.tissue,5,frac)||!vec(v.occupancy,5,n=>Number.isFinite(n)&&n>=0&&n<=1.001)||
     !vec(v.error,2,(n,i)=>Number.isFinite(n)&&n>=0&&n<=v.amounts?.[i]*.0001+.000001)||
     !vec(v.amounts,2,n=>Number.isFinite(n)&&n>0)||!vec(v.factors,6,t=>vec(t,2,n=>frac(n)&&n>0)))return false;
  for(const kind of edits){
   const r=v.effects?.[kind];
   if(!vec(r?.drops,6,validDrop))return false;
   const random=r.drops.slice(2);
   if(!equal(r.mean,average(random))||!equal(r.extra,r.drops[0]-r.mean)||
      !equal(r.absolute,Math.abs(r.drops[0])-average(random.map(Math.abs))))return false;
  }
  const info=v.effects;
  if(!vec(v.residual,6,(r,i)=>equal(r,info.joint.drops[i]-info.signal.drops[i]-info.anatomy.drops[i])))return false;
 }
 return true;
}

// Volume and slice indices increase toward superior, anterior and right.
export function blockAt(m,p){
 let id=0;
 for(let i=0;i<3;i++){
  const a=Math.floor(m[i][i]*p[i]+m[i][3]);
  if(a<0||a>=16)return -1;
  id=id*16+a;
 }
 return id;
}

function topPoint(test){
 const {s,r,matrix:m}=test;
 for(const id of r.sets[0]){
  const step=[id>>8,(id>>4)&15,id&15];
  const edge=side=>step.map((v,i)=>clamp(Math.ceil((v+side-m[i][3])/m[i][i]),0,s.dims[i]));
  const a=edge(0),b=edge(1);
  let best=null, mark=-1;
  for(let z=a[0];z<b[0];z++)for(let y=a[1];y<b[1];y++)for(let x=a[2];x<b[2];x++){
   const p=[z,y,x],k=address(s.dims,p);
   if(s.labels[k]&&s.map[k]>mark&&blockAt(m,p)===id){best=p;mark=s.map[k]}
  }
  if(best)return best;
 }
 return null;
}

function colorBlocks(){
 const t=experiment;
 t.flags=new Uint8Array(4096);
 for(const id of t.r.sets[0])t.flags[id]=1;
 for(const id of t.r.sets[t.other])t.flags[id]=2;
}
function slider(q){
 const v=$('expRange');
 v.max=q.n;v.value=q.z+1;ramp(v);
 text('expIndex',q.z+1+' / '+q.n);
 $('expPrev').disabled=q.z===0;$('expNext').disabled=q.z===q.n-1;
 for(const [i,button] of [...$('expPlanes').children].entries()){
  button.classList.toggle('on',i===experiment.axis);
  button.setAttribute('aria-pressed',String(i===experiment.axis));
 }
}
function image(){
 const t=experiment;if(!t?.flags||t.s!==state.scene)return;
 const {s,matrix,flags,point,axis}=t;
 const v=t.slice=plane(axis,point),{w,h}=v;
 slider(v);
 const c=$('expScan'),ctx=c.getContext('2d'),pad=$('expImage');
 const zoom=Math.min((pad.clientWidth-36)/w,(pad.clientHeight-34)/h);
 c.style.width=Math.max(1,w*zoom)+'px';c.style.height=Math.max(1,h*zoom)+'px';
 c.width=w*2;c.height=h*2;
 const bytes=ctx.createImageData(w,h);
 for(let y=0;y<h;y++)for(let x=0;x<w;x++){
  const p=v.xyz(x,y,v.z), k=(p[0]*s.dims[1]+p[1])*s.dims[2]+p[2];
  const gray=s.display[k], side=flags[blockAt(matrix,p)],i=4*(y*w+x);
  // Tint whole blocks, including their edge cells outside segmented tissue.
  const alpha=side===2?((x+y)%5<2 ? .74 : .43) : side===1 ? .63 : 0;
  const ink=side===1?[255,161,55]:[43,222,219];
  for(let j=0;j<3;j++)bytes.data[i+j]=gray*(1-alpha)+ink[j]*alpha;
  bytes.data[i+3]=255;
 }
 const temp=t.buffer;
 temp.width=w;temp.height=h;temp.getContext('2d').putImageData(bytes,0,0);
 ctx.imageSmoothingEnabled=false;ctx.drawImage(temp,0,0,2*w,2*h);
 ctx.translate(v.pos[0]*2+1,v.pos[1]*2+1);
 for(const [width,color] of [[4,'#04080e'],[1.8,'white']]){
  ctx.strokeStyle=color;ctx.lineWidth=width;ctx.beginPath();ctx.arc(0,0,6,0,2*Math.PI);
  for(const [a,b] of [[0,-1],[0,1],[1,0],[-1,0]]){ctx.moveTo(a*8,b*8);ctx.lineTo(a*14,b*14)}
  ctx.stroke();
 }
 ['West','East','North','South'].forEach((k,i)=>pad.querySelector('.exp'+k).textContent=v.dir[i]);
 const k=address(s.dims,point),id=labelAt(s,k,state.fine);
 const name=s.lookup.get(id)?.name||'Outside estimated tissue';
 const zone=['Outside selected blocks','Highlight','Comparison'][flags[blockAt(matrix,point)]||0];
 text('expPosition',name+' · '+zone);
 c.setAttribute('aria-label',axisNames[axis]+' slice '+(v.z+1)+' of '+v.n+'. '+name+'. '+zone);
}

function summary(){
 const {s,r,other}=experiment;
 const {signal,anatomy,joint}=r.effects;
 const match=$('expCompare').selectedOptions[0].textContent;
 const names=s.illustration?'On this public template':'On this scan';
 const random=joint.drops.slice(2);
 text('expDelta',signed(joint.extra));
 text('expDirection',diffLabel(joint.extra)+' compared with the average of four matches');
 text('expTarget',names+', the combined edit caused '+measure(joint.drops[0])+' in highlights and '+measure(joint.mean)+' on average in the matches.');
 const table=$('expTable').tBodies[0];table.replaceChildren();
 for(const [i,kind] of edits.entries()){
  const v=r.effects[kind],tr=el('tr'),th=el('th','',editLabels[i]);th.scope='row';
  tr.append(th);
  for(const x of [v.drops[0],v.mean,v.extra]){
   const cell=el('td','',signed(x));cell.title=String(100*x)+' points';tr.append(cell);
  }
  table.append(tr);
 }
 text('expMeaning','Points on a 0–100 scale for the '+(s.analysis||s.illustration).target+' class. A positive number means a drop. A negative number means the score rose. The last column subtracts the mean of the four matches.');
 text('expMatch',match+' · '+r.sets[0].length+' blocks per set');
 text('expSingle','Changing both inputs gave '+measure(joint.drops[other])+' in this set. The drop in highlights minus the drop here was '+signed(joint.drops[0]-joint.drops[other])+' points.');
 text('expMatchInfo','Dominant tissue differed in '+percent(r.tissue[other-1])+' of pairs. Highlights covered '+percent(r.fractions[0])+' of estimated tissue. This set covered '+percent(r.fractions[other])+'.');
 const content=$('expMethod');
 const lines=[
  'Blocks with the strongest support cover about a tenth of the estimated brain. Each block spans 4 × 4 × 4 cells on the 64³ model grid. The colors mark full blocks projected onto the scan, including boundary cells.',
  'Each of four random sets and one low-support set was matched for tissue type and occupancy where possible. They exclude the highlighted blocks. The other sets may overlap one another.',
  'Each edit blurred a fresh copy. The sum of absolute changes was '+r.amounts[0].toFixed(2)+' for the normalized MRI and '+r.amounts[1].toFixed(2)+' across nine anatomy inputs. These totals are equal across sets within each input group. The units differ between groups.',
  'For '+match.toLowerCase()+', mean absolute occupancy mismatch was '+percent(r.occupancy[other-1])+'. Drops for signal alone and anatomy alone were '+signed(signal.drops[other])+' and '+signed(anatomy.drops[other])+' points. The joint effect can differ from their sum.',
  'Across the four matches, the combined drop ranged from '+signed(Math.min(...random))+' to '+signed(Math.max(...random))+' points. This range describes these four choices only. It is not a confidence interval.',
  'The target stays fixed. Tissue estimates were held still during signal edits. Results concern this particular blur and the complete set of blocks across the volume. No changes were made to the original scan or score.'
 ];
 content.replaceChildren(...lines.map(line=>el('p','',line)));
}
function erase(){
 if(experiment?.buffer)experiment.buffer.width=experiment.buffer.height=1;
 experiment=null;
 const c=$('expScan');c.width=c.height=1;c.setAttribute('aria-label','Marked comparison slice');
 for(const id of ['expIntro','expMissing','expRef','expMethod','expPosition','expDelta','expDirection','expTarget','expMatch','expSingle','expMatchInfo','expIndex','expMeaning'])$(id).replaceChildren();
 $('expReference').replaceChildren();
 $('expRange').max=1;$('expRange').value=1;ramp($('expRange'));
 $('expTable').tBodies[0].replaceChildren();$('expDetail').open=false;
 $('expCompare').value='2';$('expWorkspace').hidden=$('expMissing').hidden=true;
}
export function clearExperiment(){
 const d=$('mapExperiment');
 if(d.open)d.close();
 erase();$('testMap').hidden=true;
}
export function showExperiment(s){
 $('testMap').hidden=!(s.heat&&['template','scan'].includes(s.mode)&&(s.analysis||s.illustration)&&s.experiment);
}

function begin(names,preserve=false){
 const s=state.scene;
 if(!s||$('testMap').hidden)return;
 const previous=preserve?experiment:null;
 const d=$('mapExperiment');
 erase();
 const template=!!s.illustration;
 text('expRef',template?'Demo · no diagnosis':'Research · '+s.analysis.target+' support');
 const refs=s.mapViews?.map(v=>v.key)||['original'];
 $('expReferenceBox').hidden=refs.length===1;
 for(const key of refs){
  const op=el('option','',names[key]);op.value=key;$('expReference').append(op);
 }
 $('expReference').value=s.mapKey;
 if(!d.open)d.showModal();
 $('expContentTop').scrollTop=0;
 text('expIntro','Cortex blurred highlighted blocks and similar blocks elsewhere on separate copies of the whole scan. The original is unchanged.');
 const r=validExperiment(s)?s.experiment.views[s.mapKey]:null;
 if(!r||r.unavailable){
  text('expIntro','This check could not be completed. The current map and original score are unchanged.');
  $('expMissing').hidden=false;
  text('expMissing',r?.unavailable==='support'?'There were too few positive blocks for a matched comparison.':
    r?.unavailable==='amount'?'The amount of change could not be matched across the six sets.':
    'The paired comparison is unavailable for this map. No effect estimate is shown.');
  return;
 }
 const t=experiment={s,r,matrix:s.experiment.frame,axis:previous?.axis??0,other:previous?.other??2,buffer:document.createElement('canvas')};
 $('expCompare').value=String(t.other);
 $('expWorkspace').hidden=false;
 t.top=topPoint(t);$('expFind').disabled=!t.top;
 t.point=beyond(previous?.point||t.top||state.point,s.dims);
 colorBlocks();summary();image();
}

export function attachExperiment(names,locate){
 const c=$('expScan'), d=$('mapExperiment');
 function current(){return d.open&&experiment&&experiment.s===state.scene}
 function step(n){
  if(!current())return;
  const t=experiment;
  t.point[t.axis]=clamp(Math.round(n),0,t.s.dims[t.axis]-1);image();
 }
 $('testMap').onclick=()=>begin(names);
 $('expClose').onclick=()=>d.close();
 d.addEventListener('close',()=>{if(!d.open)erase()});
 d.addEventListener('click',evt=>{
  if(evt.target!==d)return;
  const box=d.getBoundingClientRect();
  if(evt.clientX<box.left||evt.clientX>box.right||evt.clientY<box.top||evt.clientY>box.bottom)d.close();
 });
 $('expReference').onchange=()=>{
  if(!d.open||!state.scene)return;
  const b=[...$('mapTabs').children].find(b=>b.dataset.key===$('expReference').value);
  if(b){b.click();begin(names,true)}
 };
 for(const [axis,button] of [...$('expPlanes').children].entries()){
  button.onclick=()=>{if(current()){experiment.axis=axis;image()}};
 }
 $('expRange').oninput=e=>step(Number(e.target.value)-1);
 $('expPrev').onclick=()=>{if(current())step(experiment.slice.z-1)};
 $('expNext').onclick=()=>{if(current())step(experiment.slice.z+1)};
 $('expCompare').onchange=()=>{
  if(!current())return;
  experiment.other=Number($('expCompare').value);colorBlocks();summary();image();
 };
 $('expFind').onclick=()=>{if(current()&&experiment.top){experiment.point=experiment.top.slice();image()}};
 $('expCursor').onclick=()=>{if(current()){experiment.point=beyond(state.point,experiment.s.dims);image()}};
 $('expLocate').onclick=()=>{
  if(!current())return;
  const {point,axis}=experiment;d.close();locate(point.slice(),axis);
 };
 c.onpointerdown=evt=>{
  if(!current())return;
  const p=experiment.slice,b=c.getBoundingClientRect();
  const x=clamp(Math.floor((evt.clientX-b.left)/b.width*p.w),0,p.w-1);
  const y=clamp(Math.floor((evt.clientY-b.top)/b.height*p.h),0,p.h-1);
  experiment.point=p.xyz(x,y,p.z);image();
 };
 c.onkeydown=evt=>{
  const offset={ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowUp:[0,-1],ArrowDown:[0,1]}[evt.key];
  if(!offset||!current())return;evt.preventDefault();
  const p=experiment.slice;
  experiment.point=p.xyz(clamp(p.pos[0]+offset[0],0,p.w-1),clamp(p.pos[1]+offset[1],0,p.h-1),p.z);
  image();
 };
 c.addEventListener('wheel',evt=>{
  if(!current()||!evt.deltaY)return;
  evt.preventDefault();step(experiment.slice.z+Math.sign(evt.deltaY));
 },{passive:false});
 new ResizeObserver(()=>{if(current())image()}).observe($('expImage'));
}
