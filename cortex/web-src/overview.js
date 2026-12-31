// Local contact sheet. Display intensities only. No eligibility or scoring logic.
import {$,state,el,text,ijk,clamp,ramp} from './data.js';
import {plane} from './slices.js';

const names=['Axial','Coronal','Sagittal','Original'];
const pageSize=12;
let page=0,axis=3,selectPlane,draw=0,opener=null;

function releaseTiles(){
 for(const canvas of $('sheetGrid').querySelectorAll('canvas'))canvas.width=canvas.height=1;
 $('sheetGrid').replaceChildren();
}
function thumbnail(view,z){
 const {scene:s}=state;
 const {w,h,step=[1,1]}=view;
 const scale=304/Math.max(w*step[0],h*step[1]);
 const canvas=el('canvas');
 canvas.width=Math.max(1,Math.round(scale*w*step[0]));
 canvas.height=Math.max(1,Math.round(scale*h*step[1]));
 canvas.setAttribute('aria-hidden','true');
 const ctx=canvas.getContext('2d'),data=ctx.createImageData(canvas.width,canvas.height);
 for(let y=0,k=0;y<canvas.height;y++){
  const by=Math.floor((y+.5)*h/canvas.height);
  for(let x=0;x<canvas.width;x++,k+=4){
   const bx=Math.floor((x+.5)*w/canvas.width);
   const v=axis===3?s.frames[ijk(s.original,z,by,bx)]:s.display[ijk(s.dims,...view.xyz(bx,by,z))];
   data.data[k]=data.data[k+1]=data.data[k+2]=v;data.data[k+3]=255;
  }
 }
 ctx.putImageData(data,0,0);
 return canvas;
}

function turn(next,focus=false){
 if(!$('sheet').open||!state.scene)return;
 cancelAnimationFrame(draw);
 const view=plane(axis),n=view.n,last=Math.ceil(n/pageSize)-1;
 page=clamp(next,0,last);
 const start=page*pageSize,end=Math.min(n,start+pageSize);
 releaseTiles();
 const part=axis===3?'Frames':'Slices';
 text('sheetCount',part+' '+(start+1)+'–'+end+' of '+n);
 text('sheetPosition','Page '+(page+1)+' of '+(last+1));
 text('sheetKey',axis===3?'Original frame order':'Reformatted view');
 text('sheetSides',view.dir[0]?'Image edges · '+view.dir[0]+' to '+view.dir[1]+' across, '+view.dir[2]+' to '+view.dir[3]+' down':'No anatomical orientation for this preview');
 const range=$('sheetPage');
 range.max=last+1;range.value=page+1;range.disabled=!last;ramp(range);
 range.setAttribute('aria-valuetext',$('sheetPosition').textContent);
 for(const k of ['sheetFirst','sheetPrev'])$(k).disabled=page===0;
 for(const k of ['sheetLast','sheetNext'])$(k).disabled=page===last;
 const section=$('sheetGrid');
 section.scrollTop=0;
 for(let z=start;z<end;z++){
  const button=el('button','sheetTile');
  button.type='button';button.dataset.frame=String(z+1);
  const caption=names[axis]+(axis===3?' frame ':' slice ')+(z+1);
  button.setAttribute('aria-label','Open '+caption);
  const label=el('span','sheetNumber',String(z+1));
  if(z===view.z){
   button.setAttribute('aria-current','true');
   label.append(el('span','','Current'));
  }
  button.append(thumbnail(view,z),label);
  button.onclick=()=>{
   const point=view.xyz((view.w-1)/2,(view.h-1)/2,z);
   $('sheet').close();selectPlane(axis,point);
  };
  section.append(button);
 }
 if(focus)draw=requestAnimationFrame(()=>{
  if($('sheet').open)($('sheetGrid').querySelector('[aria-current]')||section.firstElementChild)?.focus();
 });
}

export function clearOverview(){
 cancelAnimationFrame(draw);
 if($('sheet').open)$('sheet').close();
 releaseTiles();
 opener=null;
 page=0;axis=3;
 $('overview').hidden=true;
 for(const id of ['sheetCount','sheetPosition','sheetSides'])text(id,'');
 $('sheetPage').value=1;$('sheetPage').max=1;
 $('sheetPage').removeAttribute('aria-valuetext');
}
export function openOverview(button){
 if($('overview').hidden||!state.scene||$('sheet').open)return;
 opener=button;
 axis=3;
 $('sheetAxis').value=String(axis);
 $('sheetAxis').disabled=state.scene.mode==='flat';
 $('sheet').showModal();
 turn(Math.floor(plane(axis).z/pageSize),true);
}
export function bindOverview(jump){
 selectPlane=jump;
 $('overview').onclick=()=>openOverview($('overview'));
 $('sheetClose').onclick=()=>$('sheet').close();
 $('sheet').addEventListener('close',()=>{
  if($('sheet').open)return;
  cancelAnimationFrame(draw);releaseTiles();
  if(opener?.isConnected&&!opener.hidden&&$('overlay').hidden&&document.activeElement===document.body)opener.focus();
  opener=null;
 });
 $('sheetAxis').onchange=()=>{
  axis=state.scene.mode==='flat'?3:Number($('sheetAxis').value);
  turn(Math.floor(plane(axis).z/pageSize));
 };
 $('sheetPage').oninput=()=>turn(Number($('sheetPage').value)-1);
 $('sheetPrev').onclick=()=>turn(page-1);
 $('sheetNext').onclick=()=>turn(page+1);
 $('sheetFirst').onclick=()=>turn(0);
 $('sheetLast').onclick=()=>turn(Infinity);
 $('sheet').addEventListener('keydown',e=>{
  if(e.ctrlKey||e.altKey||e.metaKey||e.target.matches('input,select'))return;
  const step={PageDown:page+1,PageUp:page-1,Home:0,End:Infinity}[e.key];
  if(step!==undefined){e.preventDefault();turn(step,true)}
 });
}
