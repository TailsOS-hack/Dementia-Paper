import {$,address,inside,clamp,ijk,transform,el,heatColors,labelAt,state,move,color,rgb,text,ramp} from './data.js';

const names=['Axial','Coronal','Sagittal','Original'];
const directions=[['L','R','A','P'],['L','R','S','I'],['A','P','S','I']];
const tiles=[];
let onMove,requestDraw,expand;
const facing=(m,k,sign)=>{
 const r=m.slice(0,3).map(v=>v[k]*sign),abs=r.map(Math.abs);
 return r.map((v,i)=>[Math.abs(v),v>0?'SAR'[i]:'IPL'[i]]).sort((a,b)=>b[0]-a[0]).filter(a=>a[0]>.18).map(a=>a[1]).join('');
};
export function plane(index,q=state.point){
 const s=state.scene;
 const [d,h,w]=s.dims;
 if(index===0)return{w,h,n:d,z:Math.round(q[0]),pos:[q[2],h-1-q[1]],xyz:(x,y,z)=>[z,h-1-y,x],dir:directions[index]};
 if(index===1)return{w,h:d,n:h,z:Math.round(q[1]),pos:[q[2],d-1-q[0]],xyz:(x,y,z)=>[d-1-y,z,x],dir:directions[index]};
 if(index===2)return{w:h,h:d,n:w,z:Math.round(q[2]),pos:[h-1-q[1],d-1-q[0]],xyz:(x,y,z)=>[d-1-y,h-1-x,z],dir:directions[index]};
 const [n,b,a]=s.original,r=transform(s.inverse,q),m=s.transform;
 const dir=s.mode==='flat'?['','','','']:[facing(m,2,-1),facing(m,2,1),facing(m,1,-1),facing(m,1,1)];
 return{w:a,h:b,n,z:clamp(Math.round(r[0]),0,n-1),pos:[r[2],r[1]],xyz:(x,y,z)=>transform(m,[z,y,x]),dir,step:s.source.source_spacing_mm||[1,1,1]};
}
function change(t,newZ,pointer){
 if(!state.scene||(state.scene.mode==='flat'&&t.a!==3))return;
 const view=plane(t.a);
 let [x,y]=view.pos;
 if(pointer){
  const b=t.canvas.getBoundingClientRect(),{rx,ry,rw,rh}=t;
  if(!(rw>0&&rh>0))return;
  x=(pointer.clientX-b.left-rx)/rw*view.w-.5;
  y=(pointer.clientY-b.top-ry)/rh*view.h-.5;
  if(x<-.5||x>view.w-.5||y<-.5||y>view.h-.5)return;
  x=Math.round(x);y=Math.round(y);
 }
 move(view.xyz(clamp(x,0,view.w-1),clamp(y,0,view.h-1),clamp(newZ??view.z,0,view.n-1)));
 onMove();
}
export function initSlices(moveCallback,redraw,showBig){
 onMove=moveCallback;requestDraw=redraw;expand=showBig;
 setupPlayback();
 for(let a=0;a<4;a++){
  const tile=el('div','tile');tile.dataset.axis=a;
  tile.innerHTML='<div class="tileTitle"><b></b><span class="grow"></span><small></small><button class="icon" data-icon="expand" title="Expand slice"></button></div><div class="slicePic"><canvas tabindex="0"></canvas></div><div class="tileBase"><button title="Previous slice">‹</button><input type="range" min="1" max="1" value="1"><button title="Next slice">›</button></div>';
  const canvas=tile.querySelector('canvas'),slider=tile.querySelector('input'),title=tile.querySelector('b'),[zoom,prev,next]=tile.querySelectorAll('button');
  title.textContent=names[a];
  const temp=document.createElement('canvas');
  const t={a,tile,canvas,slider,prev,next,c:canvas.getContext('2d'),temp,o:temp.getContext('2d'),caption:tile.querySelector('small')};
  for(const [node,name] of [[zoom,'Expand'],[prev,'Previous'],[next,'Next'],[slider,'Choose'],[canvas,'Navigate']])node.setAttribute('aria-label',name+' '+names[a].toLowerCase()+' slice');
  slider.oninput=()=>change(t,Number(slider.value)-1);
  prev.onclick=()=>change(t,plane(a).z-1);next.onclick=()=>change(t,plane(a).z+1);
  zoom.onclick=()=>expand(a);
  canvas.ondblclick=zoom.onclick;
  canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);change(t,null,e)};
  canvas.onpointermove=e=>{if(canvas.hasPointerCapture(e.pointerId))change(t,null,e)};
  canvas.addEventListener('wheel',e=>{if(!e.deltaY||!state.scene)return;e.preventDefault();change(t,plane(a).z+Math.sign(e.deltaY))},{passive:false});
  canvas.onkeydown=e=>{if(!state.scene)return;const step={ArrowLeft:-1,ArrowDown:-1,ArrowUp:1,ArrowRight:1,Home:-1e4,End:1e4}[e.key];if(step){change(t,plane(a).z+step);e.preventDefault()}};
  $('tiles').append(tile);tiles.push(t);
  new ResizeObserver(redraw).observe(canvas);
 }
}
export function clearSlices(){
 stopPlayback(false);
 $('playStack').disabled=true;
 for(const t of tiles){
  t.canvas.width=t.canvas.height=t.temp.width=t.temp.height=1;
  t.rw=t.rh=0;t.caption.textContent='';t.tile.classList.remove('large');
  t.slider.max='1';t.slider.value='1';ramp(t.slider);
  t.slider.disabled=t.prev.disabled=t.next.disabled=true;
 }
 $('slices').classList.remove('oneTile');
}
function sliceControls(t,{n,z}){
 t.caption.textContent=(z+1)+' / '+n;
 t.slider.max=n;t.slider.value=z+1;t.slider.disabled=n<2;ramp(t.slider);
 t.prev.disabled=z<=0;t.next.disabled=z>=n-1;
}
export function prepareSlices(){
 // A new scene can become interactive before the browser's next paint.
 // Set navigation limits before showing results, including on hidden tabs.
 for(const t of tiles)if(t.a===3||state.scene.mode!=='flat')sliceControls(t,plane(t.a));
}
export function drawSlices(){
 const {scene:s}=state;if(!s)return;
 const selected=state.selected, ink=selected?rgb(color(selected)):null;
 for(const t of tiles){
  const {a,c,canvas,temp,o}=t;
  if(s.mode==='flat'&&a!==3)continue;
  const rw=canvas.clientWidth,rh=canvas.clientHeight;
  if(!rw||!rh)continue;
  const view=plane(a),{w,h,n,z,dir,step=[1,1]}=view;
  if(temp.width!==w||temp.height!==h){temp.width=w;temp.height=h}
  const data=o.createImageData(w,h),out=data.data;
  const a0=a===3,mask=state.heat&&s.heat;
  for(let y=0,j=0;y<h;y++)for(let x=0;x<w;x++,j+=4){
   const p=view.xyz(x,y,z),i=a0?(inside(s.dims,p)?address(s.dims,p):-1):ijk(s.dims,...p);
   const raw=a0?s.frames[ijk(s.original,z,y,x)]:s.display[i];
   const v=clamp((raw-120)*state.contrast+120+state.brightness,0,255);
   let r=v,g=v,b=v;
   if(selected&&i>=0&&labelAt(s,i,state.fine)===selected){
    r=v*.36+ink[0]*.64;g=v*.36+ink[1]*.64;b=v*.36+ink[2]*.64;
   }
   if(mask&&i>=0&&s.map[i]){
    const m=s.map[i],a=state.opacity*Math.min(m/56,1),col=heatColors[m];
    r=r*(1-a)+col[0]*a;g=g*(1-a)+col[1]*a;b=b*(1-a)+col[2]*a;
   }
   out[j]=r;out[j+1]=g;out[j+2]=b;out[j+3]=255;
  }
  o.putImageData(data,0,0);
  const dpr=Math.min(devicePixelRatio||1,2);
  if(canvas.width!==Math.round(rw*dpr)||canvas.height!==Math.round(rh*dpr)){canvas.width=Math.round(rw*dpr);canvas.height=Math.round(rh*dpr)}
  c.setTransform(dpr,0,0,dpr,0,0);
  c.fillStyle='#020407';c.fillRect(0,0,rw,rh);
  const k=Math.min((rw-3)/(w*step[0]),(rh-3)/(h*step[1]));
  const ww=t.rw=w*step[0]*k,hh=t.rh=h*step[1]*k,ox=t.rx=(rw-ww)/2,oy=t.ry=(rh-hh)/2;
  c.imageSmoothingEnabled=true;c.imageSmoothingQuality='high';c.drawImage(temp,ox,oy,ww,hh);
  const px=ox+ww*(view.pos[0]+.5)/w,py=oy+hh*(view.pos[1]+.5)/h;
  if(state.cross&&s.mode!=='flat'&&px>=ox&&py>=oy&&px<=ox+ww&&py<=oy+hh){
   c.beginPath();c.moveTo(ox,py);c.lineTo(px-4,py);c.moveTo(px+4,py);c.lineTo(ox+ww,py);
   c.moveTo(px,oy);c.lineTo(px,py-4);c.moveTo(px,py+4);c.lineTo(px,oy+hh);
   c.lineWidth=.85;c.strokeStyle='#66f2daaf';c.stroke();
  }
  c.fillStyle='#a6c6cf';c.font='500 10px -apple-system,system-ui';c.textAlign='center';c.textBaseline='middle';
  c.shadowColor='#000';c.shadowBlur=2;
  c.fillText(dir[0],10,rh/2);c.fillText(dir[1],rw-10,rh/2);c.fillText(dir[2],rw/2,9);c.fillText(dir[3],rw/2,rh-9);
  c.shadowBlur=0;
 }
 const p=state.point,i=address(s.dims,p),id=labelAt(s,i,state.fine),region=s.lookup.get(id);
 text('where',s.mode==='flat'?(s.original[0]>1?'Original frames':'Single image'):region?.name||(s.anatomy?'Outside labeled structures':'MRI intensity'));
 $('locDot').style.background=color(id);
 text('coords',s.mode==='flat'?'':p.slice().reverse().map(v=>Math.round(v)+1).join(' · '));
}

export function sourceFrame(){return plane(3).z}
export function seekSource(index){
 if(!state.scene||state.scene.original[0]<2)return;
 change(tiles[3],index);
 if(state.cut){
  const axis=Number($('axis').value);
  const depth=$('depth');
  depth.value=Math.round(state.point[axis]*100/(state.scene.dims[axis]-1));
  ramp(depth);
 }
}

// Explicit, one-pass review of the acquired stack. No frame is skipped to
// catch up with a slow renderer. A new scan can never inherit playback.
let playback=null, resumeIndex=null;
function playbackLabel(label){
 const button=$('playStack'), running=label==='Pause';
 button.querySelector('span').textContent=label;
 button.classList.toggle('on',running);
 button.title=running?'Pause original slices':label==='Resume'?'Resume original slices':'Play all original slices from the first frame';
 const icon=button.querySelector('path');
 if(icon)icon.setAttribute('d',running?'M9 5v14M15 5v14':'M6 4v16l14-8z');
}
function stopPlayback(pause){
 const active=playback;
 if(active){clearTimeout(active.wait);cancelAnimationFrame(active.frame)}
 playback=null;
 resumeIndex=pause&&state.scene&&active?active.next:null;
 if(resumeIndex!==null&&resumeIndex>=state.scene.original[0])resumeIndex=null;
 playbackLabel(resumeIndex===null?'Play all':'Resume');
}
function setupPlayback(){
 const button=$('playStack');
 button.onclick=()=>{
  if(playback){stopPlayback(true);return}
  const current=state.scene;
  if(!current||button.disabled)return;
  if($('slices').classList.contains('oneTile')&&!tiles[3].tile.classList.contains('large'))expand(3);
  const action=playback={next:resumeIndex??0,frame:0,wait:0};
  resumeIndex=null;
  playbackLabel('Pause');
  const advance=()=>{
   if(playback!==action)return;
   if(state.scene!==current||document.hidden||!$('overlay').hidden||action.next>=current.original[0]){
    stopPlayback(false);return;
   }
   const index=action.next;
   seekSource(index);
   // The viewer registered refresh() first. Wait until its render callback
   // has run before scheduling the next frame, including on slow GPUs.
   action.frame=requestAnimationFrame(()=>{
    if(playback!==action)return;
    if(sourceFrame()!==index||!tiles[3].canvas.clientWidth){stopPlayback(false);return}
    action.next=index+1;
    action.wait=setTimeout(advance,210);
   });
  };
  advance();
 };
 const interrupt=e=>{
  if((playback||resumeIndex!==null)&&!button.contains(e.target))stopPlayback(false);
 };
 for(const kind of ['pointerdown','keydown','input','click'])document.addEventListener(kind,interrupt,true);
 $('tiles').addEventListener('wheel',interrupt,{capture:true,passive:true});
 document.addEventListener('visibilitychange',()=>{if(document.hidden&&playback)stopPlayback(true)});
}
