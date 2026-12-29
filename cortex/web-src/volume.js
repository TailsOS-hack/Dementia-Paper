import * as T from "three";
import {OrbitControls} from "three/examples/jsm/controls/OrbitControls.js";
import {MeshBVH,acceleratedRaycast} from "three-mesh-bvh";
import {$,state,move,labelAt,address,inside,cutInfo,color,heatColors,clamp} from "./data.js";
T.Mesh.prototype.raycast=acceleratedRaycast;
const V=(...x)=>new T.Vector3(...x);
const group=new T.Group(),scene=new T.Scene(),camera=new T.PerspectiveCamera(34,1,.1,2400);
let renderer,orbit,box,tex,labelsTex,stage,canvas,moved,interact,dirty=false,built=false,req=null,tip=null;
let renderedSettings=null;
let scanSize=200,home=400,needsColor=true,lastColors='',clipPlane=null,volumeMesh,uniforms;
const meshes=new Map(),raycaster=new T.Raycaster();raycaster.firstHitOnly=true;
const pos=([z,y,x])=>{const [d,h,w]=state.scene.dims;return V(x-(w-1)/2,z-(d-1)/2,(h-1)/2-y)};
const voxel=p=>{const [d,h,w]=state.scene.dims;return [p.y+(d-1)/2,(h-1)/2-p.z,p.x+(w-1)/2]};
const vertex=`
out vec3 surface;
void main(){surface=position;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.);}
`;
const fragment=`
precision highp float;
precision highp sampler3D;
uniform sampler3D image;
uniform sampler3D labels;
uniform vec3 size;
uniform float strength;
uniform float bright;
uniform float contrast;
uniform float density;
uniform bool full;
uniform bool hasMask;
uniform int selected;
uniform bool isolate;
uniform bool fine;
uniform bool slice;
uniform vec4 clip;
uniform float stride;
in vec3 surface;
out vec4 pixel;
vec3 rgbHeat(float x){
 vec3 c0=vec3(.235,.173,.475), c1=vec3(.718,.212,.455), c2=vec3(1.,.427,.227), c3=vec3(1.,.859,.36), c4=vec3(1.,.984,.82);
 if(x<.25)return mix(c0,c1,x*4.);
 if(x<.5)return mix(c1,c2,x*4.-1.);
 if(x<.75)return mix(c2,c3,x*4.-2.);
 return mix(c3,c4,x*4.-3.);
}
void main(){
 vec3 ray=normalize(surface-cameraPosition);
 vec3 halfSide=size*.5;
 vec3 t1=(-halfSide-cameraPosition)/ray;
 vec3 t2=( halfSide-cameraPosition)/ray;
 vec3 tmin=min(t1,t2),tmax=max(t1,t2);
 float first=max(0.,max(tmin.x,max(tmin.y,tmin.z)));
 float last=min(tmax.x,min(tmax.y,tmax.z));
 if(last<=first)discard;
 if(slice){
  float dotV=dot(clip.xyz,ray);
  float startDist=dot(clip.xyz,cameraPosition)+clip.w;
  if(dotV>0.)first=max(first,-startDist/dotV);
  else if(dotV<0.)last=min(last,-startDist/dotV);
  else if(startDist<0.)discard;
 }
 vec4 accum=vec4(0.);
 float start=first+stride*.15;
 for(int i=0;i<768;i++){
  float t=start+float(i)*stride;
  if(t>last||accum.a>.986)break;
  vec3 p=(cameraPosition+ray*t)/size;
  vec3 uv=vec3(p.x,-p.z,p.y)+.5;
  vec2 rg=texture(image,uv).rg;
  vec2 lab=texture(labels,uv).rg;
  int base=int(lab.r*255.+.5);
  int label=(fine&&lab.g>.394)?int(lab.g*255.+.5):base;
  if((hasMask&&!full&&base==0)||(isolate&&label!=selected))continue;
  float s=clamp((rg.r-.47)*contrast+.47+bright,0.,1.);
  if(rg.r<.009&&rg.g<.03)continue;
  float a=smoothstep(.07,.75,s)*(.008+.24*density*density)*stride;
  if(slice&&t-first<1.5)a=max(a,smoothstep(.02,.24,s)*.86);
  vec3 c=mix(vec3(.64,.75,.86),vec3(1.,.99,.96),s)*min(s*1.28,1.);
  if(selected>0&&label==selected){c=mix(c,vec3(.32,.96,.8),.72);a=max(a,.24);}
  else if(selected>0&&!isolate)a*=.26;
  if(strength>0.&&rg.g>.002){
   float f=strength*min(rg.g*4.55,1.);
   c=mix(c,rgbHeat(rg.g),f);
   a=max(a,.14*rg.g*strength*stride);
  }
  a=clamp(a,0.,1.);
  accum.rgb+=(1.-accum.a)*c*a;
  accum.a+=(1.-accum.a)*a;
 }
 if(accum.a<.008)discard;
 pixel=vec4(accum.rgb/accum.a,accum.a);
}
`;
function createTexture(a,b,filter){
 const s=state.scene,[d,h,w]=s.dims,field=new Uint8Array(a.length*2);
 for(let i=0;i<a.length;i++){field[2*i]=a[i];field[2*i+1]=b[i]}
 const tex=new T.Data3DTexture(field,w,h,d);
 tex.format=T.RGFormat;tex.type=T.UnsignedByteType;tex.minFilter=tex.magFilter=filter;
 tex.unpackAlignment=1;tex.needsUpdate=true;return tex;
}
function loadVolume(){
 const s=state.scene,[d,h,w]=s.dims;
 tex=createTexture(s.display,s.map,T.LinearFilter);tex.userData.reference=s.mapKey;labelsTex=createTexture(s.labels,s.fine,T.NearestFilter);
 const params={image:tex,labels:labelsTex,size:V(w,d,h),strength:0,bright:0,contrast:1,density:.52,full:false,hasMask:s.anatomy,selected:0,isolate:false,fine:false,slice:false,clip:new T.Vector4(),stride:1};
 uniforms=Object.fromEntries(Object.entries(params).map(([k,value])=>[k,{value}]));
 const mat=new T.ShaderMaterial({glslVersion:T.GLSL3,vertexShader:vertex,fragmentShader:fragment,uniforms,side:T.BackSide,transparent:true,depthWrite:false,depthTest:false});
 volumeMesh=new T.Mesh(new T.BoxGeometry(w,d,h),mat);
 scene.add(volumeMesh);
}
function addMesh(r){
 if(!r.n||meshes.has(r.id))return;
 const geo=new T.BufferGeometry();
 geo.setAttribute('position',new T.BufferAttribute(r.verts,3));geo.setIndex(new T.BufferAttribute(r.faces,1));geo.computeVertexNormals();geo.computeBoundingSphere();
 geo.setAttribute('color',new T.BufferAttribute(new Float32Array(r.n*3),3));
 const mat=new T.MeshStandardMaterial({vertexColors:true,roughness:.77,metalness:.01,side:T.DoubleSide});
 const obj=new T.Mesh(geo,mat);obj.userData.id=r.id;
 meshes.set(r.id,obj);group.add(obj);
}
function paint(){
 const s=state.scene,heat=state.heat&&s.heat;
 const id=[state.fine,heat,state.opacity,state.selected,s.mapKey].join('/');
 if(!needsColor&&id===lastColors)return;
 needsColor=false;lastColors=id;
 for(const [k,obj] of meshes){
  const r=s.lookup.get(k),v=r.verts,c=new T.Color(color(k)),m=new T.Color();
  if(k===state.selected)c.set('#71f4d3');
  const a=obj.geometry.attributes.color;
  for(let i=0;i<r.n;i++){
   let u=r.shade[i]/255;
   m.copy(c);
   if(heat){
    const j=3*i;
    const q=voxel(V(v[j],v[j+1],v[j+2]));
    const value=s.map[address(s.dims,q)];
    if(value){const [x,y,z]=heatColors[value];m.lerp(new T.Color().setRGB(x/255,y/255,z/255,T.SRGBColorSpace),state.opacity*Math.min(value/56,1))}
   }
   a.setXYZ(i,m.r*u,m.g*u,m.b*u);
  }
  a.needsUpdate=true;
 }
}
function setCut(){
 const [a,q,rev]=cutInfo(),p=[0,0,0];p[a]=q;
 const normal=[V(0,-1,0),V(0,0,1),V(-1,0,0)][a].multiplyScalar(rev?-1:1);
 clipPlane=state.cut?new T.Plane().setFromNormalAndCoplanarPoint(normal,pos(p)):null;
}
export function syncVolume(){
 if(!renderer||!built||!state.scene)return;
 const s=state.scene,volume=state.mode==='mri';
 // A cursor move without a cut cannot change any voxel, mesh or light.
 // Update its HTML projection without rerendering the full GPU scene.
 const key=[volume,state.fine,state.selected,state.solo,state.heat,state.opacity,s.mapKey,
  state.brightness,state.contrast,$('density').value,$('head').checked,
  stage.clientWidth,stage.clientHeight,devicePixelRatio].join('|');
 if(!state.cut&&key===renderedSettings&&!orbit.autoRotate&&!interact){
  projectCursor();return;
 }
 renderedSettings=state.cut?null:key;
 const relevant=state.fine?[...s.regions.filter(r=>r.id!==3&&r.id!==42),...s.parcels]:s.regions;
 if(!volume)for(const r of relevant)if(!meshes.has(r.id)){addMesh(r);needsColor=true}
 if(volume&&!volumeMesh)loadVolume();
 setCut();
 group.visible=!volume;
 if(volumeMesh)volumeMesh.visible=volume;
 if(volume){
  if(tex.userData.reference!==s.mapKey){
   // Only the overlay channel changes. Preserve anatomy, cuts and camera pose.
   const data=tex.image.data;
   for(let i=0;i<s.map.length;i++)data[2*i+1]=s.map[i];
   tex.userData.reference=s.mapKey;tex.needsUpdate=true;
  }
  Object.assign(uniforms.strength,{value:state.heat&&s.heat?state.opacity:0});
  uniforms.bright.value=state.brightness/255;uniforms.contrast.value=state.contrast;
  uniforms.density.value=Number($('density').value)/100;
  uniforms.full.value=$('head').checked;uniforms.selected.value=state.selected||0;
  uniforms.isolate.value=!!state.selected&&state.solo;uniforms.fine.value=state.fine;
  uniforms.slice.value=state.cut;
  if(clipPlane)uniforms.clip.value.set(...clipPlane.normal.toArray(),clipPlane.constant);
 }else{
  for(const [k,mesh] of meshes){
   const always=k!==3&&k!==42&&k<100,matching=k===state.selected;
   mesh.visible=(always||(state.fine?k>=101:k<100))&&(!state.solo||matching)&&(k!==24||matching);
   mesh.material.clippingPlanes=clipPlane?[clipPlane]:[];
   let opacity=state.selected?(matching?1:.115):1;
   mesh.material.transparent=opacity<1;mesh.material.opacity=opacity;mesh.material.depthWrite=opacity===1;
   mesh.renderOrder=matching?0:k===24?3:1;
  }
  paint();
 }
 redraw3D();
}
function compass(){
 const el=$('compass'),w=el.width,ctx=el.getContext('2d');ctx.clearRect(0,0,w,w);ctx.save();ctx.translate(w/2,w/2);
 const q=camera.quaternion.clone().invert(),axes=[[V(1,0,0),'R','L','#ee9991'],[V(0,1,0),'S','I','#7ce0c9'],[V(0,0,-1),'A','P','#91c5ff']];
 ctx.font='600 19px -apple-system,system-ui';ctx.textAlign='center';ctx.textBaseline='middle';
 for(const [v,a,b,c] of axes){
  v.applyQuaternion(q);const sign=v.z>=0?1:-1;
  ctx.beginPath();ctx.moveTo(-v.x*sign*22,v.y*sign*22);ctx.lineTo(v.x*sign*40,-v.y*sign*40);
  ctx.strokeStyle=c;ctx.lineWidth=2.6;ctx.stroke();
  if(Math.hypot(v.x,v.y)>.2){ctx.fillStyle=c;ctx.fillText(sign===1?a:b,v.x*sign*60,-v.y*sign*60)}
 }
 ctx.restore();
}
function frame(){
 req=null;
 if(!renderer||!state.scene||!built||stage.clientWidth<1)return;
 const [w,h]=[stage.clientWidth,stage.clientHeight];
 const fast=interact||orbit.autoRotate;
 const res=state.mode==='mri'?Math.min(fast?.66:1.35, (fast?340:780)/Math.max(w,h)):Math.min(devicePixelRatio||1,2);
 if(renderer.getPixelRatio()!==res)renderer.setPixelRatio(res);
 if(canvas.width!==Math.floor(w*res)||canvas.height!==Math.floor(h*res))renderer.setSize(w,h,false);
 camera.aspect=w/h;
 if(uniforms)uniforms.stride.value=fast?2.1:1.;
 camera.updateProjectionMatrix();orbit.update();
 renderer.render(scene,camera);compass();projectCursor();
 if(orbit.autoRotate)redraw3D();
}
function projectCursor(){
 const w=stage.clientWidth,h=stage.clientHeight;
 $('crossDot').hidden=!state.showPoint||!state.cross;
 if(!$('crossDot').hidden){
  const q=pos(state.point).project(camera);
  $('crossDot').style.left=((q.x+1)*w/2)+'px';$('crossDot').style.top=((1-q.y)*h/2)+'px';
 }
}
export function redraw3D(){if(!req&&renderer&&built)req=requestAnimationFrame(frame)}
function ray(e,hover=false){
 const s=state.scene;if(!s||!built)return;
 const b=canvas.getBoundingClientRect();
 raycaster.setFromCamera(new T.Vector2((e.clientX-b.left)/b.width*2-1,1-2*(e.clientY-b.top)/b.height),camera);
 if(state.mode==='surface'){
  const pool=[...meshes.values()].filter(m=>m.visible&&m.material.opacity>=.4);
  for(const m of pool)if(!m.geometry.boundsTree)m.geometry.boundsTree=new MeshBVH(m.geometry,{maxLeafSize:12});
  const hits=raycaster.intersectObjects(pool,false);
  for(const hit of hits){
   if(clipPlane&&clipPlane.distanceToPoint(hit.point)<-.01)continue;
   return {coord:voxel(hit.point),id:hit.object.userData.id};
  }
 }else{
  const [d,h,w]=s.dims,B=new T.Box3(V(-w/2,-d/2,-h/2),V(w/2,d/2,h/2));
  const p=raycaster.ray.intersectBox(B,V());if(!p)return;
  for(let j=0;j<1500;j++){
   p.addScaledVector(raycaster.ray.direction,.5);
   if(!B.containsPoint(p))break;
   if(clipPlane&&clipPlane.distanceToPoint(p)<0)continue;
   const coord=voxel(p),i=address(s.dims,coord),id=labelAt(s,i,state.fine);
   if(state.solo&&state.selected!==id)continue;
   if(!id&&s.anatomy&&!$('head').checked)continue;
   if(s.display[i]>45||id)return {coord,id};
  }
 }
}
function setSpin(v){if(!orbit)return;orbit.autoRotate=v;$('spin').setAttribute('aria-pressed',String(v));redraw3D()}
function reset(){
 if(!orbit||!state.scene)return;
 const [d,h,w]=state.scene.dims;
 scanSize=state.scene.anatomy?Math.min(206,Math.max(...state.scene.dims)*.92):Math.max(d,h,w);
 const aspect=stage.clientWidth/Math.max(1,stage.clientHeight);
 home=scanSize*(state.scene.anatomy?1.85:2.05)/clamp(aspect||1,.65,1);
 orbit.target.set(0,0,0);camera.position.set(.99,.48,.75).normalize().multiplyScalar(home);
 orbit.minDistance=Math.max(.59*Math.hypot(w,d,h),home*.38);orbit.maxDistance=home*3;
 camera.zoom=1;orbit.update();setSpin(false);redraw3D();
}
export function mount3D(){
 if(!renderer||!state.scene||state.scene.mode==='flat')return;
 built=true;reset();syncVolume();
}
export function dispose3D(){
 if(!renderer)return;
 setSpin(false);built=false;needsColor=true;renderedSettings=null;
 for(const m of meshes.values()){m.geometry.boundsTree=null;m.geometry.dispose();m.material.dispose()}
 group.clear();meshes.clear();tex?.dispose();labelsTex?.dispose();
 if(volumeMesh){scene.remove(volumeMesh);volumeMesh.geometry.dispose();volumeMesh.material.dispose()}
 volumeMesh=tex=labelsTex=uniforms=null;
 renderer.renderLists.dispose();renderer.clear();$('crossDot').hidden=true;$('pickTag').hidden=true;
}
export function initVolume(onMove){
 stage=$('stage');canvas=$('gl');moved=onMove;
 try{
  renderer=new T.WebGLRenderer({canvas,antialias:true,alpha:true,preserveDrawingBuffer:false});
 }catch{
  $('noGl').hidden=false;$('noGl').textContent='WebGL 2 is unavailable. The linked slices and research analysis are still accessible.';return;
 }
 renderer.localClippingEnabled=true;
 scene.add(group);
 scene.add(new T.HemisphereLight(0xebf4ff,0x52465e,1.37));
 const light=(col,intensity,x,y,z)=>{const l=new T.DirectionalLight(col,intensity);l.position.set(x,y,z);scene.add(l)};
 light(0xffeee6,2.25,.56,.91,.43);light(0xb7e9ff,1.83,-.86,.22,-.52);light(0xb7cedf,.58,.4,-.44,1.);
 orbit=new OrbitControls(camera,canvas);orbit.enablePan=false;orbit.enableDamping=false;orbit.autoRotateSpeed=1.35;
 orbit.addEventListener('change',redraw3D);
 orbit.addEventListener('start',()=>{interact=true;setSpin(false);$('pickTag').hidden=true});
 orbit.addEventListener('end',()=>{interact=false;redraw3D()});
 let down=null;
 canvas.addEventListener('pointerdown',e=>{down=[e.clientX,e.clientY]});
 canvas.addEventListener('pointerup',e=>{
  if(down&&Math.hypot(e.clientX-down[0],e.clientY-down[1])<4){const hit=ray(e);if(hit){move(hit.coord);moved(hit.id)}}
  down=null;
 });
 let last=0;
 canvas.addEventListener('pointermove',e=>{
  if(e.buttons||interact||!state.scene||performance.now()-last<60)return;
  last=performance.now();const hit=ray(e,true),tag=$('pickTag'),box=stage.getBoundingClientRect();
  if(!hit||!hit.id){tag.hidden=true;return}
  tag.textContent=state.scene.lookup.get(hit.id)?.name||'MRI';tag.hidden=false;
  tag.style.left=clamp(e.clientX-box.left+12,6,box.width-tag.offsetWidth-5)+'px';tag.style.top=Math.max(3,e.clientY-box.top-36)+'px';
 });
 canvas.addEventListener('pointerleave',()=>$('pickTag').hidden=true);
 $('reset').onclick=reset;$('spin').onclick=()=>setSpin(!orbit.autoRotate);
 const zoom=factor=>{camera.position.setLength(clamp(camera.position.length()*factor,orbit.minDistance,orbit.maxDistance));orbit.update();redraw3D()};
 $('zoomIn').onclick=()=>zoom(.82);$('zoomOut').onclick=()=>zoom(1.22);
 new ResizeObserver(redraw3D).observe(stage);
}
