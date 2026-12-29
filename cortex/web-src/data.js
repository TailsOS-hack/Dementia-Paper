import { gunzipSync } from "fflate";
export const $ = id=>document.getElementById(id), all=sel=>[...document.querySelectorAll(sel)];
export const clamp=(v,lo=0,hi=1)=>Math.max(lo,Math.min(v,hi));
export const percent=p=>(100*p).toFixed(1)+'%';
export const dimsProduct=d=>d.reduce((a,b)=>a*b,1);
export const ijk=(d,z,y,x)=>(z*d[1]+y)*d[2]+x;
export const address=(d,p)=>ijk(d,...p.map((v,i)=>clamp(Math.round(v),0,d[i]-1)));
export const inside=(d,p)=>p.every((v,i)=>v>=-.49999 && v<d[i]-.5);
export const transform=(m,p)=>m.slice(0,3).map(r=>r[0]*p[0]+r[1]*p[1]+r[2]*p[2]+r[3]);
export const el=(tag,cls='',label='')=>{const e=document.createElement(tag);e.className=cls;e.textContent=label;return e};
export const text=(id,value)=>$(id).textContent=value;
export const ramp=el=>el.style.setProperty('--at',(Number(el.max)>Number(el.min)?(el.value-el.min)*100/(el.max-el.min):0)+'%');
export const rgb=hex=>[1,3,5].map(i=>parseInt(hex.substring(i,i+2),16));
const palette={2:'#efc9ae',3:'#cc9d99',4:'#67b8d4',5:'#6299b7',7:'#94b9ba',8:'#80aaa6',10:'#b799d6',11:'#ec9a7e',12:'#c68f5b',13:'#f2cb74',14:'#588dae',15:'#6797c5',16:'#bbc59a',17:'#5ddcc0',18:'#eaac77',24:'#477197',26:'#a89ae2',28:'#82b8bf',41:'#eac6b3',42:'#c9a7a5',43:'#7bbcd4',44:'#82aecb',46:'#91b7be',47:'#8bafaf',49:'#bd9dd9',50:'#efa484',51:'#da9c63',52:'#eace88',53:'#55c9b4',54:'#ffba7b',58:'#9987dc',60:'#8acfcd'};
const lobes=['#b395ba','#89bcbc','#d9a183','#a6b5d6','#88b69f','#c0aa8e','#c98f99','#8baacc','#b5c9a9','#c98f80','#83b5d0','#a195ca'];
export const color=id=>palette[id]||lobes[((id-101)%34*7+5)%lobes.length]||'#8398a9';
export const heatColors=Array.from({length:256},(_,i)=>{
 const a=[[60,44,121],[183,54,116],[255,109,58],[255,219,92],[255,251,210]],v=i/255*3.9999,k=Math.floor(v);
 return a[k].map((c,j)=>Math.round(c+(a[k+1][j]-c)*(v-k)));
});
export function unpack(arrayBuffer){
 const bytes=gunzipSync(new Uint8Array(arrayBuffer));
 let length=new DataView(bytes.buffer,bytes.byteOffset).getUint32(0,true),p=4+length;
 if(length>2e6||p>=bytes.length)throw Error('Invalid scene header.');
 const s=JSON.parse(new TextDecoder().decode(bytes.subarray(4,p)));
 if(![2,3].includes(s.format)||s.dims.length!==3||s.original.length!==3||
    [...s.original,...s.dims].some(x=>!Number.isInteger(x)||x<1||x>2048))throw Error('Unsupported scene.');
 function take(n){if(n<0||p+n>bytes.length)throw Error('Incomplete scene.');const sub=bytes.subarray(p,p+n);p+=n;return sub}
 s.frames=take(dimsProduct(s.original));
 const size=dimsProduct(s.dims);
 for(const key of ['display','labels','map','fine'])s[key]=take(size);
 s.lookup=new Map();
 for(const r of [...s.regions,...s.parcels]){
  if(r.n){
   const raw=new Int16Array(take(r.n*8).slice().buffer);
   const verts=new Float32Array(r.n*3), shade=new Uint8Array(r.n);
   for(let i=0;i<r.n;i++){
    verts[i*3]=raw[i*4]/64-(s.dims[2]-1)*.5;
    verts[i*3+1]=raw[i*4+1]/64-(s.dims[0]-1)*.5;
    verts[i*3+2]=raw[i*4+2]/64+(s.dims[1]-1)*.5;
    shade[i]=raw[i*4+3];
   }
   r.verts=verts;r.shade=shade;r.faces=new Uint32Array(take(r.nf*12).slice().buffer);
  }
  s.lookup.set(r.id,r);
 }
 if((s.format===3)!==!!s.comparison)throw Error('Unexpected map comparison.');
 s.mapKey='original';
 if(s.format===3){
  const c=s.comparison,a=s.analysis||s.illustration,regions=[...s.regions,...s.parcels];
  const fraction=n=>Number.isFinite(n)&&n>=0&&n<=1;
  const peak=q=>Array.isArray(q)&&q.length===3&&q.every((v,i)=>Number.isInteger(v)&&v>=0&&v<s.dims[i]);
  if(!s.heat||!['template','scan'].includes(s.mode)||!a||a.arm!=='E'||!peak(a.peak)||
     !Array.isArray(c.views)||c.views.length<1||c.views.length>2||
     !(c.reversible===null&&c.wide===null||fraction(c.reversible)&&fraction(c.wide)&&c.wide<=c.reversible))
      throw Error('Invalid comparison header.');
  s.mapViews=[{key:'original',layer:s.map,peak:a.peak,outside:a.outside,positiveFraction:a.positiveFraction,
               shares:regions.map(r=>r.contribution)}];
  for(const v of c.views){
   if(!['foreground','tissue'].includes(v.key)||s.mapViews.some(x=>x.key===v.key)||
      !peak(v.peak)||!Array.isArray(v.shares)||v.shares.length!==regions.length||
      !v.shares.every(fraction)||!fraction(v.outside)||!fraction(v.positiveFraction)||
      !(v.overlap===null||fraction(v.overlap)))throw Error('Invalid alternative heatmap.');
   s.mapViews.push({...v,layer:take(size)});
  }
 }
 if(p!==bytes.length)throw Error('Scene length mismatch.');
 return s;
}
export function chooseMap(s,key){
 const chosen=s.mapViews?.find(v=>v.key===key);
 if(!chosen)throw Error('Map reference unavailable.');
 s.mapKey=chosen.key;s.map=chosen.layer;
 [...s.regions,...s.parcels].forEach((r,i)=>{r.contribution=chosen.shares[i]});
 return chosen;
}
export function labelAt(s,i,fine){return fine&&s.fine[i]>=101?s.fine[i]:s.labels[i]}
export const state={scene:null,point:[0,0,0],fine:false,selected:null,solo:false,cut:false,reverse:false,heat:false,mode:'surface',opacity:.72,brightness:0,contrast:1,cross:true,showPoint:false};
export function move(q){
 const {scene:s}=state;
 if(!s)return;
 state.point=q.map((v,i)=>clamp(v,0,s.dims[i]-1));
 state.showPoint=true;
}
export const currentIndex=()=>address(state.scene.dims,state.point);
export function cutInfo(){
 const a=Number($('axis').value),reverse=state.reverse;
 return [a,Math.round((state.scene.dims[a]-1)*Number($('depth').value)/100),reverse];
}
