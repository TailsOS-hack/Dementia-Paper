import {$,el,clamp,ramp,state} from './data.js';
import {sourceFrame,seekSource} from './slices.js';

// The native intensity derivative is separate from the positive 3D Grad-CAM.
// Drawing and navigating this panel never changes the inference result.
export function installProfile(parent,trace){
 if(!trace||!(trace.total>0)||!trace.active||trace.acquired!==state.scene.original[0])return;
 const bars=trace.shares,counts=trace.pixels,n=trace.acquired;
 if(bars.length!==n||counts.length!==n||!bars.every(x=>Number.isFinite(x)&&x>=0))return;
 const top=Math.max(...bars);
 if(!(top>0))return;
 const b=el('div','section traceSection');
 b.append(el('h3','','Original slice sensitivity'));
 b.append(el('p','','Select a bar to navigate. Taller bars mean the AD score is more sensitive to small brightness changes within that frame.'));
 const area=el('div','traceArea'),plot=el('canvas','tracePlot');
 plot.width=Math.max(n,800);plot.height=154;plot.setAttribute('aria-hidden','true');
 const g=plot.getContext('2d');
 if(!g)return;
 const w=plot.width/n,h=plot.height;
 for(let i=0;i<n;i++){
  if(counts[i]<=0)continue;
  const x=Math.round(i*w),width=Math.round((i+1)*w)-x;
  g.fillStyle='#102b31';g.fillRect(x,0,width,h);
  const height=Math.max(0,Math.round((h-8)*bars[i]/top));
  g.fillStyle='#73e3ce';g.fillRect(x,h-height,width,height);
 }
 const marker=el('div','traceCursor');
 marker.id='traceCursor';area.append(plot,marker);
 const range=el('input');
 range.id='traceFrame';range.type='range';range.min='1';range.max=String(n);range.step='1';
 range.setAttribute('aria-label','Select original slice by sensitivity');
 range.oninput=()=>seekSource(Number(range.value)-1);
 const aim=e=>{
  const rect=area.getBoundingClientRect();
  seekSource(clamp(Math.floor(n*(e.clientX-rect.left)/rect.width),0,n-1));
 };
 area.onpointerdown=e=>{area.setPointerCapture(e.pointerId);aim(e)};
 area.onpointermove=e=>{if(area.hasPointerCapture(e.pointerId))aim(e)};
 const status=el('div','traceDetails');status.id='traceDetails';
 const peaks=el('button','wide','Go to highest sensitivity');
 peaks.onclick=()=>seekSource(bars.indexOf(top));
 b.append(area,range,status,peaks);
 b.append(el('p','','Each share sums absolute intensity gradients over brain pixels. Larger slices can have higher shares. Tissue labels and contrast normalization stay fixed. This excludes changes through the anatomical measurements.'));
 parent.append(b);
 syncProfile();
}

export function syncProfile(){
 const range=$('traceFrame');
 if(!range||!state.scene)return;
 const trace=(state.scene.analysis||state.scene.illustration)?.profile;
 if(!trace)return;
 const i=sourceFrame();
 if(!Number.isInteger(i)||i<0||i>=trace.acquired)return;
 const value=trace.shares[i]*100;
 const share=trace.pixels[i]===0?'Background':value>0&&value<.01?'Below 0.01%':value.toFixed(2)+'%';
 const progress='Frame '+(i+1)+' of '+trace.acquired;
 range.value=String(i+1);ramp(range);
 range.setAttribute('aria-valuetext',progress+' · '+share);
 $('traceCursor').style.left=(100*(i+.5)/trace.acquired)+'%';
 $('traceDetails').replaceChildren(el('b','',progress),el('span','',share));
}
