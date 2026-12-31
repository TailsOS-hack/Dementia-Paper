import {bindOverview,clearOverview,openOverview} from './overview.js';
import {zipSync} from "fflate";
import {$,all,state,percent,el,text,ramp,color,unpack,chooseMap,address,labelAt,move,cutInfo,clamp} from "./data.js";
import {initSlices,clearSlices,drawSlices,prepareSlices} from "./slices.js";
import {initVolume,mount3D,dispose3D,syncVolume,redraw3D} from "./volume.js";
import {attachExperiment,clearExperiment,showExperiment} from './experiment.js';
import {installProfile,syncProfile} from './profile.js';
const main=document.querySelector('main'),session=document.querySelector('meta[name=cortex-session]').content;
const icons={
 grid:'M4 4h6v6H4zM14 4h6v6h-6zM4 14h6v6H4zM14 14h6v6h-6z',
 info:'M12 11v6m0-10v.2 M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0',
 trash:'M4 6h16M7 6l1 14h8l1-14M9 6V3h6v3',upload:'M12 16V3m-5 5 5-5 5 5M4 14v6h16v-6',
 book:'M12 5c-3-2-6-2-10-1v15q6-2 10 1 4-3 10-1V4c-4-1-7-1-10 1v15',
 expand:'M4 9V4h5m6 0h5v5m0 6v5h-5m-6 0H4v-5',play:'M6 4v16l14-8z',plus:'M4 12h16M12 4v16',minus:'M4 12h16',
 reset:'M3 4v6h6M4 10a8.5 8.5 0 1 1 1 7',flip:'M3 7h17m-5-5 5 5-5 5M21 17H4m5-5-5 5 5 5',
 x:'M5 5l14 14M19 5 5 19',cross:'M12 2v5m0 10v5M2 12h5m10 0h5 M19 12a7 7 0 1 1-14 0 7 7 0 1 1 14 0',
 center:'M12 2v6m0 8v6M2 12h6m8 0h6M14 12a2 2 0 1 1-4 0 2 2 0 1 1 4 0',
 layers:'M2 7 12 2l10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5',search:'M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0M15 15l6 6',
 folder:'M3 5h6l2 3h10v12H3z'};
function drawIcons(){for(const node of all('[data-icon]')){
 const svg=document.createElementNS('http://www.w3.org/2000/svg','svg'),path=document.createElementNS(svg.namespaceURI,'path');
 svg.setAttribute('viewBox','0 0 24 24');svg.setAttribute('aria-hidden','true');
 for(const [k,v] of Object.entries({d:icons[node.dataset.icon],fill:'none',stroke:'currentColor','stroke-width':'1.7','stroke-linecap':'round','stroke-linejoin':'round'}))path.setAttribute(k,v);
 svg.append(path);node.prepend(svg);
}}
function notice(str){text('toast',str);$('toast').hidden=false;clearTimeout(notice.timer);notice.timer=setTimeout(()=>$('toast').hidden=true,3600)}
function panel(name){
 main.dataset.panel=name;for(const b of all('[data-tab]'))b.classList.toggle('on',b.dataset.tab===name);refresh();
}
function expandPanel(id,tile=-1){
 const shrinking=main.classList.contains('big')&&(tile<0||all('.tile')[tile]?.classList.contains('large'));
 main.classList.toggle('big',!shrinking);
 for(const p of all('.pane'))p.classList.toggle('bigPane',!shrinking&&p.id===id);
 $('slices').classList.toggle('oneTile',!shrinking&&tile>=0);
 all('.tile').forEach((t,i)=>t.classList.toggle('large',!shrinking&&i===tile));refresh();
}
function updateFocus(){
 const s=state.scene,r=s?.lookup.get(state.selected);
 $('focusCard').hidden=!r;$('hint3d').hidden=!!r;
 if(r){
  text('selection',r.name);text('measure',r.ml.toFixed(2)+' mL');
  text('isolate',state.solo?'Show all':'Isolate');
 }
 for(const b of all('.roi'))b.classList.toggle('on',+b.dataset.id===state.selected);
}
let tick=null;
function refresh(){
 // WebKit may defer drawing in an occluded window. Keep linked controls
 // and accessible descriptions current even before the next paint.
 if(state.scene){prepareSlices();syncProfile()}
 if(tick)return;
 tick=requestAnimationFrame(()=>{
  tick=null;if(!state.scene)return;
  drawSlices();syncVolume();updateFocus();
 });
}
function chooseRegion(id,center=true){
 const r=state.scene?.lookup.get(id);
 if(!r)return;
 state.selected=id;state.solo=false;
 if(center)move(r.center);
 if(state.cut&&center){
  const a=Number($('axis').value);
  $('depth').value=Math.round(r.center[a]*100/(state.scene.dims[a]-1));ramp($('depth'));
 }
 refresh();
}
function atlas(){
 const s=state.scene;if(!s)return;
 const rows=state.fine?[...s.regions.filter(r=>![3,42].includes(r.id)),...s.parcels]:s.regions;
 const query=$('search').value.trim().toLowerCase(),sort=$('sort').value;
 const collection=rows.filter(r=>r.name.toLowerCase().includes(query));
 collection.sort((a,b)=>sort==='heat'?(b.contribution||0)-(a.contribution||0):sort==='size'?b.ml-a.ml:a.name.localeCompare(b.name));
 text('regionCount',collection.length+' of '+rows.length+' regions');
 text('regionN',String(rows.length));$('regions').replaceChildren();
 $('fine').disabled=!s.parcels.length;$('major').classList.toggle('on',!state.fine);$('fine').classList.toggle('on',state.fine);
 $('sort').options[2].disabled=!s.heat;
 for(const r of collection){
  const b=el('button','roi'),patch=el('span','patch');patch.style.background=color(r.id);
  b.append(patch,el('span','',r.name),el('small','',sort==='heat'?percent(r.contribution||0):r.ml.toFixed(1)+' mL'));
  b.dataset.id=r.id;
  b.onclick=()=>{chooseRegion(r.id);if(innerWidth<721)panel('volume')};
  $('regions').append(b);
 }
 if(!collection.length)$('regions').append(el('p','notice','No matching region. Try another name.'));
 updateFocus();
}
function showAtlas(open){
 $('atlas').hidden=!open;$('analysis').hidden=open;$('showAtlas').classList.toggle('on',open);$('showAnalysis').classList.toggle('on',!open);
 if(open)atlas();
}
function fact(node,k,v){const r=el('div','fact');r.append(el('span','',k),el('b','',v));node.append(r)}
function section(node,title){const b=el('div','section');b.append(el('h3','',title));node.append(b);return b}
function readout(a){
 const r=a.readout;if(!r)return;
 const b=section($('explain'),'How the score adds up');
 const signed=x=>(x>0?'+':'')+x.toFixed(3);
 b.append(el('p','','The same model combines tissue measurements and a 3D image network. Positive values raise the AD score. Negative values lower it.'));
 fact(b,'Calibration offset',signed(r.offset));
 fact(b,'3D network',signed(r.spatial));
 fact(b,'Tissue measurements',signed(r.regional));
 const more=el('details','breakdown');
 more.append(el('summary','','Eight tissue terms'));
 for(const t of [...r.terms].sort((x,y)=>Math.abs(y.value)-Math.abs(x.value)))fact(more,t.name,signed(t.value));
 more.append(el('p','','Each measurement uses a tissue fraction relative to the training group. Terms describe this model only.'));
 b.append(more);
 fact(b,'Total log-odds',signed(r.total));
 b.append(el('p','','The model converts this total to the displayed AD score. Values are rounded and have no clinical reference range.'));
}
const mapNames={original:'Original',foreground:'Whole brain',tissue:'Tissue'};
const mapTips={
 original:'The model’s original Grad-CAM field before subtracting the training means.',
 foreground:'Spread each training mean across the estimated brain foreground.',
 tissue:'Spread each training mean over its corresponding tissue. Use the whole foreground for an absent tissue.'
};
const activeMap=s=>s.mapViews?.find(x=>x.key===s.mapKey)||s.analysis||s.illustration;
function mapFacts(s){
 const cur=activeMap(s),c=s.comparison;
 const pane=$('mapFacts');pane.replaceChildren();
 if(Number.isFinite(cur.outside))fact(pane,'Support outside mask',percent(cur.outside));
 if(Number.isFinite(cur.positiveFraction)){
  fact(pane,'Positive inside mask',percent(cur.positiveFraction));
  if(cur.positiveFraction<.1)pane.append(el('p','motionNote','Fewer than one in ten cells inside the mask have positive support. Scaling can make a small response look bright.'));
 }
 if(!c){
  if(s.comparisonUnavailable)pane.append(el('p','','Alternate maps unavailable. The original score and map passed their checks.'));
  return;
 }
 const b=el('div');b.id='refReadout';b.setAttribute('aria-live','polite');
 fact(b,'Map reference',mapNames[cur.key]);
 if(cur.key!=='original')fact(b,'Top tenth overlap',cur.overlap===null?'Unavailable':percent(cur.overlap));
 b.append(el('p','',mapTips[cur.key]));
 if(cur.key==='original')b.append(el('p','','Select another reference under the 3D view. The prediction stays fixed even if the highlights move.'));
 else b.append(el('p','','The prediction is unchanged. Overlap compares the same number of strongest positive cells with the original map.'));
 const details=el('details','breakdown');
 details.append(el('summary','','How stable is the highlight?'));
 if(c.reversible!==null){
  fact(details,'Can reverse sign',percent(c.reversible));
  fact(details,'Beyond 1% of peak',percent(c.wide));
  details.append(el('p','','Among the original strongest positive tenth, these shares can switch between supporting and opposing the class. We vary how each of eight tissue averages is subtracted. Each location can require a different mix.'));
  details.append(el('p','','The stricter check requires both signs to exceed 1% of the original peak magnitude. A tiny change can reverse a weak signal. Neither value measures disease or clinical confidence.'));
 }else details.append(el('p','','Too few positive cells or too little variation for the top-tenth comparison.'));
 details.append(el('p','','These checks use the model grid before display scaling. We include cells with more than 10% estimated brain occupancy. Overlap needs enough positive support on both maps.'));
 b.append(details);pane.append(b);
}
function mapTools(s){
 const buttons=$('mapTabs');buttons.replaceChildren();
 $('mapRef').hidden=!s.mapViews;
 if(!s.mapViews)return;
 function update(){
  for(const b of buttons.children)b.setAttribute('aria-pressed',String(b.dataset.key===s.mapKey));
  const cur=activeMap(s),target=(s.analysis||s.illustration).target;
  const match=cur.key==='original'?'Original map':cur.overlap===null?'Overlap unavailable':percent(cur.overlap)+' overlap';
  text('heatCaption',(s.illustration?'Demo · ':'')+target+' support · '+match+(s.illustration?' · no diagnosis':' · fixed score'));
 }
 for(const v of s.mapViews){
  const b=el('button','',mapNames[v.key]);b.type='button';b.title=mapTips[v.key];b.dataset.key=v.key;
  b.onclick=()=>{
   if(s!==state.scene)return;
   const opened=$('refReadout')?.querySelector('details')?.open;
   chooseMap(s,v.key);state.heat=true;$('heatToggle').checked=true;
   update();mapFacts(s);atlas();
   if(opened)$('refReadout').querySelector('details').open=true;
   refresh();
  };
  buttons.append(b);
 }
 update();
}
function cutoffNote(a,box){
 const r=a.cutoff;
 if(!r)return;
 if(r.near===true){
  box.append(el('p','motionNote','Close to a possible cutoff. Small numerical differences can affect the stability check.'));
 }else if(r.minimum===1||r.minimum===2){
  const few=r.minimum===1?'a single record':'two records';
  box.append(el('p','motionNote','Cutoff sensitive. The class can change if '+few+' from the calibration group '+(r.minimum===1?'is':'are')+' left out.'));
 }
}
function cutoffDetails(a,b){
 const r=a.cutoff;
 if(!r)return;
 const values=['No change found','One record','Two records'];
 if(r.near!==true&&!(r.near===false&&Number.isInteger(r.minimum)&&r.minimum>=0&&r.minimum<=2))return;
 fact(b,'Cutoff sensitivity',r.near?'Near a boundary':values[r.minimum]);
 b.append(el('p','','The cutoff used 32 calibration records. This check asks how few could be left out to change the class. It covers every single record and pair, keeping the trained models fixed. Even an unchanged class can be wrong.'));
}
// Keep model output in points throughout. Reserve percentages for actual fractions.
const points=p=>(100*p).toFixed(1);
function describe(){
 const s=state.scene,raw=s.source,a=s.analysis,template=s.mode==='template',old=s.mode==='legacy',flat=s.mode==='flat',counts=s.coverage;
 const stack=flat&&s.original[0]>1;
 const title=stack?'DICOM frames':flat?'Single DICOM image':template?'MNI152 reference':old?'Archived example':'Local MRI';
 const seriesType=raw.sequence==='T1'||template?'T1 MRI':'MR series';
 text('caseTitle',title);text('caseInfo',stack?s.original[0]+' original frames · 2D preview':flat?raw.columns+' × '+raw.rows+' pixels':(old?'Resampled · ':seriesType+' · ')+s.original[0]+' '+(old?'planes':'source frames')+' · '+(raw.oblique?'Oblique acquisition':'Spatially ordered'));
 const intro=el('div','intro');
 const container=$('summary');container.replaceChildren(intro);
 if(a){
  intro.append(el('span','cap','Research prediction'),el('h1','',a.target==='AD'?'Model favors AD':'Model favors controls'));
  const sc=el('div','score',points(a.p));sc.append(el('strong','','AD score · 0–100'));intro.append(sc);
  const scale=el('div','scale'),bar=el('div'),cut=el('i');bar.style.width=percent(a.p);cut.style.left=percent(a.threshold);scale.append(bar,cut);intro.append(scale);
  fact(intro,'Decision threshold',points(a.threshold));
  if(Math.abs(a.p-a.threshold)<.001)intro.append(el('p','motionNote','Very close to the threshold. The class uses unrounded scores.'));
  fact(intro,'Model',a.version+' · '+a.arm+' · 3 seeds');
  intro.append(el('p','','This score compares two research labels. It cannot diagnose Alzheimer’s disease, rule it out or estimate personal risk. The model missed cases and flagged controls in development. A label conflict is under review.'));
  if(!raw.confirmed_3d||raw.sequence!=='T1')intro.append(el('p','motionNote','The headers do not confirm both 3D and T1. Verify the original acquisition before interpreting this output.'));
  cutoffNote(a,intro);
  if(a.members?.changes)intro.append(el('p','motionNote','Unstable decision. Removing a single ensemble member can change the class.'));
  intro.append(el('p','motionNote','Review the original slices for blur and missing anatomy. Severe motion and empty padding can pass the checks. Set the result aside if quality is uncertain.'));
 }else{
  intro.append(el('span','badge'+(template?' teal':''),template?'Public template':old?'Sparse archive':flat?'Preview only':'No prediction'));
  intro.append(el('h1','',template?'Reference anatomy':old?'Nine-slice example':stack?'Original frames only':flat?'One image received':'Inspection only'));
  intro.append(el('p','',template?(s.illustration?'Explore a population average. Turn on Heatmap to see the 3D model respond to this example.':'Explore an average brain in 3D. Open a complete T1 series for local model analysis.'):old?'The older viewer sampled nine planes. Gaps between them are intentional.':'No research score or map was generated.'));
 }
 if((template||old)&&s.regions.length){
  const nums=el('div','heroNum');
  for(const [n,title] of [[s.original[0],old?'Resampled planes':'Original frames'],[s.regions.length,'Structures'],[s.parcels.length,'Parcels']]){
   const x=el('div');x.append(el('b','',n),el('small','',title));nums.append(x)
  }
  container.append(nums);
 }
 if(s.original[0]>1&&!old){
  const review=el('button','wide sheetOpen','Review all slices');
  review.type='button';review.setAttribute('aria-haspopup','dialog');review.setAttribute('aria-controls','sheet');
  review.onclick=()=>openOverview(review);container.append(review);
 }
 $('facts').replaceChildren();$('explain').replaceChildren();
 const f=section($('facts'),flat?'Image details':'Scan details');
 fact(f,'Source matrix',raw.columns+' × '+raw.rows+' × '+s.original[0]);
 if(raw.source_spacing_mm&&!stack)fact(f,'Grid spacing',raw.source_spacing_mm.map(x=>+x.toFixed(2)).join(' × ')+' mm');
 if(!old&&!template&&raw.inspection?.includes('thickness'))fact(f,'Slice thickness','Outside requirements');
 else if(!old&&!template&&Number.isFinite(raw.nominal_thickness_mm)&&raw.nominal_thickness_mm>0)
  fact(f,'Slice thickness',(+raw.nominal_thickness_mm.toFixed(3)||'<0.001')+' mm');
 if(!flat)fact(f,'Display',s.dims.slice().reverse().join(' × ')+' · RAS');
 if(counts){
  fact(f,'Model grid coverage',counts.covered===counts.brain?'All tissue planes':'Incomplete');
  fact(f,'Brain frames used',counts.covered+' / '+counts.brain);
  fact(f,'Background only',String(counts.background));
  fact(f,'Estimated intracranial volume',s.metrics.ml+' mL');
  fact(f,'Model input','64 × 64 × 64');
  f.append(el('p','','The model grid combines planes and reduces detail. Even full grid coverage can miss a cropped scan with empty borders.'));
 }
 if(template)fact(f,'Classification','Withheld for template');
 if(s.anatomy)fact(f,'Labels','SynthSeg estimates');
 if(a||old||s.illustration){
  const b=section($('explain'),old?'Archived attribution':'3D Grad-CAM');
  if(a||s.illustration){
   const a=s.analysis||s.illustration;
   fact(b,'Target',a.target==='AD'?'AD class':'CN class');
   fact(b,'Feature grid',a.layer.join(' × '));
   fact(b,'Score replay',a.error<=1e-6?'Matched':'Failed');
   fact(b,'Weight version',a.identity);
   const stats=el('div');stats.id='mapFacts';b.append(stats);mapFacts(s);
  }else fact(b,'Sampled planes','9 of '+s.dims[0]);
  b.append(el('p','',s.heat?'Warm colors show positive support within estimated anatomy. The display hides background and scales each map separately. This exploratory map cannot locate disease.':'This scan has no usable positive attribution.'));
  const focus=a||s.illustration;
  if(s.heat&&focus?.peak){
   const jump=el('button','wide',s.illustration?'Explore 3D heatmap':'Go to strongest support');
   jump.onclick=()=>{
    const peak=activeMap(s).peak;
    move(peak);state.heat=true;$('heatToggle').checked=true;
    state.cut=true;$('cut').checked=true;$('axis').value='2';
    $('depth').value=Math.round(peak[2]*100/(s.dims[2]-1));ramp($('depth'));
    switchMode('mri');refresh();if(innerWidth<=1010)panel('volume')
   };b.append(jump)
  }
 }
 installProfile($('explain'),(a||s.illustration)?.profile);
 if(a?.members){
  const b=section($('explain'),'Decision stability');
  fact(b,'Score range',points(a.members.low)+' – '+points(a.members.high));
  fact(b,'Class changes',a.members.changes+' of 3');
  b.append(el('p','','Each check leaves out one trained model and keeps the same threshold. The range does not measure clinical confidence.'));
  cutoffDetails(a,b);
 }
 if(a?.readout)readout(a);
 if(template&&!s.illustration){
  const b=section($('explain'),'Explore the scan');b.append(el('p','','Click the 3D brain or a slice to link the crosshairs. Select a region to reveal the structures beneath the surface.'));
 }
 $('notices').replaceChildren();
 for(const warning of s.warnings)if(!template)$('notices').append(el('p','note',warning));
 $('browse').hidden=!s.regions.length;$('showAtlas').disabled=!s.regions.length;
 $('analysis').scrollTop=0;
}
function resetVisuals(){
 for(const [k,n] of Object.entries({brightness:0,contrast:100,opacity:72,depth:50,density:52})){
  $(k).value=n;ramp($(k));
 }
 $('head').checked=false;$('cut').checked=false;$('axis').value='2';$('invert').classList.remove('on');
 $('cross').classList.add('on');text('alphaLabel','72%');$('search').value='';$('sort').value='name';
}
function switchMode(mode){
 state.mode=mode;$('surface').classList.toggle('on',mode==='surface');$('mri').classList.toggle('on',mode==='mri');
 $('vrcontrols').hidden=mode!=='mri';refresh();
}
function display(data){
 discard();const s=state.scene=unpack(data);
 Object.assign(state,{point:s.dims.map(v=>Math.floor(v/2)),selected:null,solo:false,fine:false,showPoint:false,cut:false,reverse:false,
   heat:!!s.heat&&!s.illustration,opacity:.72,cross:true,brightness:0,contrast:1});
 prepareSlices();
 $('empty').hidden=true;main.classList.toggle('flat',s.mode==='flat');
 resetVisuals();$('clear').disabled=false;
 $('overview').hidden=s.mode==='legacy'||s.original[0]<2;
 $('playStack').disabled=s.mode==='legacy'||s.original[0]<2;$('surface').disabled=!s.regions.length;
 $('heatToggle').checked=state.heat;$('opacity').disabled=$('heatToggle').disabled=!s.heat;
 document.querySelector('.heatrow').classList.toggle('off',!s.heat);
 text('heatCaption',s.mode==='legacy'?'Sparse archive · 9 planes only':s.illustration?'Template demo · '+s.illustration.target+' support · no diagnosis':s.heat?'Positive support · '+s.analysis.target+' class · exploratory':s.mode==='template'?'Heatmap available on supported research scans.':'No heatmap for this input.');
 $('head').disabled=!s.anatomy;if(!s.anatomy)$('head').checked=true;
 for(const b of all('[data-tab=volume]'))b.disabled=s.mode==='flat';
 $('examples').setAttribute('aria-expanded','false');
 panel(s.mode==='flat'?'slices':'volume');switchMode(s.regions.length?'surface':'mri');
 mapTools(s);showExperiment(s);describe();atlas();showAtlas(false);mount3D();refresh();
 $('overlay').hidden=true;
}
function discard(){
 clearOverview();clearExperiment();dispose3D();clearSlices();state.scene=null;state.selected=null;
 $('mapTabs').replaceChildren();$('mapRef').hidden=true;
 text('heatCaption','Open a study to explore model attribution.');
 for(const id of ['summary','facts','explain','notices','regions','where','coords','selection','measure','caseInfo','pickTag'])$(id).replaceChildren();
 main.classList.remove('big','flat');for(const b of all('[data-tab=volume]'))b.disabled=false;for(const p of all('.pane'))p.classList.remove('bigPane');
 $('clear').disabled=true;$('focusCard').hidden=true;
 $('empty').hidden=false;text('caseTitle','No scan loaded');
}
let token=0,job=null,controller=null,redrop=null;
const headers={'X-Cortex':session};
async function request(path,opts={}){
 const r=await fetch(path,{...opts,headers:{...headers,...opts.headers},cache:'no-store'});
 if(!r.ok){let reason;try{reason=(await r.json()).error}catch{}throw Error(reason||'The local service could not finish. Reopen Cortex and try again.')}
 return r;
}
function cancel(){
 ++token;controller?.abort();controller=null;redrop=null;$('selectSeries').replaceChildren();
 if(job)request('/api/cancel/'+job,{method:'POST',keepalive:true}).catch(()=>{});
 job=null;
}
function dialog(id,title){
 if($('sheet').open)$('sheet').close();
 if($('mapExperiment').open)$('mapExperiment').close();
 $('overlay').hidden=false;$('exampleMenu').hidden=true;text('dialogTitle',title);
 for(const k of ['info','working','failed','upload','selectSeries'])$(k).hidden=k!==id;
 $('close').focus();
}
function finish(){cancel();$('overlay').hidden=true;$('open').focus()}
function open(){cancel();dialog('upload','Open DICOM');text('uploadError','');$('consent').checked=false}
function error(msg){dialog('failed','Could not finish');text('reason',msg)}
const seriesWarnings=new Map([
 ['privacy','Blocked by a privacy flag. Use an approved de-identified export.'],
 ['contrast','Possible contrast use'],['thickness','Thickness missing, inconsistent or above 2 mm'],
 ['projection','Check geometry or localizer'],['parts','Split acquisition needs review'],
 ['derived','Derived or secondary image'],['processed','Check sequence or processing'],
 ['timing','Inconsistent acquisition settings'],['dimensions','Varying image dimensions'],
 ['extent','Fewer than 64 samples on an axis'],['mixed','Sequence varies across files'],
 ['unverified','Header review incomplete']
]);
function seriesChoice(item){
 const button=el('button'),specs=[item.sequence],notes=Array.isArray(item.hints)?item.hints:['unverified'];
 button.type='button';
 if(Number.isFinite(item.nominal)&&item.nominal>0)specs.push(item.nominal+' mm thick');
 specs.push('Spacing checked on import');
 button.append(el('b','',item.label),el('span','seriesSpec',specs.join(' · ')));
 if(notes.length){
  button.classList.add('flagged');
  if(notes.includes('privacy'))button.setAttribute('aria-disabled','true');
  button.append(el('span','seriesAlert',notes.map(v=>seriesWarnings.get(v)||'Check header').join(' · ')));
 }else{
  button.append(el('span','seriesReview','Confirm coverage and contrast timing'));
 }
 return button;
}
function loading(title){dialog('working','Processing locally');text('step',title);$('progress').value=1}
async function example(name){
 cancel();const id=token;discard();loading('Opening the anatomical reference');
 try{const bytes=await(await request('/demo/'+name+'.gz')).arrayBuffer();if(token===id)display(bytes)}
 catch{if(token===id)error('The public example could not be opened. You can still select a local scan.')}
}
async function run(blob,series=''){
 const id=token;job=null;controller=new AbortController();
 const signal=controller.signal;
 loading('Reading the acquisition');
 try{
  const rs=await request('/api/analyze',{method:'POST',body:blob,signal,headers:{'Content-Type':'application/octet-stream','X-Research-Input':'deidentified-t1','X-Series':series}});
  const data=await rs.json();
  if(id!==token){request('/api/cancel/'+data.job,{method:'POST'}).catch(()=>{});return}
  job=data.job;
  while(token===id){
   const status=await(await request('/api/status/'+job,{signal})).json();
   if(id!==token)return;
   if(status.error)throw Error(status.error);
   if(status.choices){
    dialog('selectSeries','Choose one T1 series');
    const box=$('selectSeries');
    box.replaceChildren(el('p','','Choose the original 3D T1 acquired before contrast. These are preliminary header checks. If the choices look alike, export one verified series.'));
    box.closest('.dialog').scrollTop=0;
    for(const item of status.choices){
     const b=seriesChoice(item);
     if(b.getAttribute('aria-disabled')!=='true')b.onclick=()=>{box.replaceChildren();run(blob,item.id)};
     box.append(b);
    }
    return;
   }
   text('step',status.message||'Analyzing');$('progress').value=status.percent||0;
   if(status.ready){
    const data=await(await request('/api/result/'+job,{signal})).arrayBuffer();
    if(id===token){job=null;display(data)}return;
   }
   await new Promise(ok=>setTimeout(ok,460));
  }
 }catch(e){if(id===token)error(e.message||'Check your local DICOM export.')}
}
async function openFiles(list){
 if(!list.length)return;
 if(!$('consent').checked){redrop=list;text('uploadError','Confirm permission and de-identification to continue.');$('consent').focus();return}
 const files=Array.from(list);
 if(files.length>4096||files.reduce((n,f)=>n+f.size,0)>512*1024**2){text('uploadError','Choose at most 4,096 files and 512 MiB.');return}
 cancel();const id=token;discard();loading('Preparing the selected images');
 try{
  let body=files[0];
  if(files.length>1){
   const entries={};let i=0;
   for(const f of files){
    if(id!==token)return;
    const suffix=/\.(dcm|dicom|ima)$/i.test(f.name)?'.dcm':'';
    entries[String(++i).padStart(5,'0')+suffix]=new Uint8Array(await f.arrayBuffer());
   }
   body=new Blob([zipSync(entries,{level:0})],{type:'application/octet-stream'});
  }
  if(id===token)await run(body);
 }catch{if(id===token)error('Files could not be read. Choose the complete local series again.')}
}
async function dropped(event){
 event.preventDefault();$('drop').classList.remove('over');
 const items=[...event.dataTransfer.items],roots=items.map(f=>f.webkitGetAsEntry?.()).filter(Boolean);
 const fallback=[...event.dataTransfer.files];
 if($('overlay').hidden||$('upload').hidden)open();
 if(!roots.length){openFiles(fallback);return}
 const id=token,files=[];
 async function walk(entry,depth=0){
  if(depth>20||files.length>=4096)throw Error('Selection too large.');
  if(entry.isFile){files.push(await new Promise((ok,no)=>entry.file(ok,no)));return}
  const reader=entry.createReader();
  while(true){const page=await new Promise((ok,no)=>reader.readEntries(ok,no));if(!page.length)break;for(const f of page)await walk(f,depth+1)}
 }
 try{for(const r of roots)await walk(r);if(id===token)openFiles(files)}
 catch{if(id===token)text('uploadError','Choose a single scan folder or a standard ZIP.')}
}
function setup(){
 initSlices(()=>{state.selected=null;state.solo=false;refresh()},refresh,a=>expandPanel('slices',a));
 drawIcons();initVolume(id=>{state.selected=null;state.solo=false;refresh()});
 for(const b of all('[data-tab]'))b.onclick=()=>{if(main.classList.contains('big'))expandPanel('volume');panel(b.dataset.tab)};
 for(const b of all('[data-expand]'))b.onclick=()=>expandPanel(b.dataset.expand);
 $('open').onclick=$('emptyOpen').onclick=$('retry').onclick=$('replace').onclick=open;
 bindOverview((axis,point)=>{
  if(main.classList.contains('big'))expandPanel('slices');
  state.heat=false;state.selected=null;state.solo=false;state.cut=false;
  $('heatToggle').checked=false;$('cut').checked=false;
  state.brightness=0;state.contrast=1;
  $('brightness').value=0;$('contrast').value=100;
  ramp($('brightness'));ramp($('contrast'));
  move(point);panel('slices');refresh();
  requestAnimationFrame(()=>document.querySelector('.tile[data-axis="'+axis+'"] canvas')?.focus());
 });
 attachExperiment(mapNames,(point,axis)=>{
  move(point);
  state.selected=null;state.solo=false;state.cross=true;state.heat=true;state.cut=true;
  $('cross').classList.add('on');$('heatToggle').checked=true;$('cut').checked=true;
  $('axis').value=String(axis);
  $('depth').value=Math.round(point[axis]*100/(state.scene.dims[axis]-1));ramp($('depth'));
  switchMode('mri');panel('volume');refresh();
 });
 $('about').onclick=()=>dialog('info','About Cortex');
 $('close').onclick=$('stop').onclick=finish;
 $('clear').onclick=()=>{finish();discard()};
 $('examples').onclick=e=>{e.stopPropagation();$('exampleMenu').hidden=!$('exampleMenu').hidden;$('examples').setAttribute('aria-expanded',String(!$('exampleMenu').hidden))};
 document.addEventListener('click',()=>{$('exampleMenu').hidden=true;$('examples').setAttribute('aria-expanded','false')});
 $('reference').onclick=$('emptyDemo').onclick=()=>example('reference');$('legacy').onclick=()=>example('legacy');
 $('folder').onclick=()=>$('directory').click();$('choose').onclick=$('drop').onclick=()=>$('files').click();
 $('drop').onkeydown=e=>{if(['Enter',' '].includes(e.key)){e.preventDefault();$('files').click()}};
 $('consent').onchange=()=>{if($('consent').checked&&redrop)openFiles(redrop)};
 for(const k of ['files','directory'])$(k).onchange=()=>{const files=[...$(k).files];$(k).value='';openFiles(files)};
 window.ondrop=dropped;window.ondragover=e=>{e.preventDefault();$('drop').classList.add('over')};
 window.ondragleave=()=>$('drop').classList.remove('over');
 window.addEventListener('keydown',e=>{
  if($('mapExperiment').open||$('sheet').open)return;
  if(e.key==='Tab'&&!$('overlay').hidden){
   const items=[...$('overlay').querySelectorAll('button,input,select,a[href],[tabindex]')].filter(
    n=>n.tabIndex>=0&&!n.disabled&&n.getClientRects().length>0);
   const i=items.indexOf(document.activeElement),end=items.length-1;
   if(end>=0&&(i<0||(e.shiftKey?i===0:i===end))){
    e.preventDefault();items[e.shiftKey?end:0].focus();
   }
   return;
  }
  if(e.key==='Escape'){if(!$('overlay').hidden)finish();else if(main.classList.contains('big'))expandPanel('volume');else if(state.selected){state.selected=null;state.solo=false;refresh()}}
 });
 window.addEventListener('pagehide',()=>{cancel();discard()});
 $('showAnalysis').onclick=()=>showAtlas(false);$('showAtlas').onclick=$('browse').onclick=()=>showAtlas(true);
 $('search').oninput=atlas;$('sort').onchange=atlas;
 for(const id of ['major','fine'])$(id).onclick=()=>{state.fine=id==='fine';state.selected=null;state.solo=false;atlas();refresh()};
 $('unselect').onclick=()=>{state.selected=null;state.solo=false;refresh()};
 $('isolate').onclick=()=>{state.solo=!state.solo;refresh()};
 $('surface').onclick=()=>switchMode('surface');$('mri').onclick=()=>switchMode('mri');
 $('cross').onclick=()=>{state.cross=!state.cross;$('cross').classList.toggle('on',state.cross);refresh()};
 $('center').onclick=()=>{move(state.scene.dims.map(x=>Math.floor(x/2)));state.showPoint=false;state.selected=null;state.solo=false;refresh()};
 $('lightReset').onclick=()=>{$('brightness').value=0;$('contrast').value=100;$('brightness').oninput();$('contrast').oninput()};
 $('cut').onchange=()=>{state.cut=$('cut').checked;refresh()};
 $('invert').onclick=()=>{state.reverse=!state.reverse;$('invert').classList.toggle('on',state.reverse);$('cut').checked=state.cut=true;refresh()};
 function cut(){
  $('cut').checked=state.cut=true;
  const [a,x]=cutInfo(),p=state.point.slice();p[a]=x;move(p);refresh();
 }
 $('axis').onchange=cut;
 $('heatToggle').onchange=()=>{state.heat=$('heatToggle').checked;refresh()};
 $('head').onchange=refresh;
 // The experiment, frame overview and tile sliders own their event handlers.
 for(const id of ['depth','density','brightness','contrast','opacity']){
  const input=$(id);
  input.oninput=()=>{
   ramp(input);
   if(input.id==='depth'){cut();return}
   state.brightness=Number($('brightness').value);state.contrast=Number($('contrast').value)/100;
   state.opacity=Number($('opacity').value)/100;text('alphaLabel',$('opacity').value+'%');
   if(input.id==='opacity'&&state.scene?.heat)state.heat=$('heatToggle').checked=true;
   refresh();
  };
 }
 example('reference');
}
setup();
