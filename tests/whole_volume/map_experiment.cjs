// Use only the bundled MNI152 example on a fresh local server. No screenshots,
// uploads, analysis requests, or external network access. Recompute the expected
// blocks from the archived matrix without using any browser display code.
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const {gunzipSync,gzipSync}=require('node:zlib');
const {createHash}=require('node:crypto');
const hash=bytes=>createHash('sha256').update(bytes).digest('hex');

const product=d=>d.reduce((a,b)=>a*b,1);
function parse(buffer){
 const raw=gunzipSync(buffer);
 const offset=4+raw.readUInt32LE(0),meta=JSON.parse(raw.subarray(4,offset));
 assert.equal(meta.mode,'template');assert.equal(meta.analysis,null);
 assert.equal(meta.original[0],189);
 assert.equal(meta.experiment.version,'WHV-E3');
 assert.deepEqual(Object.keys(meta.experiment.views),['original','foreground','tissue']);
 const n=product(meta.dims),first=offset+product(meta.original);
 const pixels=raw.subarray(first,first+n);
 return {meta,raw,offset,pixels};
}
function repackage({meta,raw,offset},edit){
 const info=structuredClone(meta);edit(info.experiment);
 const b=Buffer.from(JSON.stringify(info));
 const count=Buffer.alloc(4);count.writeUInt32LE(b.length);
 return gzipSync(Buffer.concat([count,b,raw.subarray(offset)]),{level:1});
}
function coords(axis,[z,y,x],d){
 if(axis===0)return [x,d[1]-1-y,z];
 if(axis===1)return [x,d[0]-1-z,y];
 return [d[1]-1-y,d[0]-1-z,x];
}
function predicted({meta,pixels},key,slot,axis,z){
 const [depth,height,width]=meta.dims;
 const m=meta.experiment.frame,sets=meta.experiment.views[key].sets;
 const highlights=new Set(sets[0]),comparisons=new Set(sets[slot]);
 const w=axis===2?height:width,h=axis===0?height:depth;
 const answer=new Uint8ClampedArray(w*h*4);
 let first=0,second=0;
 for(let u=0;u<w;u++)for(let v=0;v<h;v++){
  const point=axis===0?[z,height-v-1,u]:axis===1?[depth-v-1,z,u]:[depth-v-1,height-1-u,z];
  const index=(point[0]*height+point[1])*width+point[2];
  const cell=m.slice(0,3).map(row=>Math.floor(row.reduce((s,a,i)=>s+a*(point[i]??1),0)));
  const block=cell.some(f=>f<0||f>15)?-1:256*cell[0]+16*cell[1]+cell[2];
  const high=highlights.has(block),low=comparisons.has(block);
  if(high)first++;
  if(low)second++;
  const tint=high?[255,161,55]:[43,222,219];
  const a=high ? .63 : low ? ((u+v)%5<2 ? .74 : .43) : 0;
  for(let j=0;j<3;j++)answer[4*(v*w+u)+j]=pixels[index]*(1-a)+a*tint[j];
  answer[4*(v*w+u)+3]=255;
 }
 return {w,h,answer,first,second};
}
async function inspectImage(page,source,key,slot,axis,point){
 const c=page.locator('#expScan');
 const [col,row,z]=coords(axis,point,source.meta.dims);
 assert.equal(Number(await page.locator('#expRange').inputValue()),z+1);
 const {w,h,answer,first,second}=predicted(source,key,slot,axis,z);
 const rendered=await c.evaluate(node=>{
  const ctx=node.getContext('2d');
  const {width:w,height:h}=node;
  const data=ctx.getImageData(0,0,w,h).data;
  let binary='';
  for(let y=0;y<h;y+=2)for(let x=0;x<w;x+=2){
   const r=(y*w+x)*4;
   binary+=String.fromCharCode(data[r],data[r+1],data[r+2],data[r+3]);
  }
  return {w,h,bytes:btoa(binary)};
 });
 assert.deepEqual([rendered.w,rendered.h],[w*2,h*2]);
 const pixels=Buffer.from(rendered.bytes,'base64');
 assert.equal(pixels.length,answer.length);
 let tested=0;
 for(let x=0;x<w;x++)for(let y=0;y<h;y++){
  if(Math.abs(x-col)<10&&Math.abs(y-row)<10)continue; // cursor only
  const i=4*(y*w+x);
  for(let j=0;j<4;j++)assert.ok(Math.abs(pixels[i+j]-answer[i+j])<=1,'Block color or position differs');
  tested++;
 }
 assert.ok(tested>.97*w*h);
 return [tested,first,second];
}
async function main(){
 const port=Number(process.argv[2]);
 assert.ok(Number.isInteger(port)&&port>1024&&port<65536);
 const base='http://127.0.0.1:'+port+'/';
 const browser=await chromium.launch({headless:true,executablePath:process.env.CORTEX_TEST_CHROMIUM,
   args:['--disable-background-networking','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
 try{
  const p=await browser.newPage({viewport:{width:1440,height:940}}),issues=[];
  const one=selector=>p.locator(selector),click=selector=>one(selector).click();
  p.setDefaultTimeout(120000);
  let alternate=null;
  await p.route('**/*',route=>{
   const url=route.request().url();
   if(!url.startsWith(base)||url.includes('/api/')){
    issues.push('Unexpected request');return route.abort();
   }
   if(alternate&&url===base+'demo/reference.gz'){
    return route.fulfill({status:200,body:alternate,contentType:'application/octet-stream'});
   }
   return route.continue();
  });
  p.on('pageerror',()=>issues.push('Browser exception'));
  const received=p.waitForResponse(base+'demo/reference.gz');
  await p.goto(base);
  const source=parse(await (await received).body()),{meta}=source;
  const score=async()=>assert.equal(await one('.score').count(),0);
  const legacy=async()=>{await click('#examples');await click('#legacy');await one('#summary h1').filter({hasText:'Nine-slice example'}).waitFor()};
  const reference=async()=>{await click('#examples');await click('#reference');await one('#testMap').waitFor()};
  const map=one('#mapExperiment');
  await one('#testMap').waitFor();await score();
  assert.equal(await map.isVisible(),false);
  await click('#testMap');await one('#expScan').waitFor();
  assert.match(await one('#expRef').textContent(),/no diagnosis/);
  assert.match(await one('#expPosition').textContent(),/Highlight/);
  const imgs=new Set();let checks=0,marks=0,compared=0;
  for(const key of ['original','foreground','tissue']){
   await one('#expReference').selectOption(key);
   const result=meta.experiment.views[key];
   const num=await one('#expTable tbody td').evaluateAll(a=>a.map(e=>parseFloat(e.title)/100));
   const values=['signal','anatomy','joint'].flatMap(kind=>{
    const r=result.effects[kind];
    const avg=r.drops.slice(2).reduce((a,b)=>a+b)/4;
    return [r.drops[0],avg,r.drops[0]-avg];
   });
   assert.equal(num.length,9);
   assert.ok(num.every((v,i)=>Math.abs(v-values[i])<1e-12));
   for(let slot=1;slot<=5;slot++){
    await one('#expCompare').selectOption(String(slot));
    assert.match(await one('#expMatch').innerText(),new RegExp(result.sets[0].length+' blocks per set'));
    assert.ok((await one('#expMatchInfo').innerText()).includes((100*result.tissue[slot-1]).toFixed(1)+'%'));
   }
   // Anchor at the scan cursor. Range navigation changes only the test preview.
   await click('#expCursor');
   const point=meta.dims.map(x=>Math.floor(x/2));
   for(const axis of [0,1,2]){
    await one('#expPlanes button').nth(axis).click();
    // Verify every comparison, including the low-ranked set. Check off-center
    // sections to detect reflected slice order even on near-symmetric anatomy.
    const seek=async z=>one('#expRange').evaluate((slider,value)=>{
     slider.value=String(value+1);
     slider.dispatchEvent(new Event('input',{bubbles:true}));
    },z);
    for(const offset of [-13,9,0]){
     const anchored=point.slice();
     anchored[axis]+=offset;
     await seek(anchored[axis]);
     for(let slot=1;slot<=5;slot++){
      await one('#expCompare').selectOption(String(slot));
      const [n,a,b]=await inspectImage(p,source,key,slot,axis,anchored);
      checks+=n;marks+=a;compared+=b;
     }
    }
    const picture=await one('#expScan').evaluate(c=>c.toDataURL());
    imgs.add(hash(picture));
    await click('#expNext');
    assert.equal(Number(await one('#expRange').inputValue()),point[axis]+2);
    await one('#expRange').press('ArrowLeft');
    assert.equal(Number(await one('#expRange').inputValue()),point[axis]+1);
    await one('#expScan').press('ArrowRight');
    await one('#expScan').press('ArrowLeft');
    assert.equal(hash(await one('#expScan').evaluate(c=>c.toDataURL())),hash(picture));
   }
   await score();
  }
  assert.ok(imgs.size>=6&&marks>0&&compared>0);
  await click('#expFind');assert.match(await one('#expPosition').textContent(),/Highlight/);
  await click('#expDetail summary');assert.match(await one('#expMethod').textContent(),/four matches/);
  await click('#expDetail summary');
  await click('#expCursor');await one('#expScan').press('ArrowRight');
  await one('#expScan').press('ArrowDown');await click('#expNext');
  await click('#expLocate');await map.waitFor({state:'hidden'});
  assert.ok(await one('#cut').isChecked()&&await one('#heatToggle').isChecked());
  assert.equal(await one('#axis').inputValue(),'2');
  assert.equal(await one('#mapTabs [aria-pressed=true]').getAttribute('data-key'),'tissue');
  const center=meta.dims.map(n=>Math.floor(n/2));
  const where=await one('.tile input').evaluateAll(a=>a.slice(0,3).map(e=>Number(e.value)-1));
  assert.deepEqual(where,[center[0]-1,center[1]-1,center[2]+1]);
  await click('#testMap');await p.keyboard.press('Escape');
  await map.waitFor({state:'hidden'});await click('#clear');
  assert.ok(await one('#testMap').isHidden());assert.equal(await one('#expPosition').textContent(),'');
  assert.equal(await one('#expTable td').count(),0);
  assert.deepEqual(await one('#expScan').evaluate(c=>[c.width,c.height]),[1,1]);
  await legacy();assert.ok(await one('#testMap').isHidden());
  for(const edit of [e=>e.views.original.sets[0][0]=e.views.original.sets[2][0],
                     e=>e.views.original={unavailable:'amount'},e=>e.views.tissue.effects.joint.mean+=.1]){
   alternate=repackage(source,edit);
   await reference();await click('#testMap');await one('#expMissing').waitFor();
   assert.ok(await one('#expWorkspace').isHidden());
   assert.equal(await one('#expTable td').count(),0);
   await click('#expClose');await click('#clear');
  }
  assert.deepEqual(issues,[]);
  console.log('WHV-E3 · 3 references, 5 comparisons, 3 axes, 3 positions,',checks,'display pixels including',
              marks,'focus and',compared,'comparison pixels, linked 3D position, clearance and 3 invalid tests.');
 }finally{await browser.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1});
