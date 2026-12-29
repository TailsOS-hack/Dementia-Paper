// Run against a fresh, dedicated Cortex test server with its public 189-frame template.
// No uploads or patient cases. Compare pixels in memory without saving screenshots.
const assert=require('node:assert/strict');
const {createHash}=require('node:crypto');
const {chromium}=require('playwright');
const hash=data=>createHash('sha256').update(data).digest('hex');

async function main(){
 const port=Number(process.argv[2]);
 assert.ok(Number.isInteger(port)&&port>1024&&port<65536,'Supply a dedicated local test port.');
 const base='http://127.0.0.1:'+port+'/';
 const browser=await chromium.launch({headless:true,executablePath:process.env.CORTEX_TEST_CHROMIUM,
  args:['--disable-background-networking','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
 try {
  const p=await browser.newPage({viewport:{width:1440,height:940}});
  const issues=[],one=s=>p.locator(s),click=s=>one(s).click();
  p.setDefaultTimeout(150000);
  await p.route('**/*',route=>{
   const url=route.request().url();
   if(url.startsWith(base)&&!url.includes('/api/'))return route.continue();
   issues.push('Unexpected request');return route.abort();
  });
  p.on('pageerror',()=>issues.push('Browser error'));
  await p.goto(base);
  await one('#traceFrame').waitFor({state:'visible'});
  assert.match(await one('#caseTitle').innerText(),/MNI152/);
  assert.equal(await one('#mapTabs button').count(),3);
  assert.equal(await one('.score').count(),0);
  assert.ok(await one('#noGl').isHidden());
  await p.getByRole('button',{name:'Explore 3D heatmap'}).click();
  await one('#opacity').press('ArrowLeft');
  await click('#refReadout details summary');
  await click('#showAtlas');
  await one('#sort').selectOption('heat');
  await click('#fine');
  await click('#showAnalysis');
  const state=async()=>{
   await p.evaluate(()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(()=>r()))));
   const sliders=await one('#depth,#traceFrame,#opacity,.tile input').evaluateAll(es=>es.map(e=>e.value));
   const slices=(await one('.tile canvas').evaluateAll(es=>es.map(e=>e.toDataURL()))).map(hash);
   const gl=one('#gl');
   // The app queues a redraw on the next frame. Wait for submitted GPU work
   // and its composition. Do not compare a stale preview under high CPU load.
   await gl.evaluate(e=>{
    const ctx=e.getContext('webgl2');
    if(!ctx||ctx.isContextLost())throw Error('WebGL unavailable');
    ctx.finish();
   });
   const snap=async()=>{
    await p.evaluate(()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(()=>r()))));
    return hash(await gl.screenshot({animations:'disabled'}));
   };
   const volume=await snap();
   assert.equal(await snap(),volume,'Display still changing after GPU completion');
   const shares=hash(await one('#regions').textContent());
   return {sliders,slices,volume,shares};
  };
  const original=await state();
  assert.equal(original.slices.length,4);
  for(const key of ['foreground','tissue','original']){
   await click('#mapTabs [data-key='+key+']');
   const updated=await state();
   assert.equal(await one('#mapTabs [aria-pressed=true]').getAttribute('data-key'),key);
   assert.ok(await one('#refReadout details').evaluate(e=>e.open));
   assert.equal(await one('.score').count(),0);
   assert.match(await one('#heatCaption').textContent(),/no diagnosis/);
   assert.deepEqual(updated.sliders,original.sliders);
   if(key==='original'){
    assert.deepEqual(updated,original);
   }else{
    assert.match(await one('#heatCaption').textContent(),/% overlap/);
    assert.notEqual(updated.volume,original.volume);
    assert.notEqual(updated.shares,original.shares);
    for(const [i,data] of updated.slices.entries())assert.notEqual(data,original.slices[i]);
   }
  }
  // A covered WebKit window can defer animation frames. Both directions
  // must update controls and accessible text within the input event.
  const linked=await p.evaluate(()=>{
   const chart=document.querySelector('#traceFrame');
   const source=document.querySelector('.tile[data-axis="3"] input');
   const caption=document.querySelector('.tile[data-axis="3"] small');
   const errors=[];
   for(let k=1;k<=189;k++){
    const changed=k%2?chart:source;
    changed.value=String(k);
    changed.dispatchEvent(new Event('input',{bubbles:true}));
    const title='Frame '+k+' of 189';
    if(+chart.value!==k||+source.value!==k||caption.textContent!==k+' / 189'||
       !chart.getAttribute('aria-valuetext')?.startsWith(title+' · ')||
       document.querySelector('#traceDetails b')?.textContent!==title)errors.push(k);
   }
   return errors;
  });
  assert.deepEqual(linked,[]);
  console.log('Linked all 189 original frames immediately in both directions.');
  await click('#clear');
  await one('#empty').waitFor({state:'visible'});
  assert.equal(await one('#mapTabs button').count(),0);
  assert.equal(await one('#refReadout').count(),0);
  assert.deepEqual(issues,[]);
  console.log('Verified three map choices, 3D and slice pixels, regional shares, restoration and clear.');
 }finally{
  await browser.close();
 }
}
main().catch(e=>{console.error(e);process.exitCode=1});
