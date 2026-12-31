// Dedicated local app server only. The Python fixtures are invented integer ramps.
// CORTEX_TEST_PYTHON selects the study environment. No clinical input is read.
const {chromium}=require('playwright');
const {execFileSync}=require('node:child_process');
const {resolve,delimiter}=require('node:path');
const assert=require('node:assert/strict');
function fixture(kind){
 const cwd=resolve(__dirname,'../..');
 return execFileSync(process.env.CORTEX_TEST_PYTHON||'python3',['-B','-c',
  'from test_series_scope import synthetic; import sys; sys.stdout.buffer.write(synthetic(sys.argv[1]))',kind],
  {cwd,env:{...process.env,PYTHONPATH:[cwd,__dirname].join(delimiter)},timeout:90000});
}
async function main(){
 const port=Number(process.argv[2]);
 assert.ok(Number.isInteger(port)&&port>1024&&port<65536);
 const base='http://127.0.0.1:'+port+'/';
 const browser=await chromium.launch({headless:true,executablePath:process.env.CORTEX_TEST_CHROMIUM,
  args:['--disable-background-networking','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
 const issues=[];
 try {
  const p=await browser.newPage({viewport:{width:1440,height:924}});
  p.setDefaultTimeout(100000);
  const one=s=>p.locator(s),click=s=>one(s).click();
  let sent=0;
  await p.route('**/*',route=>{
   const url=route.request().url();
   if(!url.startsWith(base)){issues.push('Outside request');return route.abort()}
   if(url===base+'api/analyze')sent++;
   return route.continue();
  });
  p.on('pageerror',e=>issues.push('UI '+e.name));
  await p.goto(base);
  await one('#traceFrame').waitFor({state:'visible'});
  const slider='.tile[data-axis="3"] input';
  const cases=[['projection',7,true,/Projection/],['contrast',7,false,/contrast administration/],
       ['parts',3,true,/split acquisition/],['processed',7,false,/reconstruction/],
       ['derived',7,false,/derived or secondary/],['stack',7,true,/Slice numbers/],
       ['timing',7,false,/Acquisition settings differ/],['diffusion',7,false,/reconstruction/],
       ['repeated',7,true,/Identical image content/],['blank',7,true,/uniform frame/],
       ['thickness',64,false,/Slice thickness/]];
  assert.equal(cases.length,11);
  for(const [name,n,only,needle] of cases){
   const count=sent;
   await click('#open');
   await one('#consent').check();
   await p.evaluate(selector=>{
    const slot=document.querySelector('#empty'),tiles=[...document.querySelectorAll('.tile')];
    window.statusChanges=[];
    window.statusObserver=new MutationObserver(()=>{
     const s=document.querySelector(selector);
     const clear=tiles.every(t=>t.querySelector('input').disabled&&t.querySelector('input').max==='1'
         &&t.querySelector('small').textContent===''&&t.querySelector('canvas').width===1);
     window.statusChanges.push([slot.hidden,clear,s.max,s.disabled,s.closest('.tile').querySelector('small').textContent]);
    });
    window.statusObserver.observe(slot,{attributes:true,attributeFilter:['hidden']});
   },slider);
   await one('#files').setInputFiles({name:'synthetic.dcm',mimeType:'application/dicom',buffer:fixture(name)});
   await p.getByText(needle).first().waitFor({state:'visible'});
   // Observe the transition before the next paint, even when the previous
   // example had 189 frames. A delayed update must not conceal stale controls.
   const states=await p.evaluate(()=>{window.statusObserver.disconnect();return window.statusChanges});
   assert.deepEqual(states[0],[false,true,'1',true,'']);
   const first=states.find(row=>row[0]);
   assert.deepEqual(first.slice(0,4),[true,false,String(n),false]);
   assert(first[4].endsWith(' / '+n));
   assert.equal(await one('.score,#traceFrame,#mapTabs button,.roi').count(),0);
   if(name==='thickness'){
    const facts=await one('#facts').innerText();
    assert.ok(facts.includes('Grid spacing')&&facts.includes('Outside requirements'));
    assert.ok((await one('#notices').innerText()).includes('2 mm'));
   }
   assert.equal(await one('#heatToggle').isDisabled(),true);
   assert.equal(await one('#surface').isDisabled(),true);
   assert.equal(await one('#playStack').isDisabled(),false);
   assert.equal(await one('[data-tab="volume"]').isDisabled(),only);
   assert.equal(await one('.tile:visible').count(),only?1:4);
   assert.equal(await one('#volume').isVisible(),!only);
   assert.equal(await one('#summary h1').innerText(),only?'Original frames only':'Inspection only');
   assert.equal(await one(slider).getAttribute('max'),String(n));
   assert.ok(!/SIMULATED_ONLY|synthetic[.]dcm|No usable positive/.test(await one('body').innerText()));
   assert.ok(await one('#overview').isVisible());
   assert.equal(await one('#sheetGrid canvas').count(),0);
   await click('#overview');
   assert.equal(await one('#sheetAxis').isDisabled(),only);
   assert.equal(await one('#sheetAxis').inputValue(),'3');
   if(!await one('#sheetLast').isDisabled())await click('#sheetLast');
   await click('#sheetGrid [data-frame="'+n+'"]');
   assert.equal(await one(slider).inputValue(),String(n));
   await p.waitForFunction(()=>document.querySelectorAll('#sheetGrid canvas').length===0);
   assert.equal(await one('#heatToggle').isChecked(),false);
   await p.evaluate(s=>{
    const el=document.querySelector(s);
    window.frameSequence=[];
    window.watch=new MutationObserver(()=>window.frameSequence.push(Number(el.value)));
    window.watch.observe(el.closest('.tile').querySelector('small'),{childList:true,subtree:true});
   },slider);
   await click('#playStack');
   await p.waitForFunction(([s,n])=>Number(document.querySelector(s).value)===n&&document.getElementById('playStack').innerText.includes('Play all'),[slider,n]);
   const order=await p.evaluate(()=>{window.watch.disconnect();return window.frameSequence});
   assert.deepEqual(order.slice(order.indexOf(1)).filter((v,i,a)=>i===0||v!==a[i-1]),Array.from({length:n},(_,i)=>i+1));
   await one('.tile[data-axis="3"] canvas').press('Home');
   await p.waitForFunction(s=>document.querySelector(s).value==='1',slider);
   for(const width of [974,414,320]){
    await p.setViewportSize({width,height:780});
    if(width<721){
     await click('[data-tab="inspector"]');
     assert.equal(await one('#summary').isVisible(),true);
    }
    await click('[data-tab="slices"]');
    assert.equal(await one(slider).isVisible(),true);
    assert.equal(await one('.tile:visible').count(),only?1:4);
    assert.ok(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
   }
   await p.setViewportSize({width:1440,height:924});
   assert.equal(sent-count,1);
   console.log('Verified',name,n,'frames, withheld result, navigation and 4 widths.');
  }
  assert.equal(sent,cases.length);
  await click('#clear');
  await one('#empty').waitFor({state:'visible'});
  assert.equal(await one('#notices').innerText(),'');
  assert.equal(await one('.tile input[disabled][max="1"]').count(),4);
  await click('#emptyDemo');
  await one('#traceFrame').waitFor({state:'visible'});
  assert.equal(await one('#mapTabs button').count(),3);
  assert.equal(await one('[data-tab="volume"]').isDisabled(),false);
  assert.equal(await one('.score').count(),0);
  assert.deepEqual(issues,[]);
  console.log('Reset and public reference restoration passed.');
 }finally{await browser.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1});
