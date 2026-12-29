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
  for(const [name,n,only,needle] of [['projection',7,true,/Projection/],['contrast',7,false,/contrast administration/],
       ['parts',3,true,/split acquisition/],['processed',7,false,/reconstruction/]]){
   await click('#open');
   await one('#consent').check();
   await one('#files').setInputFiles({name:'synthetic.dcm',mimeType:'application/dicom',buffer:fixture(name)});
   await p.getByText(needle).first().waitFor({state:'visible'});
   assert.equal(await one('.score,#traceFrame,#mapTabs button,.roi').count(),0);
   assert.equal(await one('#heatToggle').isDisabled(),true);
   assert.equal(await one('#surface').isDisabled(),true);
   assert.equal(await one('#playStack').isDisabled(),false);
   assert.equal(await one('[data-tab="volume"]').isDisabled(),only);
   assert.equal(await one('.tile:visible').count(),only?1:4);
   assert.equal(await one('#volume').isVisible(),!only);
   assert.equal(await one('#summary h1').innerText(),only?'Original frames only':'Inspection only');
   assert.equal(await one(slider).getAttribute('max'),String(n));
   assert.ok(!/SIMULATED_ONLY|synthetic[.]dcm|No usable positive/.test(await one('body').innerText()));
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
   console.log('Verified',name,n,'frames, withheld result, navigation and 4 widths.');
  }
  assert.equal(sent,4);
  await click('#clear');
  await one('#empty').waitFor({state:'visible'});
  assert.equal(await one('#notices').innerText(),'');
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
