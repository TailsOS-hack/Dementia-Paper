// Private localhost test with fabricated integer ramps and generic headers.
const {chromium}=require('playwright');
const {execFileSync}=require('node:child_process');
const {resolve,delimiter}=require('node:path');
const assert=require('node:assert/strict');
const {gzipSync,gunzipSync}=require('node:zlib');
function fixture(){
 const cwd=resolve(__dirname,'../..');
 return execFileSync(process.env.CORTEX_TEST_PYTHON||'python3',['-B','-c',
  'from test_arrival_series import materials,bundle;import sys;q=materials()[0];q.PatientIdentityRemoved="NO";sys.stdout.buffer.write(bundle([*materials(),q]))'],
  {cwd,env:{...process.env,PYTHONPATH:[cwd,__dirname].join(delimiter)},timeout:90000,maxBuffer:5000000});
}
async function run(){
 const port=Number(process.argv[2]);
 assert.ok(Number.isInteger(port)&&port>1024&&port<65536);
 const base='http://127.0.0.1:'+port+'/';
 const files={name:'demo.zip',mimeType:'application/zip',buffer:fixture()};
 const browser=await chromium.launch({headless:true,executablePath:process.env.CORTEX_TEST_CHROMIUM,
  args:['--disable-background-networking','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
 try {
  const p=await browser.newPage({viewport:{width:1440,height:914}});
  p.setDefaultTimeout(90000);
  const issues=[],requests=[],one=s=>p.locator(s),click=s=>one(s).click();
  await p.route('**/*',async route=>{
   const url=route.request().url();
   if(!url.startsWith(base)){issues.push('Outside request');return route.abort()}
   if(url===base+'demo/reference.gz'){
    // Substitute a fictional previous result in this page only. A later
    // upload must remove the score before it offers a series choice.
    const reply=await route.fetch(),raw=gunzipSync(await reply.body()),size=raw.readUInt32LE(0);
    const meta=JSON.parse(raw.subarray(4,4+size).toString());
    assert.ok(meta.illustration&&!meta.analysis);
    meta.mode='scan';
    meta.analysis={...meta.illustration,arm:'E',version:'UI test',identity:'synthetic',
       threshold:.6,p:.63,target:'AD',cutoff:{near:false,minimum:1},
       members:{low:.61,high:.65,changes:0}};
    delete meta.illustration;
    const json=Buffer.from(JSON.stringify(meta)),prefix=Buffer.alloc(4);
    prefix.writeUInt32LE(json.length);
    return route.fulfill({status:200,contentType:'application/octet-stream',
     body:gzipSync(Buffer.concat([prefix,json,raw.subarray(4+size)]),{level:1})});
   }
   if(url===base+'api/analyze')requests.push(route.request().headers()['x-series']||'');
   return route.continue();
  });
  p.on('pageerror',e=>issues.push(e.name));
  await p.goto(base);
  await one('#traceFrame').waitFor({state:'visible'});
  assert.ok(await one('.score').count()>0);
  async function choose(){
   await click('#open');await one('#consent').check();
   await one('#files').setInputFiles(files);
   await one('#selectSeries').waitFor({state:'visible'});
   const rows=one('#selectSeries button'),s=await rows.allTextContents();
   assert.equal(s.length,4);
   for(const v of s){assert.match(v,/64 slices/);assert.doesNotMatch(v,/PRIVATE|SIMULATED/)}
   assert.match(s[0],/1 mm thick.*Confirm coverage/);
   assert.match(s[1],/Thickness missing, inconsistent or above 2 mm/);
   assert.match(s[2],/Possible contrast use/);
   assert.match(s[3],/Blocked by a privacy flag/);
   assert.equal(await one('#selectSeries .flagged').count(),3);
   assert.equal(await rows.nth(3).getAttribute('aria-disabled'),'true');
   assert.equal(await one('.score').count(),0);
  }
  await choose();
  for(const [width,height] of [[1440,914],[865,630],[412,780],[350,640],[320,536]]){
   await p.setViewportSize({width,height});
   assert.ok(await p.evaluate(()=>{
    const panel=document.querySelector('#overlay .dialog');
    return panel.scrollWidth<=panel.clientWidth+1&&document.documentElement.scrollWidth<=innerWidth+1&&
     [...panel.querySelectorAll('#selectSeries button')].every(b=>b.scrollWidth<=b.clientWidth+1&&
       b.getBoundingClientRect().left>=0&&b.getBoundingClientRect().right<=innerWidth+1);
   }),'Layout at '+width);
  }
  await one('#close').focus();
  for(const i of [0,1,2,3,-1]){
   await p.keyboard.press('Tab');
   assert.ok(await p.evaluate(j=>document.activeElement===(j===-1?document.querySelector('#close'):
    document.querySelectorAll('#selectSeries button')[j]),i),'Tab order '+i);
  }
  await p.keyboard.press('Shift+Tab');
  await p.keyboard.press('Enter');
  assert.ok(await one('#selectSeries').isVisible());
  assert.deepEqual(requests,['']);
  await p.keyboard.press('Shift+Tab');
  await p.keyboard.press('Enter');
  await p.getByText(/headers indicate possible contrast/).first().waitFor({state:'attached'});
  assert.equal(await one('.score').count(),0);
  assert.deepEqual(requests,['','3']);
  await p.setViewportSize({width:1440,height:914});
  await choose();
  await p.getByRole('button',{name:/Thickness missing/}).click();
  await p.getByText(/Slice thickness is missing/).first().waitFor({state:'visible'});
  assert.deepEqual(requests,['','3','','2']);
  assert.equal(await one('.score').count(),0);
  await choose();
  await p.keyboard.press('Escape');
  assert.ok(await one('#overlay').isHidden());
  assert.equal(await one('#selectSeries button').count(),0);
  assert.deepEqual(requests,['','3','','2','']);
  assert.deepEqual(issues,[]);
  console.log('Mixed archive verified at five widths. Tab loop, two exact selections, withheld scores and cancel passed.');
 }finally{await browser.close()}
}
run().catch(e=>{console.error(e);process.exitCode=1});
