// Optional local browser integration check for a built viewer and its public template.
// Run with a dedicated test instance. Never point this test at a session containing a case.
const {chromium}=require('playwright');
const assert=require('node:assert/strict');

async function main(){
 const port=Number(process.argv[2]);
 assert.ok(Number.isInteger(port)&&port>1024&&port<65536,'Give a dedicated local test port.');
 const base='http://127.0.0.1:'+port+'/';
 const b=await chromium.launch({headless:true,executablePath:process.env.CORTEX_TEST_CHROMIUM,
  args:['--disable-background-networking','--enable-unsafe-swiftshader']});
 const p=await b.newPage({viewport:{width:1440,height:940}});
 p.setDefaultTimeout(150000);
 const issues=[];
 await p.route('**/*',r=>{
  const u=r.request().url();
  if(u.startsWith(base)&&!u.includes('/api/'))return r.continue();
  issues.push('Unexpected request');return r.abort();
 });
 p.on('pageerror',()=>issues.push('Application error'));
 try {
  await p.goto(base);
  await p.locator('#traceFrame').waitFor({state:'visible'});
  assert.match(await p.locator('#caseTitle').innerText(),/MNI152/);
  await p.evaluate(()=>{
   const f=document.querySelector('#traceDetails');
   const t=document.querySelector('#traceFrame');
   const q=document.querySelector('.tile[data-axis="3"] input');
   window.steps=[];
   window.mismatch=0;
   document.querySelector('#playStack').addEventListener('click',()=>{
    window.steps=[];window.mismatch=0;
   },{once:true,capture:true});
   new MutationObserver(()=>{
    if(!t.isConnected)return;
    if(t.value!==q.value||!f.textContent.includes('Frame '+t.value+' of 189'))window.mismatch++;
    if(window.steps.at(-1)!==Number(t.value))window.steps.push(Number(t.value));
   }).observe(f,{childList:true,subtree:true});
  });
  const play=p.locator('#playStack');
  await play.click();
  await p.waitForFunction(()=>window.steps.length>=5);
  await play.click();
  assert.match(await play.innerText(),/Resume/);
  await p.waitForTimeout(500);
  const frame=p.locator('#traceFrame');
  const hold=await frame.inputValue();
  await p.waitForTimeout(800);
  assert.equal(await frame.inputValue(),hold);
  await play.click();
  await p.waitForFunction(()=>document.querySelector('#traceFrame').value==='189'&&
    document.querySelector('#playStack').textContent==='Play all',null,{timeout:1500000});
  const data=await p.evaluate(()=>({steps:window.steps,errors:window.mismatch}));
  assert.equal(data.errors,0);
  assert.deepEqual(data.steps,Array.from({length:189},(_,i)=>i+1));
  await play.click();
  await p.waitForFunction(()=>{
   const index=Number(document.querySelector('#traceFrame').value);
   return index>=3&&index<189;
  });
  const slide=p.locator('.tile[data-axis="3"] input');
  await slide.press('End');
  await p.waitForTimeout(700);
  assert.equal(await slide.inputValue(),'189');
  assert.match(await play.innerText(),/Play all/);
  await play.click();
  await p.locator('#clear').click();
  await p.locator('#empty').waitFor({state:'visible'});
  await p.waitForTimeout(600);
  assert.equal(await frame.count(),0);
  assert.ok(await play.isDisabled());
  assert.deepEqual(issues,[]);
  console.log('Checked all 189 public frames, linked views, pause, resume, navigation and clear.');
 } finally {
  await b.close();
 }
}
main().catch(error=>{console.error(error);process.exitCode=1});
