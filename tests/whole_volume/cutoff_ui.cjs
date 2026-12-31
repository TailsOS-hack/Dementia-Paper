// Offline UI check. Substitute fictional predictions in the public template.
// No scan upload, local session data, permanent example or personal material.
const assert=require('node:assert/strict');
const {chromium}=require('playwright');
const {gzipSync,gunzipSync}=require('node:zlib');

async function main(){
 const port=Number(process.argv[2]);
 assert.ok(Number.isInteger(port)&&port>1024&&port<65536);
 const base='http://127.0.0.1:'+port+'/';
 const browser=await chromium.launch({headless:true,executablePath:process.env.CORTEX_TEST_CHROMIUM,
   args:['--disable-background-networking','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
 try {
  const p=await browser.newPage({viewport:{width:1440,height:930}});
  p.setDefaultTimeout(120000);
  const issues=[];
  let check;
  const one=s=>p.locator(s);
  p.on('pageerror',e=>issues.push(e.name));
  await p.route('**/*',async route=>{
   const url=route.request().url();
   if(!url.startsWith(base)||url.includes('/api/')){
    issues.push('Unexpected request');return route.abort();
   }
   if(url!==base+'demo/reference.gz')return route.continue();
   const r=await route.fetch();
   const payload=gunzipSync(await r.body());
   const n=payload.readUInt32LE(0);
   const meta=JSON.parse(payload.subarray(4,4+n).toString());
   assert.ok(!meta.analysis&&meta.illustration);
   const ad=check?.minimum!==2;
   meta.mode='scan';
   meta.source.nominal_thickness_mm=1.375;
   meta.analysis={...meta.illustration,arm:'E',version:'UI test',identity:'synthetic',
     threshold:.6,p:ad ? .63 : .59,target:ad?'AD':'CN',cutoff:check,
     members:{low:ad ? .61 : .52,high:ad ? .65 : .597,changes:0}};
   delete meta.illustration;
   const head=Buffer.from(JSON.stringify(meta));
   const size=Buffer.alloc(4);
   size.writeUInt32LE(head.length);
   return route.fulfill({status:200,contentType:'application/octet-stream',
      body:gzipSync(Buffer.concat([size,head,payload.subarray(4+n)]),{level:1})});
  });
  for(const [c,label,warning] of [[{near:false,minimum:1},'One record','a single record'],
      [{near:false,minimum:2},'Two records','two records'],
      [{near:true,minimum:null},'Near a boundary','Close to a possible cutoff'],
      [{near:false,minimum:0},'No change found',''],[undefined,'','']]){
   check=c;
   await p.goto(base);
   await one('.score').waitFor({state:'visible'});
   const summary=await one('#summary').innerText();
   const detail=await one('#explain').innerText();
   assert.equal(summary.includes('Cutoff sensitive.'),c?.minimum===1||c?.minimum===2);
   assert.equal(summary.includes('Close to a possible cutoff'),Boolean(c?.near));
   assert.equal(detail.includes('Cutoff sensitivity'),Boolean(c));
   if(label)assert.ok(detail.includes(label));
   if(warning)assert.ok(summary.includes(warning));
   assert.ok(summary.includes(c?.minimum===2?'59.0':'63.0'));
   assert.ok(!summary.includes('%')&&summary.includes('AD score · 0–100'));
   assert.ok(summary.includes('personal risk')&&summary.includes('conflict'));
   assert.ok(summary.includes('empty padding')&&summary.includes('Review all slices'));
   assert.ok((await one('#facts').innerText()).includes('Model grid coverage'));
   assert.ok(summary.includes(c?.minimum===2?'Model favors controls':'Model favors AD'));
   assert.ok((await one('#facts').innerText()).includes('1.375 mm'));
   await one('#mapTabs [data-key=tissue]').click();
   assert.equal(await one('#summary').innerText(),summary);
   for(const width of [320,420,950,1440]){
    await p.setViewportSize({width,height:930});
    assert.ok(await one('#analysis').evaluate(e=>e.scrollWidth<=e.clientWidth+1));
   }
  }
  assert.deepEqual(issues,[]);
  console.log('All five cutoff states passed on four widths. No upload or outside requests.');
 }finally{
  await browser.close();
 }
}
main().catch(e=>{console.error(e);process.exitCode=1;});
