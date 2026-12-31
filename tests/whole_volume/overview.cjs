// Use only a local Cortex server and its bundled public reference. No upload.
const {chromium}=require('playwright');
const {gunzipSync}=require('node:zlib');
const assert=require('node:assert/strict');

async function main(){
 const port=Number(process.argv[2]);
 assert.ok(Number.isInteger(port)&&port>1024&&port<65536);
 const base='http://127.0.0.1:'+port+'/';
 const browser=await chromium.launch({headless:true,executablePath:process.env.CORTEX_TEST_CHROMIUM,
  args:['--disable-background-networking','--enable-unsafe-swiftshader','--use-gl=angle','--use-angle=swiftshader']});
 const issues=[];
 try{
  const p=await browser.newPage({viewport:{width:1440,height:940}});
  p.setDefaultTimeout(100000);
  const one=s=>p.locator(s),click=s=>one(s).click();
  p.on('pageerror',e=>issues.push(e.name));
  await p.route('**/*',r=>{
   if(!r.request().url().startsWith(base)||r.request().url().includes('/api/')){
    issues.push('Forbidden request');return r.abort();
   }
   return r.continue();
  });
  const example=p.waitForResponse(q=>q.url()===base+'demo/reference.gz');
  await p.goto(base);
  const payload=gunzipSync(await (await example).body());
  const h=payload.readUInt32LE(0);
  const meta=JSON.parse(payload.subarray(4,4+h).toString());
  assert.equal(meta.mode,'template');
  const [d,b,a]=meta.dims,[o,r,c]=meta.original,offset=4+h,shift=offset+o*r*c;
  const sizes=[[a,b,d],[a,d,b],[b,d,a],[c,r,o]];
  await one('#traceFrame').waitFor({state:'visible'});
  const initial=await one('#summary').innerText();
  assert.ok((await one('#facts').innerText()).includes('empty borders'));
  await one('#heatToggle').check({force:true});
  await click('#overview');
  await one('#sheet[open]').waitFor();
  assert.equal(await one('#sheetGrid [aria-current]').count(),1);
  assert.ok((await one('#sheetHint').innerText()).includes('missing anatomy'));
  let count=0;
  for(const axis of [3,0,1,2]){
   await one('#sheetAxis').selectOption(String(axis));
   const [width,height,n]=sizes[axis],seen=[];
   await one('#sheetPage').press('Home');
   assert.equal(await one('#sheetGrid button').first().getAttribute('data-frame'),'1');
   await one('#sheetPage').press('ArrowRight');
   assert.equal(await one('#sheetGrid button').first().getAttribute('data-frame'),'13');
   await one('#sheetPage').press('ArrowLeft');
   assert.equal(await one('#sheetGrid button').first().getAttribute('data-frame'),'1');
   const maximum=Number(await one('#sheetPage').getAttribute('max'));
   assert.equal(maximum,Math.ceil(n/12));
   for(let page=0;page<maximum;page++){
    if(page){
     assert.ok(await one('#sheetNext').isEnabled());
     await click('#sheetNext');
    }
    assert.equal(await one('#sheetPage').inputValue(),String(page+1));
    const cells=await p.evaluate(()=>[...document.querySelectorAll('#sheetGrid .sheetTile')].map(b=>{
     const t=b.querySelector('canvas'),ctx=t.getContext('2d'),x=t.width,y=t.height;
     const data=ctx.getImageData(0,0,x,y).data;
     const values=[];
     for(const f of [.1,.3,.5,.7,.9])for(const g of [.27,.5,.66]){
      const i=Math.floor(x*f),j=Math.floor(y*g),k=4*(j*x+i);
      if(data[k]!==data[k+1]||data[k]!==data[k+2]||data[k+3]!==255)throw Error('Overlay on grayscale');
      values.push([(i+.5)/x,(j+.5)/y,data[k]]);
     }
     return {number:Number(b.dataset.frame),values};
    }));
    for(const {number,values} of cells){
     const z=number-1;
     seen.push(number);
     for(const [f,g,v] of values){
      const i=Math.floor(f*width),j=Math.floor(g*height);
      const index=[shift+(z*b+b-1-j)*a+i,shift+((d-1-j)*b+z)*a+i,
                   shift+((d-1-j)*b+b-1-i)*a+z,offset+(z*r+j)*c+i][axis];
      assert.equal(v,payload[index]);
      count++;
     }
    }
   }
   console.log('Reviewed all',seen.length,'positions in direction',axis);
   assert.deepEqual(seen,Array.from({length:n},(_,i)=>i+1));
   assert.ok(await one('#sheetNext').isDisabled());
   await click('#sheetFirst');
   await click('#sheetGrid [data-frame="1"]');
   assert.ok(!(await one('#sheet').isVisible()));
   assert.equal(await one('.tile[data-axis="'+axis+'"] input').inputValue(),'1');
   assert.equal(await one('#heatToggle').isChecked(),false);
   assert.equal(await one('#summary').innerText(),initial);
   await click('#overview');
  }
  await click('#sheetLast');
  await one('#sheetGrid [data-frame="'+o+'"]').click();
  assert.equal(await one('.tile[data-axis="3"] input').inputValue(),String(o));
  await click('#summary .sheetOpen');
  await one('#sheetGrid button').first().press('Home');
  assert.ok(await one('#sheetFirst').isDisabled());
  await one('#sheetGrid button').first().press('End');
  assert.ok(await one('#sheetLast').isDisabled());
  await click('#sheetPrev');
  assert.equal(await one('#sheetNext').isDisabled(),false);
  for(const [width,height] of [[1440,940],[988,620],[720,840],[414,784],[320,620],[740,338]]){
   await p.setViewportSize({width,height});
   const ok=await p.evaluate(()=>{
    const d=document.getElementById('sheet'),g=document.getElementById('sheetGrid');
    const bounds=d.getBoundingClientRect();
    return bounds.left>=0&&bounds.right<=innerWidth+.1&&bounds.top>=0&&bounds.bottom<=innerHeight+.1&&
      g.clientHeight>=75&&[g,d,...d.querySelectorAll('button')].every(e=>e.scrollWidth<=e.clientWidth+1);
   });
   assert.ok(ok,'Overview overflow at '+width+' by '+height);
  }
  await p.keyboard.press('Escape');
  await one('#sheet').waitFor({state:'hidden'});
  await p.waitForFunction(()=>document.querySelectorAll('#sheetGrid canvas').length===0);
  await p.setViewportSize({width:1440,height:940});
  await click('#playStack');
  await p.waitForFunction(()=>document.querySelector('#playStack').innerText.includes('Pause'));
  await click('#overview');
  assert.ok((await one('#playStack').innerText()).includes('Play all'));
  await click('#sheetClose');
  await click('#examples');await click('#legacy');
  await p.getByText('Nine-slice example').waitFor();
  assert.ok(await one('#overview').isHidden());
  assert.equal(await one('.sheetOpen').count(),0);
  await click('#clear');
  assert.equal(await one('#sheetGrid canvas').count(),0);
  assert.equal(await one('#sheetCount').innerText(),'');
  assert.deepEqual(issues,[]);
  console.log('Checked',count,'grayscale pixels from',d+b+a+o,'thumbnails, all directions and six layouts.');
 }finally{
  await browser.close();
 }
}
main().catch(e=>{console.error(e);process.exitCode=1;});
