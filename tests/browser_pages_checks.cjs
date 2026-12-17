'use strict';
// Optional browser integration check. Requires Playwright, Edge and an isolated
// running Studio API. Does not submit inference jobs or download any weights.
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const {chromium}=require('playwright');
const base=process.argv[2] || 'http://127.0.0.1:7885';
const output=path.resolve(process.argv[3] || '../../work/multipage-smoke');
const video=process.argv[4] && path.resolve(process.argv[4]);
const tracking=process.argv[5] && path.resolve(process.argv[5]);
const names=['studio','edges','editor','blender','tracking','history','engine','settings'];
fs.mkdirSync(output,{recursive:true});
async function visiblePage(page,name){
  await page.waitForFunction(expected=>window.VFXNavigation?.page===expected,name);
  assert.deepEqual(await page.locator('.app-page[data-page]:visible').evaluateAll(items=>items.map(item=>item.dataset.page)),[name]);
  assert.equal(await page.locator('.app-navigation [aria-current="page"]').getAttribute('data-view'),name);
  assert.equal(new URL(page.url()).hash,'#/'+name);
}
(async()=>{
  const browser=await chromium.launch({channel:'msedge',headless:true});
  const context=await browser.newContext({viewport:{width:1400,height:960},reducedMotion:'reduce'});
  const page=await context.newPage(),errors=[];
  page.on('pageerror',error=>errors.push(error.message));
  const report={pages:names,viewportChecks:[],inputPreserved:false,historyWorks:false,transfers:[],pageErrors:errors};
  try {
    await page.goto(base);await visiblePage(page,'studio');
    await page.locator('#prompt').fill('Сохранить эту сцену при переходе между страницами');
    await page.locator('#steps').focus();await page.locator('#steps').press('Home');await page.locator('#steps').press('ArrowRight');
    for(const width of [1400,900,390]){
      await page.setViewportSize({width,height:960});
      for(const name of names){
        await page.locator('.app-navigation [data-view="'+name+'"]').click();await visiblePage(page,name);
        assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'Horizontal document overflow '+width+' '+name);
        await page.evaluate(()=>{window.scrollTo(0,0);return new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)));});
        await page.screenshot({path:path.join(output,name+'-'+width+'.png'),fullPage:true});
        report.viewportChecks.push({width,page:name});
      }
    }
    await page.setViewportSize({width:1400,height:960});
    await page.locator('[data-view="studio"]').click();
    assert.equal(await page.locator('#prompt').inputValue(),'Сохранить эту сцену при переходе между страницами');
    assert.equal(await page.locator('#steps').inputValue(),'10');report.inputPreserved=true;
    await page.locator('[data-view="editor"]').click();await page.locator('[data-view="tracking"]').click();
    await page.goBack();await visiblePage(page,'editor');await page.goForward();await visiblePage(page,'tracking');report.historyWorks=true;
    await page.goto(base+'/#/engine');await visiblePage(page,'engine');
    await page.reload();await visiblePage(page,'engine');
    await page.goto(base+'/#not-a-page');await visiblePage(page,'studio');
    if(video){
      await page.locator('#file-source').setInputFiles(video);
      await page.waitForFunction(()=>JSON.parse(localStorage.getItem('vfx-project') || '{}').media?.source?.id);
      const prompt=await page.locator('#prompt').inputValue();
      await page.locator('[data-view="edges"]').click();await page.locator('#edge-preview').click();
      await page.locator('#edge-result-preview').waitFor({state:'visible'});
      await page.locator('#edge-create').click();await page.locator('#edge-use').waitFor({state:'visible',timeout:30000});
      await page.locator('#edge-use').click();await visiblePage(page,'studio');
      assert(await page.locator('[data-mode="edges"]').evaluate(el=>el.classList.contains('selected')));
      assert.equal(await page.locator('#prompt').inputValue(),prompt);report.transfers.push('real Canny export -> generation');
      await page.locator('[data-view="editor"]').click();await page.locator('#edit-from-studio').click();
      await page.waitForFunction(()=>!document.getElementById('edit-export').disabled);
      await page.locator('#edit-export').click();await page.locator('#edit-use').waitFor({state:'visible',timeout:30000});
      await page.locator('#edit-use').click();await visiblePage(page,'studio');report.transfers.push('real FFmpeg export -> generation');
      if(tracking){
        const doc=JSON.parse(fs.readFileSync(tracking,'utf8'));
        doc.source_name='';doc.source_frame_start=doc.frame_start;
        const aligned=path.join(output,'aligned-tracking.json');fs.writeFileSync(aligned,JSON.stringify(doc));
        await page.locator('[data-view="tracking"]').click();await page.locator('#tracking-file').setInputFiles(aligned);
        await page.waitForFunction(()=>document.querySelectorAll('#tracking-tracks label').length>0);
        await page.locator('#tracking-video-file').setInputFiles(video);
        await page.waitForFunction(()=>document.getElementById('tracking-video').readyState>=1);
        assert.equal(await page.locator('#tracking-error').isVisible(),false);
        await page.locator('#tracking-play').click();await page.locator('[data-view="history"]').click();
        assert(await page.locator('#tracking-video').evaluate(el=>el.paused));
        await page.locator('[data-view="tracking"]').click();
        assert(await page.locator('#tracking-canvas').evaluate(el=>el.width>100 && el.height>100));
        await page.evaluate(()=>window.scrollTo(0,0));await page.locator('#toast').waitFor({state:'hidden',timeout:7000});
        await page.screenshot({path:path.join(output,'tracking-loaded.png'),fullPage:true});
        report.transfers.push('tracking attachment survives navigation, hidden playback paused');
      }
    }
    assert.deepEqual(errors,[]);console.log(JSON.stringify(report,null,2));
    fs.writeFileSync(path.join(output,'browser-validation.json'),JSON.stringify(report,null,2));
  } finally {await context.close();await browser.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
