'use strict';
// Real HTTP + Windows build browser test. Uses an isolated copied checkpoint;
// a deliberately non-ML Python must fail instead of starting another GPU job.
const assert=require('node:assert/strict'), fs=require('node:fs'), path=require('node:path');
const {chromium}=require('playwright');
const base=process.argv[2], output=path.resolve(process.argv[3]), id=process.argv[4]||'a'.repeat(32);
fs.mkdirSync(output,{recursive:true});
(async()=>{
  const browser=await chromium.launch({channel:'msedge',headless:true});
  const page=await browser.newPage({viewport:{width:1400,height:960}}), errors=[];
  page.on('pageerror',e=>errors.push(e.message));
  try {
    const before=await (await page.request.get(base+'/api/v1/jobs/'+id)).json();
    assert.equal(before.can_resume,true); assert.equal(before.resume_kind,'steps'); assert.equal(before.saved_steps,1);
    await page.goto(base+'/#/history');
    const row=page.locator('.history-entry').filter({hasText:before.prompt});
    await row.locator('.history-resume').waitFor({state:'visible'});
    assert.equal(await row.locator('button button').count(),0);
    await page.locator('[data-view="studio"]').click();
    const currentPrompt='Текущий проект сохраняется при продолжении прежней задачи';
    await page.locator('#prompt').fill(currentPrompt);
    await page.locator('[data-view="history"]').click();
    await row.locator('.history-item').click();
    await page.locator('#resume-generation').waitFor({state:'visible'});
    assert.match(await page.locator('#resume-hint').textContent(),/1 шагов/);
    await page.screenshot({path:path.join(output,'resume-before.png'),fullPage:true});
    const responsePromise=page.waitForResponse(r=>r.url().endsWith('/jobs/'+id+'/resume'));
    await page.locator('#resume-generation').click();
    const response=await responsePromise, resumed=await response.json();
    assert.equal(response.status(),202); assert.equal(resumed.id,id); assert.equal(resumed.seed,before.seed);
    assert.deepEqual(resumed.settings,before.settings); assert.equal(resumed.attempts,before.attempts+1);
    assert.equal(response.request().postData(),null);
    assert.equal(await page.locator('#prompt').inputValue(),currentPrompt);
    const failed=await poll(async()=>{
      const j=await (await page.request.get(base+'/api/v1/jobs/'+id)).json();
      return j.status==='failed'?j:null;
    },30000);
    assert.match(failed.error,/torch|ModuleNotFoundError/);
    assert.equal(failed.saved_steps,1); assert.equal(failed.can_resume,true);
    await page.locator('#resume-generation').waitFor({state:'visible',timeout:10000});
    await page.screenshot({path:path.join(output,'resume-after-failure.png'),fullPage:true});
    assert.deepEqual(errors,[]);
    fs.writeFileSync(path.join(output,'report.json'),JSON.stringify({httpResume:202,id,originalSeed:before.seed,
      savedSteps:1,projectPreserved:true,workerFailureExpected:true,errors},null,2));
    console.log('Browser resume: real API202, same job/settings/seed, genuine step metadata, non-ML failure retry, preserved project PASS');
  } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
async function poll(fn,timeout){const end=Date.now()+timeout; while(Date.now()<end){const value=await fn();if(value)return value;await new Promise(r=>setTimeout(r,200));}throw Error('Job polling timeout');}
