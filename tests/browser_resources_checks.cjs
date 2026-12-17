'use strict';
// Optional actual-server UI integration. Requires Playwright, Edge and an
// isolated Studio API. Uses real resource settings storage; starts no AI jobs.
// Leaves RAM=8 GiB, CPU=35%, threads=3 for the caller's restart persistence check.
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const {chromium}=require('playwright');
const base=(process.argv[2] || 'http://127.0.0.1:7890').replace(/\/$/,'');
const output=path.resolve(process.argv[3] || '../../work/resource-validation/browser');
const endpoint=base+'/api/v1/resources';
const defaults={ram_limit_gb:0,cpu_percent:100,cpu_threads:0,turbo_enabled:false,turbo_cpu_target:95,turbo_reserve_gb:2};
const custom={...defaults,ram_limit_gb:8,cpu_percent:35,cpu_threads:3};
const turboSettings={...defaults,turbo_enabled:true};
fs.mkdirSync(output,{recursive:true});

(async()=>{
  const browser=await chromium.launch({channel:'msedge',headless:true});
  const context=await browser.newContext({viewport:{width:1400,height:960},reducedMotion:'reduce'});
  const page=await context.newPage(),errors=[],writes=[],aiJobs=[];
  page.on('pageerror',error=>errors.push(error.message));
  page.on('request',request=>{
    const url=new URL(request.url());
    if(url.pathname==='/api/v1/resources' && request.method()==='PUT') writes.push(JSON.parse(request.postData()));
    if(request.method()==='POST' && (url.pathname==='/api/v1/jobs' || /\/api\/v1\/jobs\/[^/]+\/resume$/.test(url.pathname)))
      aiJobs.push(url.pathname);
  });
  const report={api:'actual server without mocks',viewportChecks:[],system:null,checks:[],pageErrors:errors};
  async function current(){const reply=await context.request.get(endpoint);assert.equal(reply.status(),200);return reply.json();}
  async function ready(){await page.waitForFunction(()=>!document.getElementById('resources-save').disabled);}
  async function offloadReady(){await page.waitForFunction(()=>!document.getElementById('cpu_offload').disabled);}
  async function project(){return page.evaluate(()=>JSON.parse(localStorage.getItem('vfx-project')));}
  async function save(expected){
    const response=page.waitForResponse(reply=>reply.url()===endpoint && reply.request().method()==='PUT');
    await page.locator('#resources-save').click();assert.equal((await response).status(),200);
    await ready();assert.match(await page.locator('#resources-status').textContent(),/^Сохранено\./);
    assert.deepEqual(writes.at(-1),expected,'UI writes exactly the six engine policy fields');
    assert.deepEqual((await current()).settings,expected,'The actual API confirms the persisted settings');
  }
  try{
    const initial=await current();assert.deepEqual(initial.settings,defaults,'Run this check with isolated default settings');
    assert(initial.system.logical_cpus>=3);assert(initial.system.total_ram_bytes>8*1073741824);
    assert.equal(initial.system.cpu_limit_supported,true);assert.equal(initial.system.ram_limit_supported,true);
    assert.equal(initial.system.turbo_supported,true);
    report.system={logical_cpus:initial.system.logical_cpus,total_ram_bytes:initial.system.total_ram_bytes,
      cpu_limit_supported:initial.system.cpu_limit_supported,ram_limit_supported:initial.system.ram_limit_supported};
    await page.goto(base+'/#/studio');await ready();await offloadReady();
    await page.locator('#prompt').fill('Сцена остаётся в проекте после настройки ресурсов CPU и RAM');
    await page.locator('.advanced > summary').click();
    await page.locator('#negative_prompt').fill('Keep this saved negative prompt');
    const before=await project();
    assert.equal(before.settings.prompt,'Сцена остаётся в проекте после настройки ресурсов CPU и RAM');
    assert.equal(before.settings.options.cpu_offload,true,'Native model uses CPU offload by default');
    await page.locator('[data-view="settings"]').click();
    assert.equal(new URL(page.url()).hash,'#/settings');
    assert.equal(await page.locator('#cpu_offload').isChecked(),true);
    assert.equal(await page.locator('#cpu-offload-warning').isVisible(),false);
    assert.match(await page.locator('#resources-system').textContent(),new RegExp('логических ядер: '+initial.system.logical_cpus+'\\b'));
    assert.equal(await page.locator('#resource-ram').inputValue(),'0');
    assert.equal(await page.locator('#resource-cpu-number').inputValue(),'100');
    assert.equal(await page.locator('#resource-cpu-threads').inputValue(),'0');
    assert.equal(await page.locator('#resource-all-cores').isChecked(),true);
    report.checks.push('actual computer RAM and logical core count displayed');
    for(const width of [1400,900,390]){
      await page.setViewportSize({width,height:960});await page.locator('#resources').scrollIntoViewIfNeeded();
      assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'Horizontal overflow at '+width);
      await page.screenshot({path:path.join(output,'resources-'+width+'.png'),fullPage:true});
      report.viewportChecks.push(width);
    }

    const policyBeforeOffload=(await current()).settings;
    const writesBeforeOffload=writes.length, jobsBeforeOffload=aiJobs.length;
    await page.locator('#cpu_offload').uncheck();
    assert.equal(await page.locator('#cpu-offload-warning').isVisible(),true);
    const offloadOff={...before,settings:{...before.settings,options:{...before.settings.options,cpu_offload:false}}};
    assert.deepEqual(await project(),offloadOff,'Offload changes only the selected model option in the project');
    assert.match(await page.locator('#cpu-offload-warning').textContent(),/VRAM/);
    await page.locator('#model-memory-settings').scrollIntoViewIfNeeded();
    assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'Offload warning fits the narrow Parameters page');
    await page.screenshot({path:path.join(output,'settings-offload-warning-390.png'),fullPage:true});
    await page.reload();await ready();await offloadReady();
    assert.equal(new URL(page.url()).hash,'#/settings');
    assert.equal(await page.locator('#cpu_offload').isChecked(),false,'Reload restores the actual persisted offload=false option');
    assert.equal(await page.locator('#cpu-offload-warning').isVisible(),true);
    assert.deepEqual(await project(),offloadOff);
    assert.deepEqual((await current()).settings,policyBeforeOffload,'Offload does not change the global resource policy');
    assert.equal(writes.length,writesBeforeOffload,'Offload and reload do not submit a resource-policy PUT');
    assert.equal(aiJobs.length,jobsBeforeOffload,'Offload does not start or resume an AI job');
    await page.locator('#cpu_offload').check();
    assert.equal(await page.locator('#cpu-offload-warning').isVisible(),false);
    assert.deepEqual(await project(),before,'Re-enabling offload restores the original model option and hides the warning');
    assert.deepEqual((await current()).settings,policyBeforeOffload);
    assert.equal(writes.length,writesBeforeOffload);assert.equal(aiJobs.length,jobsBeforeOffload);
    report.checks.push('Parameters CPU offload defaults ON, OFF shows an inline VRAM warning and persists through reload; ON restores the project without resource PUTs or AI jobs');

    await page.locator('#resource-ram').fill('8');await page.locator('#resource-cpu-number').fill('35');
    await page.locator('#resource-all-cores').uncheck();await page.locator('#resource-cpu-threads').fill('3');
    await save(custom);assert.deepEqual(await project(),before,'Engine policy changes preserve current project settings');
    assert.equal(await page.locator('#resource-cpu-percent').inputValue(),'35');
    report.checks.push('RAM8 CPU35 threads3 real PUT persisted without changing the project');
    await page.reload();await ready();
    assert.equal(await page.locator('#resource-ram').inputValue(),'8');
    assert.equal(await page.locator('#resource-cpu-number').inputValue(),'35');
    assert.equal(await page.locator('#resource-cpu-threads').inputValue(),'3');
    assert.equal(await page.locator('#resource-all-cores').isChecked(),false);
    await page.locator('[data-view="studio"]').click();
    assert.equal(await page.locator('#prompt').inputValue(),before.settings.prompt);
    assert.equal(await page.locator('#negative_prompt').inputValue(),before.settings.negative_prompt);
    assert.deepEqual(await project(),before,'Reload restores the independent current project');
    await page.locator('[data-view="settings"]').click();
    report.checks.push('real saved resource settings and separate project survive browser reload');

    const invalid=[{...custom,cpu_percent:101},{...custom,cpu_threads:initial.system.logical_cpus+1},{...custom,ram_limit_gb:.01}];
    for(const settings of invalid){
      const reply=await context.request.put(endpoint,{data:settings});
      assert([400,422].includes(reply.status()),'Invalid real API settings must fail validation');
      assert.deepEqual((await current()).settings,custom,'Invalid API request must not overwrite the last valid settings');
    }
    report.checks.push('invalid actual API PUTs rejected without changing the last valid settings');

    await page.locator('#resource-turbo-enabled').check();
    assert.equal(await page.locator('#resource-ram').inputValue(),'0');
    assert.equal(await page.locator('#resource-cpu-number').inputValue(),'100');
    assert.equal(await page.locator('#resource-cpu-threads').inputValue(),'0');
    assert.equal(await page.locator('#resource-all-cores').isDisabled(),true);
    assert.equal(await page.locator('#resource-turbo-target').inputValue(),'95');
    assert.equal(await page.locator('#resource-turbo-reserve').inputValue(),'2');
    await save(turboSettings);assert.deepEqual(await project(),before);
    await page.reload();await ready();
    assert.equal(await page.locator('#resource-turbo-enabled').isChecked(),true);
    assert.equal(await page.locator('#resource-turbo-target').inputValue(),'95');
    assert.match(await page.locator('#resource-turbo-state').textContent(),/готов к следующей генерации/);
    for(const settings of [{...turboSettings,turbo_cpu_target:100},{...turboSettings,turbo_cpu_target:9},
      {...turboSettings,turbo_reserve_gb:.4},
      {...turboSettings,turbo_reserve_gb:initial.system.total_ram_bytes/1073741824-.125}]){
      const reply=await context.request.put(endpoint,{data:settings});
      assert([400,422].includes(reply.status()),'Invalid actual Turbo settings are rejected');
      assert.deepEqual((await current()).settings,turboSettings);
    }
    await page.locator('#resources').scrollIntoViewIfNeeded();
    await page.screenshot({path:path.join(output,'resources-turbo-390.png'),fullPage:true});
    report.checks.push('Turbo enables all cores RAM0 CPU100, saves six real API fields, survives reload and rejects invalid CPU/reserve limits');
    await page.locator('#resource-turbo-enabled').uncheck();
    await page.locator('#resource-ram').fill('8');await page.locator('#resource-cpu-number').fill('35');
    await page.locator('#resource-all-cores').uncheck();await page.locator('#resource-cpu-threads').fill('3');
    await save(custom);

    const previousWrites=writes.length;
    await page.locator('#resource-cpu-threads').fill(String(initial.system.logical_cpus+1));
    // The real submit handler is used; bypass only browser constraint validation
    // to verify the client-specific error and prove no PUT reaches the server.
    await page.locator('#resources-form').evaluate(form=>form.dispatchEvent(new Event('submit',{bubbles:true,cancelable:true})));
    await page.locator('#resources-error').waitFor({state:'visible'});
    assert.match(await page.locator('#resources-error').textContent(),/Количество потоков должно быть/);
    assert.equal(await page.locator('#resources-status').textContent(),'');
    assert.equal(writes.length,previousWrites);assert.deepEqual((await current()).settings,custom);
    await page.locator('#resource-cpu-threads').fill('3');
    report.checks.push('invalid thread count reports a client error without sending a PUT');

    await page.locator('#resource-ram').fill('0');await page.locator('#resources-all').click();
    assert.equal(await page.locator('#resource-all-cores').isChecked(),true);
    assert.equal(await page.locator('#resource-cpu-threads').inputValue(),'0');
    assert.equal(await page.locator('#resource-cpu-number').inputValue(),'100');
    await save(defaults);assert.deepEqual(await project(),before);
    report.checks.push('all core/CPU100 preset and RAM0 restore real default policy');

    await page.locator('#resource-ram').fill('8');await page.locator('#resource-cpu-number').fill('35');
    await page.locator('#resource-all-cores').uncheck();await page.locator('#resource-cpu-threads').fill('3');
    await save(custom);
    await page.screenshot({path:path.join(output,'resources-custom-390.png'),fullPage:true});
    assert.deepEqual(await project(),before);assert.deepEqual(errors,[]);assert.deepEqual(aiJobs,[]);
    report.checks.push('no inference or recovery jobs submitted');
    report.final_settings=(await current()).settings;report.ui_write_count=writes.length;
    fs.writeFileSync(path.join(output,'resources-browser-validation.json'),JSON.stringify(report,null,2));
    console.log(JSON.stringify(report,null,2));
  }finally{await context.close();await browser.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
