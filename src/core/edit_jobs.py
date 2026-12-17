"""Durable single FFmpeg export with progress, cancellation and managed assets."""
import asyncio
from dataclasses import asdict
from pathlib import Path
import re
import os
import subprocess
import time
import uuid
from .configuration import read_json,save_json
from .video_editor import command,inspect_video


class EditJobs:
    def submit_timeline(self, settings):
        if self.closing: raise ValueError('Движок останавливается.')
        if self.task and not self.task.done(): raise ValueError('Дождитесь текущего экспорта.')
        settings.validate()
        ident=uuid.uuid4().hex
        job={'id':ident,'source_id':None,'generation_id':None,'name':'Монтаж',
             'settings':asdict(settings),'status':'queued','progress':0,'error':None,
             'asset':None,'created':time.time()}
        self.jobs[ident]=job
        self.update(job)
        self.active_id=ident
        self.task=asyncio.create_task(self.run(job,None,{'name':'Монтаж.mp4'},settings))
        return dict(job)

    def __init__(self,data_dir,assets,generation_jobs):
        self.folder=data_dir/'edit-jobs'; self.folder.mkdir(parents=True,exist_ok=True)
        self.assets,self.generation_jobs=assets,generation_jobs
        self.jobs={}; self.task=None; self.closing=False; self.active_id=None
        for path in self.folder.glob('*.json'):
            job=read_json(path)
            if not job or job.get('id')!=path.stem or not re.fullmatch('[a-f0-9]{32}',path.stem): continue
            self.jobs[path.stem]=job
            # A manually damaged/partially written history record must not
            # prevent the API from starting.  Only a known in-flight state
            # needs the interrupted-export recovery path below.
            if job.get('status') in ('queued','running'):
                self.update(job,status='failed',error='Экспорт прерван перезапуском. Повторите экспорт.')
                self.cleanup(job['id'])

    def source(self,source=None,generation=None):
        if bool(source)==bool(generation): raise ValueError('Выберите одно видео для редактирования.')
        if source:
            item=self.assets.items.get(source)
            if not item or 'fps' not in item: raise ValueError('Импортируйте видео для редактора.')
            path=Path(item['path']); info=dict(item)
        else:
            if self.generation_jobs is None:
                raise ValueError('Генерации недоступны в этом режиме.')
            job=self.generation_jobs.get(generation)
            if job['status']!='completed': raise ValueError('Сначала дождитесь готового видео.')
            path=self.generation_jobs.folder/generation/'result.mp4'
            info={'name':'VFX — '+generation[:8]+'.mp4','url':f'/api/v1/jobs/{generation}/result'}
            info.update(inspect_video(path))
        if not path.is_file(): raise ValueError('Исходное видео удалено. Импортируйте его заново.')
        return path,{k:v for k,v in info.items() if k!='path'}

    def update(self,job,**values):
        job.update(values,updated=time.time()); save_json(self.folder/(job['id']+'.json'),job)

    def cleanup(self,ident):
        self.assets.items.pop(ident,None)
        for suffix in ('.partial.mp4','.mp4','.thumb.jpg','.json'):
            (self.assets.folder/(ident+suffix)).unlink(missing_ok=True)

    def submit(self,source,generation,settings):
        if self.closing: raise ValueError('Движок останавливается.')
        if self.task and not self.task.done(): raise ValueError('Экспорт уже выполняется. Дождитесь его или отмените.')
        path,info=self.source(source,generation); settings.validate(info)
        ident=uuid.uuid4().hex
        job={'id':ident,'source_id':source,'generation_id':generation,'name':info['name'],
            'settings':asdict(settings),'status':'queued','progress':0,'error':None,'asset':None,'created':time.time()}
        self.jobs[ident]=job; self.update(job); self.active_id=ident
        self.task=asyncio.create_task(self.run(job,path,info,settings))
        return dict(job)

    async def run(self,job,path,info,settings):
        ident=job['id']; temporary=self.assets.folder/(ident+'.partial.mp4'); output=temporary.with_name(ident+'.mp4')
        process=None
        try:
            self.update(job,status='running')
            with (self.folder/(ident+'.log')).open('wb') as log:
                from .nle import TimelineEdit,command as timeline_command
                args = timeline_command(settings,temporary) if isinstance(settings,TimelineEdit) else command(path,temporary,settings,info)
                spawn=asyncio.create_task(asyncio.create_subprocess_exec(*args,
                    stdout=asyncio.subprocess.PIPE,stderr=log,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0))
                try: process=await asyncio.shield(spawn)
                except asyncio.CancelledError:
                    # Keep ownership if cancellation arrives while Windows starts FFmpeg.
                    process=await spawn
                    raise
                last=0
                while line:=await process.stdout.readline():
                    text=line.decode('ascii',errors='replace').strip()
                    if text.startswith('out_time_us='):
                        try: value=int(text.split('=',1)[1])/1e6/settings.duration(info)
                        except ValueError: continue
                        now=time.monotonic()
                        if now-last>.2:
                            self.update(job,progress=max(job['progress'],min(.99,value))); last=now
                code=await process.wait()
            if code:
                with (self.folder/(ident+'.log')).open('rb') as log:
                    log.seek(max(0,log.seek(0,2)-4000)); detail=log.read().decode('utf-8',errors='replace')
                raise ValueError('FFmpeg: '+(detail.strip() or f'код ошибки {code}'))
            # Small metadata check after FFmpeg closes the output; never load the movie into RAM.
            item=self.assets.inspect(ident,temporary,Path(info['name']).stem+' — монтаж.mp4','source')
            temporary.replace(output); item['path']=str(output)
            item['provenance']={'method':'ffmpeg_edit','source_id':job['source_id'],
                'generation_id':job['generation_id'],'settings':asdict(settings)}
            self.assets.add(item)
            self.update(job,status='completed',progress=1,asset={k:v for k,v in item.items() if k!='path'})
        except asyncio.CancelledError:
            self.update(job,status='cancelled',error=None)
        except Exception as exc:
            self.update(job,status='failed',error=str(exc))
        finally:
            if process is not None and process.returncode is None:
                try: process.terminate()
                except ProcessLookupError: pass
                try: await asyncio.wait_for(process.wait(),5)
                except asyncio.TimeoutError: process.kill(); await process.wait()
            if job['status']!='completed': self.cleanup(ident)

    def cancel(self,ident):
        job=self.jobs[ident]
        if job['status'] not in ('queued','running'): return dict(job)
        if job['status']=='queued':
            self.update(job,status='cancelled')
        if ident==self.active_id and self.task and not self.task.cancelling():
            self.task.cancel()
        return dict(job)

    async def close(self):
        self.closing=True
        if self.task and not self.task.done():
            self.cancel(self.active_id)
            await asyncio.gather(self.task,return_exceptions=True)
