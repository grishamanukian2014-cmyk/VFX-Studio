"""Single CPU preprocessing job; generated videos enter the existing asset store."""
import asyncio
from dataclasses import asdict
from pathlib import Path
import threading
import time
import uuid
from .configuration import read_json,save_json
from .edges import CannySettings,ProcessingCancelled,process_video


class EdgeJobs:
    def __init__(self,data_dir,assets):
        self.folder = data_dir/'edge-jobs'
        self.folder.mkdir(parents=True,exist_ok=True)
        self.assets = assets
        self.jobs = {}
        self.task = None
        self.stop = threading.Event()
        self.closing = False
        for path in self.folder.glob('*.json'):
            job = read_json(path)
            if not job or job.get('id')!=path.stem: continue
            self.jobs[job['id']] = job
            if job['status'] in ('queued','running'):
                self.update(job,status='failed',error='Обработка прервана перезапуском. Создайте контуры повторно.')
                # Only delete owned, UUID-named incomplete files, never imported video.
                if len(job['id'])==32 and all(c in '0123456789abcdef' for c in job['id']):
                    (self.assets.folder/(job['id']+'.partial.mp4')).unlink(missing_ok=True)

    def source(self,ident):
        item = self.assets.items.get(ident)
        if not item or item['role']=='reference' or 'fps' not in item:
            raise ValueError('Импортируйте исходное видео для контуров.')
        path = Path(item['path'])
        if not path.is_file(): raise ValueError('Исходное видео удалено. Импортируйте его заново.')
        return path,item

    def update(self,job,**values):
        job.update(values,updated=time.time())
        save_json(self.folder/(job['id']+'.json'),job)

    def submit(self,source_id,settings):
        if self.closing: raise ValueError('Движок останавливается.')
        if self.task and not self.task.done(): raise ValueError('Обработка контуров уже выполняется. Дождитесь её или отмените.')
        path,item = self.source(source_id)
        settings.validate()
        if settings.start>=item['duration']: raise ValueError('Начало фрагмента за пределами видео.')
        ident = uuid.uuid4().hex
        job = {'id':ident,'source_id':source_id,'settings':asdict(settings),'status':'queued',
               'progress':0,'done':0,'total':None,'error':None,'asset':None,'created':time.time()}
        self.jobs[ident] = job
        self.update(job)
        self.stop = threading.Event()
        self.task = asyncio.create_task(self.run(job,path,item,settings,self.stop))
        return dict(job)

    async def run(self,job,path,item,settings,stop):
        temporary = self.assets.folder/(job['id']+'.partial.mp4')
        output = self.assets.folder/(job['id']+'.mp4')
        loop = asyncio.get_running_loop()
        last = 0
        def report(done,total):
            nonlocal last
            now = time.monotonic()
            if now-last>.25 or done==total:
                last=now
                loop.call_soon_threadsafe(self.progress,job,done,total)
        try:
            self.update(job,status='running')
            await asyncio.to_thread(process_video,path,temporary,settings,stop,report)
            if stop.is_set(): raise ProcessingCancelled()
            output_info = await asyncio.to_thread(self.assets.inspect,job['id'],temporary,
                Path(item['name']).stem+' — Canny.mp4','edges')
            if stop.is_set(): raise ProcessingCancelled()
            temporary.replace(output)
            output_info['path'] = str(output)
            output_info['provenance'] = {'method':'opencv_canny','source_id':item['id'],'settings':asdict(settings)}
            self.assets.add(output_info)
            self.update(job,status='completed',progress=1,asset={k:v for k,v in output_info.items() if k!='path'})
        except ProcessingCancelled:
            self.update(job,status='cancelled',error=None)
        except Exception as exc:
            self.update(job,status='failed',error=str(exc))
        finally:
            if job['status']!='completed':
                self.assets.items.pop(job['id'],None)
                for suffix in ('.partial.mp4','.mp4','.thumb.jpg','.json'):
                    (self.assets.folder/(job['id']+suffix)).unlink(missing_ok=True)

    def progress(self,job,done,total):
        if job['status']=='running': self.update(job,done=done,total=total,progress=done/total)

    def cancel(self,ident):
        job = self.jobs[ident]
        if job['status'] in ('queued','running'): self.stop.set()
        return dict(job)

    async def close(self):
        self.closing = True
        self.stop.set()
        if self.task: await self.task
