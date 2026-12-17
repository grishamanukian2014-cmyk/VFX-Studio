"""First-launch preparation for the Windows desktop distribution, never inference."""
import os
from pathlib import Path
import subprocess
import threading


def setup_commands(config,backend,root):
    """Provider-specific installers; never substitute one model for another."""
    prefix = ['powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File']
    runtime = ['-RuntimePython',str(config.python)]
    if backend['provider'] == 'minimax_h3':
        install = prefix+[str(root/'install_h3_runtime.ps1')]+runtime
        model = backend['config']
        download = prefix+[str(root/'download_h3_models.ps1'),
            '-ModelDirectory',str(model['model_dir']),
            '-ControlDirectory',str(Path(model['control_checkpoint']).parent)]+runtime
    else:
        install = prefix+[str(root/'install_runtime.ps1')]+runtime
        download = prefix+[str(root/'download_models.ps1'),
            '-CheckpointDirectory',str(Path(backend['config']['checkpoint']).parent),
            '-ComponentsDirectory',str(backend['config']['components'])]+runtime
    return install,download


def start(config, registry, root):
    if os.name != 'nt': return
    backend = config.backends[config.default_backend]
    if backend['provider'] not in ('vace_skyreels','minimax_h3'): return
    files_ready = registry.get(backend['provider']).status(backend['config']).get('available')
    if files_ready and backend['provider']=='vace_skyreels': return
    marker = config.python.parent.parent/'vfx-h3-runtime.json' if backend['provider']=='minimax_h3' else None
    from core.configuration import read_json,save_json
    from models.minimax_h3.plugin import VIDEOX_REVISION
    native_ready = bool(marker and (read_json(marker) or {}).get('revision')==VIDEOX_REVISION)
    if files_ready and native_ready: return
    root = Path(root)
    folder = config.data_dir/'model-setup'
    folder.mkdir(parents=True, exist_ok=True)
    def prepare():
        from core.directory_lock import DirectoryLock
        lock = DirectoryLock(folder)
        try:
            lock.acquire()
        except RuntimeError:
            return
        try:
            def status(phase,error=None):
                save_json(folder/'status.json',{'provider':backend['provider'],'phase':phase,'error':error})
            with (folder/'setup.log').open('a',encoding='utf-8') as log:
                install,download = setup_commands(config,backend,root)
                if not config.python.is_file() or not (config.python.parent/'huggingface-cli.exe').is_file() or (marker and not native_ready):
                    status('installing_runtime')
                    code = subprocess.call(install,stdout=log,stderr=log,
                        creationflags=subprocess.CREATE_NO_WINDOW)
                    if code:
                        status('failed','Установка среды завершилась с ошибкой. Подробности: '+str(folder/'setup.log'))
                        return
                if not config.python.is_file():
                    log.write('Configured inference Python is unavailable after runtime installation.\n')
                    status('failed','Python недоступен после установки.')
                    return
                status('downloading_models')
                code = subprocess.call(download,stdout=log,stderr=log,
                    creationflags=subprocess.CREATE_NO_WINDOW)
                status('failed' if code else 'completed',
                       'Проверьте свободное место и лог: '+str(folder/'setup.log') if code else None)
        except Exception as error:
            save_json(folder/'status.json',{'provider':backend['provider'],'phase':'failed','error':str(error)})
        finally:
            lock.release()
    threading.Thread(target=prepare,name='desktop-model-setup',daemon=True).start()
