"""Desktop shell or independent HTTP service around the same engine."""
import os
import sys
import threading
import time
import webbrowser
import socket
from pathlib import Path

ROOT = Path(getattr(sys, '_MEIPASS', Path(__file__).parent))
sys.path.insert(0, str(ROOT / 'src'))


def main(app_factory=None):
    import argparse
    import uvicorn
    from api import create_app
    from core.configuration import EngineConfig
    from composition import create_registry
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-browser', action='store_true')
    parser.add_argument('--server', action='store_true', help='HTTP service without a desktop window')
    parser.add_argument('--browser', action='store_true', help='Open system browser instead of desktop window')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=7866)
    external = Path(sys.executable).parent/'config/desktop.json' if getattr(sys, 'frozen', False) else ROOT/'config/desktop.json'
    if not external.is_file() and (ROOT/'config/desktop.json').is_file():
        external = ROOT/'config/desktop.json'
    parser.add_argument('--config', type=Path, default=Path(os.environ.get('VFX_CONFIG', external)))
    args=parser.parse_args()
    headless = args.server or args.no_browser
    token = os.environ.get('VFX_API_TOKEN')
    if args.host not in ('127.0.0.1', 'localhost', '::1') and (not headless or not token):
        parser.error('Remote binding requires --server and VFX_API_TOKEN. Use TLS via a reverse proxy.')
    if token and not headless: parser.error('Desktop mode requires a separate configuration without VFX_API_TOKEN.')
    config = EngineConfig.read(args.config)
    if getattr(sys,'frozen',False) and not headless:
        from desktop_model_setup import start
        setup_root = Path(sys.executable).parent
        if not (setup_root/'download_models.ps1').is_file():
            setup_root = ROOT
        start(config,create_registry(),setup_root)
    app = (app_factory or create_app)(config, create_registry(), ROOT, token=token)
    # Bind once, avoiding a race between selecting a free port and server startup.
    listener = socket.socket(socket.AF_INET6 if ':' in args.host else socket.AF_INET, socket.SOCK_STREAM)
    try:
        listener.bind((args.host, args.port))
    except OSError as exc:
        parser.error(f'Cannot bind engine port: {exc}')
    listener.listen(128)
    port = listener.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host=args.host, port=port, log_level='info', proxy_headers=False))
    if headless:
        server.run(sockets=[listener])
        return
    thread = threading.Thread(target=lambda: server.run(sockets=[listener]), daemon=True)
    thread.start()
    try:
        for _ in range(300):
            if server.started: break
            if not thread.is_alive(): raise RuntimeError('Engine startup failed; inspect the application log.')
            time.sleep(.1)
        else: raise RuntimeError('Engine startup timed out')
        url = f'http://127.0.0.1:{port}'
        if args.browser:
            webbrowser.open(url)
            thread.join()
        else:
            import webview
            if os.name == 'nt':
                import ctypes
                ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID('VFXStudioAI.Desktop')
            webview.create_window('VFX Studio', url, width=1400, height=960, min_size=(850, 650))
            webview.start(gui='edgechromium' if os.name == 'nt' else None,
                          icon=str(ROOT/'web/assets/vfx-studio-ai.ico'))
    finally:
        server.should_exit = True
        thread.join(timeout=20)
        listener.close()


if __name__=='__main__':
    # Windowed builds need real streams for uvicorn and dependency diagnostics.
    if sys.stdout is None or sys.stderr is None:
        log_dir = Path(os.environ.get('VFX_APP_LOG_DIR', Path(sys.executable).parent/'logs'))
        log_dir.mkdir(parents=True, exist_ok=True)
        stream = (log_dir/'studio.log').open('a', encoding='utf-8', buffering=1)
        sys.stdout = sys.stdout or stream
        sys.stderr = sys.stderr or stream
    try: main()
    except Exception:
        import traceback
        traceback.print_exc()
        if getattr(sys, 'frozen', False) and os.name == 'nt':
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, 'Не удалось запустить VFX Studio. Подробности в logs/studio.log рядом с приложением.', 'VFX Studio', 16)
        raise
