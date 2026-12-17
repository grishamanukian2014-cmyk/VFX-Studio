"""Direct Blender export and bounded live preview for VFX Studio AI."""
# bpy registration evaluates annotations; do not use future annotations here.
bl_info = {
    'name': 'VFX Studio', 'author': 'Viesta', 'version': (0, 4, 0),
    'blender': (3, 6, 0), 'location': 'Output Properties / 3D View > Sidebar > VFX Studio',
    'description': 'Live preview and direct animation/reference export to VFX Studio AI', 'category': 'Render',
}

from pathlib import Path
import queue
import tempfile
import time
import uuid
import webbrowser

import bpy
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty
from bpy.types import Operator, Panel, PropertyGroup

from .live import PreviewBridge
from .protocol import VFXStudioError, get_json, download_result
from .depth import DepthExport
from .tracking import save_tracking, tracking_document

_bridge = None
_bridge_scene = None
_live_enabled = False
_live_window = None
_draw_handler = None
_offscreen = None
_capturing = False
_last_capture = 0.0
_render_job = None
_uploading = False


def _settings(context): return context.scene.vfx_studio_ai
def _api_url(settings): return settings.api_url.strip().rstrip('/')
def _safe_name(value): return ''.join(ch if ch.isalnum() or ch in '._-' else '_' for ch in value).strip('_') or 'blender'


def _export_folder(settings):
    folder = Path(bpy.path.abspath(settings.export_directory)) if settings.export_directory else Path(tempfile.gettempdir()) / 'VFXStudioAI' / 'blender'
    # Blender treats render.filepath specially; resolve ordinary relative
    # paths before passing them to the renderer so file discovery agrees.
    folder = folder.expanduser().resolve()
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _destination(settings, scene, extension):
    return _export_folder(settings) / f'{_safe_name(scene.name)}_{uuid.uuid4().hex[:12]}{extension}'


def _open_asset(settings, asset):
    ident = asset.get('id') if isinstance(asset, dict) else None
    if settings.open_after_upload and ident:
        from urllib.parse import quote
        url = f'{_api_url(settings)}/?asset={quote(ident, safe="")}'
        if settings.prompt.strip(): url += '&prompt=' + quote(settings.prompt.strip(), safe='')
        webbrowser.open(url)


def _render_output_candidates(path):
    path = Path(path)
    candidates = [path, path.with_suffix('.mp4')]
    candidates.extend(sorted(path.parent.glob(path.stem + '*.mp4'), key=lambda item: item.stat().st_mtime, reverse=True))
    return tuple(dict.fromkeys(candidate for candidate in candidates if candidate.is_file() and candidate.stat().st_size > 0))


def _save_render_settings(scene):
    render = scene.render
    values = {name: getattr(render, name) for name in ('filepath', 'resolution_percentage', 'use_file_extension')}
    values.update(file_format=render.image_settings.file_format, color_depth=render.image_settings.color_depth,
                  color_mode=render.image_settings.color_mode, frame_start=scene.frame_start, frame_end=scene.frame_end,
                  frame_step=scene.frame_step, frame=scene.frame_current)
    if hasattr(render.image_settings, 'media_type'): values['media_type'] = render.image_settings.media_type
    for name in ('format', 'codec', 'constant_rate_factor', 'audio_codec', 'audio_bitrate', 'audio_mixrate', 'audio_channels'):
        if hasattr(render.ffmpeg, name): values['ffmpeg_' + name] = getattr(render.ffmpeg, name)
    return values


def _restore_render_settings(scene, values):
    render = scene.render
    for name in ('filepath', 'resolution_percentage', 'use_file_extension'): setattr(render, name, values[name])
    _set_image_format(render.image_settings, values['file_format'], values.get('media_type'))
    render.image_settings.color_mode = values['color_mode']
    render.image_settings.color_depth = values['color_depth']
    scene.frame_start, scene.frame_end, scene.frame_step = values['frame_start'], values['frame_end'], values['frame_step']
    for name in ('format', 'codec', 'constant_rate_factor', 'audio_codec', 'audio_bitrate', 'audio_mixrate', 'audio_channels'):
        if 'ffmpeg_' + name in values:
            try: setattr(render.ffmpeg, name, values['ffmpeg_' + name])
            except (AttributeError, TypeError, ValueError): pass
    scene.frame_set(values['frame'])


def _set_image_format(settings, file_format, media_type=None):
    # Blender 5 introduced media_type; FFMPEG is valid only for VIDEO.
    if hasattr(settings, 'media_type'):
        settings.media_type = media_type or ('VIDEO' if file_format == 'FFMPEG' else 'IMAGE')
    settings.file_format = file_format


def _configure_video(scene, destination, first, last):
    render = scene.render
    render.filepath, render.use_file_extension = str(destination), True
    _set_image_format(render.image_settings, 'FFMPEG')
    render.image_settings.color_mode, render.image_settings.color_depth = 'RGB', '8'
    render.ffmpeg.format, render.ffmpeg.codec = 'MPEG4', 'H264'
    render.ffmpeg.constant_rate_factor = 'MEDIUM'
    render.ffmpeg.audio_codec = 'AAC'
    scene.frame_start, scene.frame_end, scene.frame_step = first, last, 1


def _render_animation(scene, destination, first, last):
    """Synchronous helper for background-mode validation."""
    original = _save_render_settings(scene)
    try:
        _configure_video(scene, destination, first, last)
        result = bpy.ops.render.render(animation=True, scene=scene.name)
        if 'CANCELLED' in result: raise VFXStudioError('Рендер отменён; видео не отправлено.')
    finally:
        _restore_render_settings(scene, original)
    files = _render_output_candidates(destination)
    if not files: raise VFXStudioError('Blender не создал MP4. Проверьте настройки рендера и FFmpeg.')
    return files[0]


def _save_current_result(scene, destination):
    result = bpy.data.images.get('Render Result')
    if result is None: raise VFXStudioError('Blender не вернул Render Result.')
    image_settings = scene.render.image_settings
    original = image_settings.file_format, image_settings.color_mode, image_settings.color_depth, getattr(image_settings, 'media_type', None)
    try:
        _set_image_format(image_settings, 'PNG')
        image_settings.color_mode, image_settings.color_depth = 'RGBA', '8'
        result.save_render(filepath=str(destination), scene=scene)
    finally:
        _set_image_format(image_settings, original[0], original[3])
        image_settings.color_mode, image_settings.color_depth = original[1], original[2]
    if not Path(destination).is_file(): raise VFXStudioError('Blender не сохранил PNG текущего кадра.')
    return Path(destination)


def _render_current_frame(scene, destination):
    status = bpy.ops.render.render(write_still=False, scene=scene.name)
    if 'CANCELLED' in status: raise VFXStudioError('Рендер отменён; кадр не отправлен.')
    return _save_current_result(scene, destination)


def _preview_size(width, height, limit):
    scale = min(1.0, limit / max(width, height))
    return max(1, round(width * scale)), max(1, round(height * scale))


def _render_preview(scene):
    """Blender 5 Render Result has no pixels; save_render/load exposes them."""
    settings = scene.vfx_studio_ai
    path = _destination(settings, scene, '_preview.png')
    image = None
    try:
        _save_current_result(scene, path)
        image = bpy.data.images.load(str(path), check_existing=False)
        width, height = image.size[:]
        target = _preview_size(width, height, min(settings.preview_size, 640))
        if target != (width, height): image.scale(*target)
        image.filepath_raw, image.file_format = str(path), 'PNG'
        image.save()
        payload = path.read_bytes()
        if len(payload) > 2 * 1024 * 1024: raise VFXStudioError('Предпросмотр рендера превышает 2 МБ.')
        return payload
    finally:
        if image is not None: bpy.data.images.remove(image)
        if path.exists(): path.unlink()


def _ensure_timer():
    if not bpy.app.timers.is_registered(_poll): bpy.app.timers.register(_poll, first_interval=0.1)


def _new_bridge(scene, status='live', first=None, last=None):
    global _bridge, _bridge_scene
    settings = scene.vfx_studio_ai
    if _bridge is not None and _bridge.alive and not _bridge.closing:
        if _bridge_scene != scene: raise VFXStudioError('Сначала остановите подключение другой сцены.')
        _bridge.state(status=status, **({'frame_start': first, 'frame_end': last} if first is not None and last is not None else {}))
        return _bridge
    _bridge_scene = scene
    _bridge = PreviewBridge(_api_url(settings), settings.api_token, scene.name,
                            scene.frame_start if first is None else first, scene.frame_end if last is None else last, status)
    _ensure_timer()
    return _bridge


def _stop_capture():
    global _live_enabled, _draw_handler, _offscreen, _live_window
    _live_enabled, _live_window = False, None
    if _draw_handler is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_draw_handler, 'WINDOW')
        _draw_handler = None
    if _offscreen is not None:
        try: _offscreen.free()
        except (ReferenceError, RuntimeError): pass
        _offscreen = None
    if _bridge_scene is not None and hasattr(_bridge_scene, 'vfx_studio_ai'):
        _bridge_scene.vfx_studio_ai.live_running = False


def _draw_preview():
    global _capturing, _offscreen, _last_capture
    if not _live_enabled or _capturing or _render_job is not None or _uploading: return
    context = bpy.context
    if context.window != _live_window or context.scene != _bridge_scene or context.region.type != 'WINDOW': return
    if context.area.type != 'VIEW_3D' or context.region_data is None: return
    if bpy.app.is_job_running('RENDER'): return
    settings = context.scene.vfx_studio_ai
    if time.monotonic() - _last_capture < settings.preview_interval: return
    _capturing = True
    try:
        import gpu
        width, height = _preview_size(context.region.width, context.region.height, settings.preview_size)
        if _offscreen is None or (_offscreen.width, _offscreen.height) != (width, height):
            if _offscreen is not None: _offscreen.free()
            _offscreen = gpu.types.GPUOffScreen(width, height)
        view_matrix, projection = context.region_data.view_matrix, context.region_data.window_matrix
        if settings.preview_view == 'CAMERA':
            camera = context.scene.camera
            if camera is None: raise VFXStudioError('В сцене нет активной камеры.')
            view_matrix = camera.matrix_world.inverted()
            projection = camera.calc_matrix_camera(context.evaluated_depsgraph_get(), x=width, y=height,
                                                   scale_x=context.scene.render.pixel_aspect_x,
                                                   scale_y=context.scene.render.pixel_aspect_y)
        with _offscreen.bind():
            _offscreen.draw_view3d(context.scene, context.view_layer, context.space_data, context.region,
                                  view_matrix, projection, do_color_management=True, draw_background=True)
            buffer = gpu.state.active_framebuffer_get().read_color(0, 0, width, height, 4, 0, 'UBYTE')
            buffer.dimensions = width * height * 4
            pixels = bytes(buffer)
        _bridge.frame(context.scene.frame_current, pixels=pixels, size=(width, height), kind='viewport')
        _last_capture = time.monotonic()
    except Exception as exc:
        settings.last_message = 'Предпросмотр остановлен: ' + str(exc)
        _stop_capture()
        if _bridge is not None: _bridge.close(status='error', message=settings.last_message)
    finally:
        _capturing = False


def _redraw():
    if _live_window is not None:
        for area in _live_window.screen.areas:
            if area.type == 'VIEW_3D': area.tag_redraw()
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type in ('VIEW_3D', 'PROPERTIES'): area.tag_redraw()


def _finish_export():
    global _render_job, _uploading
    job, _render_job = _render_job, None
    if job is None: return
    scene, settings = job['scene'], job.get('source_scene', job['scene']).vfx_studio_ai
    try:
        if job.get('cancelled'): raise VFXStudioError('Рендер отменён; материал не отправлен.')
        if job['kind'] in ('animation', 'depth', 'viewport', 'edges'):
            files = _render_output_candidates(job['destination'])
            if not files: raise VFXStudioError('Blender не создал MP4.')
            output = files[0]
        else:
            output = _save_current_result(scene, job['destination'])
        edge_settings = {'low': settings.edge_low, 'high': settings.edge_high} if job['kind'] == 'edges' else None
        _bridge.upload(output, job['role'], job['prompt'], edge_settings=edge_settings)
        _uploading = True
        settings.last_message = 'Рендер завершён. Отправка в VFX Studio…'
    except Exception as exc:
        settings.last_message = str(exc)
        if _bridge is not None: _bridge.close(status='error', message=str(exc))
        _stop_capture()
    finally:
        try: _restore_render_settings(scene, job['original'])
        finally:
            if job.get('depth_export') is not None: job['depth_export'].close()


def _poll():
    global _bridge, _uploading
    if _render_job is not None and _render_job.get('done') and not bpy.app.is_job_running('RENDER'):
        _finish_export()
    if _bridge is not None and _bridge_scene is not None:
        settings = _bridge_scene.vfx_studio_ai
        while True:
            try: kind, value = _bridge.events.get_nowait()
            except queue.Empty: break
            if kind == 'connected':
                if _live_enabled and _render_job is None and not _uploading and not _bridge.closing:
                    settings.last_message = 'Подключено к VFX Studio. Предпросмотр готов.'
            elif kind == 'status' and value == 'uploading': settings.last_message = 'Отправка материала в VFX Studio…'
            elif kind == 'asset':
                settings.last_asset_id = value.get('id', '')
                settings.last_message = 'Материал подключён в VFX Studio: ' + value.get('name', 'рендер')
                _uploading = False
                _open_asset(settings, value)
                if _live_enabled: _bridge.state(status='live', message='Живой предпросмотр Blender')
                else: _bridge.close(status=None)
            elif kind == 'error':
                settings.last_message = value
                _uploading = False
                _stop_capture()
        if not _bridge.alive:
            _bridge = None
            _uploading = False
            _stop_capture()
    _redraw()
    return 0.1 if _bridge is not None or _render_job is not None or _live_enabled else None


@persistent
def _on_render_post(scene, *_args):
    if _bridge is None or _render_job is None or scene != _render_job['scene']: return
    try:
        payload = _render_preview(scene)
        _bridge.frame(scene.frame_current, png=payload, kind='render')
        _bridge.state(status='rendering', frame=scene.frame_current, message=f'Рендер Blender: кадр {scene.frame_current}')
    except Exception as exc:
        scene.vfx_studio_ai.last_message = 'Предпросмотр кадра: ' + str(exc)


@persistent
def _on_render_complete(scene, *_args):
    if _render_job is not None and _render_job['scene'] == scene: _render_job['done'] = True


@persistent
def _on_render_cancel(scene, *_args):
    if _render_job is not None and _render_job['scene'] == scene: _render_job.update(done=True, cancelled=True)


@persistent
def _on_load_pre(*_args):
    global _bridge, _bridge_scene, _render_job, _uploading
    _stop_capture()
    if _bridge is not None: _bridge.close()
    if _render_job is not None:
        try: _restore_render_settings(_render_job['scene'], _render_job['original'])
        except (ReferenceError, RuntimeError): pass
        if _render_job.get('depth_export') is not None: _render_job['depth_export'].close()
    _bridge, _bridge_scene, _render_job, _uploading = None, None, None, False
    if bpy.app.timers.is_registered(_poll): bpy.app.timers.unregister(_poll)


class VFXStudioAISettings(PropertyGroup):
    api_url: StringProperty(name='API URL', default='http://127.0.0.1:7866')
    api_token: StringProperty(name='API token', default='', subtype='PASSWORD')
    prompt: StringProperty(name='Промпт', description='Подставляется в поле промпта после загрузки', default='')
    open_after_upload: BoolProperty(name='Открыть браузер после отправки', default=False)
    export_directory: StringProperty(name='Папка рендеров', subtype='DIR_PATH', default='')
    frame_role: EnumProperty(name='Роль кадра', items=(('reference', 'Референс', 'Внешний вид сцены'),
                             ('end_frame', 'Конечный кадр', 'Цель окончания генерации')), default='reference')
    export_mode: EnumProperty(name='Экспорт', items=(('render', 'Рендер', 'Финальный рендер сцены'), ('viewport', 'Viewport', 'Анимация активного 3D-вида'), ('edges', 'Контуры viewport', 'Canny-контуры анимации 3D-вида')), default='viewport')
    use_preview_range: BoolProperty(name='Диапазон предпросмотра таймлайна', default=False)
    edge_low: IntProperty(name='Canny нижний порог', default=100, min=0, max=255)
    edge_high: IntProperty(name='Canny верхний порог', default=200, min=0, max=255)
    frame_start: IntProperty(name='Начальный кадр', description='-1: диапазон сцены', default=-1, min=-1)
    frame_end: IntProperty(name='Конечный кадр', description='-1: диапазон сцены', default=-1, min=-1)
    preview_interval: FloatProperty(name='Интервал, с', description='Частота отправки предпросмотра', default=0.5, min=0.1, max=10.0)
    preview_size: IntProperty(name='Размер предпросмотра', description='Максимальная сторона в пикселях', default=640, min=128, max=960)
    preview_view: EnumProperty(name='Вид', items=(('VIEWPORT', 'Текущий вид', 'Текущий вид 3D View'),
                              ('CAMERA', 'Камера', 'Вид активной камеры')), default='VIEWPORT')
    depth_near: FloatProperty(name='Ближняя граница', description='Расстояние камеры: белый цвет, в единицах сцены', default=0.1, min=0.0)
    depth_far: FloatProperty(name='Дальняя граница', description='Расстояние камеры: чёрный цвет, одна шкала на все кадры', default=50.0, min=0.001)
    tracking_clip: PointerProperty(name='MovieClip', type=bpy.types.MovieClip, description='Клип с готовыми точками Blender Tracking')
    tracking_selected_only: BoolProperty(name='Только выбранные треки', default=False)
    live_running: BoolProperty(default=False, options={'SKIP_SAVE'})
    last_message: StringProperty(default='', options={'SKIP_SAVE'})
    last_asset_id: StringProperty(default='', options={'SKIP_SAVE'})


class VFX_OT_test_connection(Operator):
    bl_idname = 'vfx_studio.test_connection'
    bl_label = 'Проверить соединение'
    def execute(self, context):
        settings = _settings(context)
        try:
            if get_json(_api_url(settings), '/api/v1/health', settings.api_token).get('status') != 'ok':
                raise VFXStudioError('Сервис ответил без статуса ok.')
            settings.last_message = 'Соединение с VFX Studio установлено.'
            self.report({'INFO'}, settings.last_message)
            return {'FINISHED'}
        except Exception as exc:
            settings.last_message = str(exc)
            self.report({'ERROR'}, settings.last_message)
            return {'CANCELLED'}


class VFX_OT_live_start(Operator):
    bl_idname = 'vfx_studio.live_start'
    bl_label = 'Включить живой просмотр'
    bl_description = 'Показывать изменения 3D View или камеры в открытом VFX Studio'
    def execute(self, context):
        global _live_enabled, _live_window, _draw_handler, _last_capture
        if bpy.app.background or context.window is None:
            self.report({'ERROR'}, 'Живой просмотр требует открытого окна Blender.')
            return {'CANCELLED'}
        if not any(area.type == 'VIEW_3D' for area in context.window.screen.areas):
            self.report({'ERROR'}, 'Откройте область 3D View в этом окне Blender.')
            return {'CANCELLED'}
        try:
            _new_bridge(context.scene)
            _live_enabled, _live_window, _last_capture = True, context.window, 0.0
            context.scene.vfx_studio_ai.live_running = True
            if _draw_handler is None:
                _draw_handler = bpy.types.SpaceView3D.draw_handler_add(_draw_preview, (), 'WINDOW', 'POST_PIXEL')
            _ensure_timer()
            _redraw()
            return {'FINISHED'}
        except Exception as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}


class VFX_OT_live_stop(Operator):
    bl_idname = 'vfx_studio.live_stop'
    bl_label = 'Остановить просмотр'
    def execute(self, context):
        _stop_capture()
        if _bridge is not None and _render_job is None and not _uploading: _bridge.close()
        return {'FINISHED'}


def _start_export(operator, context, kind):
    global _render_job
    if _render_job is not None or _uploading or bpy.app.is_job_running('RENDER'):
        operator.report({'ERROR'}, 'Дождитесь окончания текущего рендера или отправки.')
        return {'CANCELLED'}
    source, settings = context.scene, _settings(context)
    scene, depth_export = source, None
    if kind == 'animation' and settings.export_mode != 'render': kind = settings.export_mode
    timeline_first = scene.frame_preview_start if settings.use_preview_range and scene.use_preview_range else scene.frame_start
    timeline_last = scene.frame_preview_end if settings.use_preview_range and scene.use_preview_range else scene.frame_end
    first = settings.frame_start if settings.frame_start != -1 else timeline_first
    last = settings.frame_end if settings.frame_end != -1 else timeline_last
    if kind == 'frame': first = last = scene.frame_current
    if last < first:
        operator.report({'ERROR'}, 'Конечный кадр должен быть не меньше начального.')
        return {'CANCELLED'}
    try:
        destination = _destination(settings, source, '.mp4' if kind in ('animation', 'depth', 'viewport', 'edges') else '.png')
        if kind == 'depth':
            depth_export = DepthExport(source, context.view_layer.name, settings.depth_near, settings.depth_far)
            scene = depth_export.scene
        _new_bridge(source, status='rendering', first=first, last=last)
        _render_job = {'scene': scene, 'original': _save_render_settings(scene), 'kind': kind, 'destination': destination,
                       'role': 'depth' if kind == 'depth' else ('edges' if kind == 'edges' else ('source' if kind in ('animation', 'viewport') else settings.frame_role)),
                       'prompt': settings.prompt.strip(), 'source_scene': source, 'depth_export': depth_export}
        if kind in ('animation', 'depth', 'viewport', 'edges'): _configure_video(scene, destination, first, last)
        settings.last_message = 'Рендер Blender… Для отмены используйте Esc в окне рендера.'
        _ensure_timer()
        if kind in ('viewport', 'edges'):
            if bpy.app.background: raise VFXStudioError('Viewport-экспорт требует открытого окна Blender с 3D-видом.')
            area = next((area for area in context.window.screen.areas if area.type == 'VIEW_3D'), None)
            if area is None: raise VFXStudioError('Откройте 3D Viewport для экспорта.')
            region = next(region for region in area.regions if region.type == 'WINDOW')
            original_frame = source.frame_current
            try:
                with context.temp_override(window=context.window, area=area, region=region):
                    status = bpy.ops.render.opengl(animation=True, view_context=True)
                _render_job['done'] = True
                if 'CANCELLED' in status: _render_job['cancelled'] = True
                _finish_export()
            finally:
                source.frame_set(original_frame)
        elif bpy.app.background:
            status = bpy.ops.render.render(animation=kind in ('animation', 'depth', 'viewport', 'edges'), scene=scene.name)
            _render_job['done'] = True
            if 'CANCELLED' in status: _render_job['cancelled'] = True
            _finish_export()
        else:
            status = bpy.ops.render.render('INVOKE_DEFAULT', animation=kind in ('animation', 'depth', 'viewport', 'edges'), scene=scene.name)
            if 'CANCELLED' in status:
                _render_job.update(done=True, cancelled=True)
                _finish_export()
        return {'FINISHED'}
    except Exception as exc:
        if _render_job is not None:
            _restore_render_settings(scene, _render_job['original'])
            _render_job = None
        if depth_export is not None: depth_export.close()
        if _bridge is not None: _bridge.close(status='error', message=str(exc))
        settings.last_message = str(exc)
        operator.report({'ERROR'}, str(exc))
        return {'CANCELLED'}


class VFX_OT_export_animation(Operator):
    bl_idname = 'vfx_studio.export_animation'
    bl_label = 'Экспортировать анимацию в VFX Studio'
    def execute(self, context): return _start_export(self, context, 'animation')


class VFX_OT_export_frame(Operator):
    bl_idname = 'vfx_studio.export_frame'
    bl_label = 'Отправить текущий кадр'
    def execute(self, context): return _start_export(self, context, 'frame')


class VFX_OT_import_result(Operator):
    bl_idname = 'vfx_studio.import_result'
    bl_label = 'Последняя генерация в таймлайн'
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        settings, scene = _settings(context), context.scene
        try:
            result = get_json(settings.api_url, '/api/v1/integrations/blender/result', settings.api_token)
            fps = scene.render.fps / scene.render.fps_base
            if abs(result['fps'] - fps) > 0.001:
                raise VFXStudioError('FPS генерации отличается от таймлайна. Согласуйте FPS перед импортом.')
            path = _destination(settings, scene, '.mp4')
            download_result(settings.api_url, result['id'], path, settings.api_token)
            editor = scene.sequence_editor_create()
            strips = editor.strips if hasattr(editor, 'strips') else editor.sequences
            channel = max((strip.channel for strip in strips), default=0) + 1
            first = settings.frame_start
            if first == -1:
                first = scene.frame_preview_start if settings.use_preview_range and scene.use_preview_range else scene.frame_start
            strips.new_movie('VFX Studio '+result['id'][:8], str(path), channel=channel, frame_start=first)
            self.report({'INFO'}, 'Генерация добавлена в Video Sequencer.')
            return {'FINISHED'}
        except Exception as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}


class VFX_OT_export_depth(Operator):
    bl_idname = 'vfx_studio.export_depth'
    bl_label = 'Экспортировать глубину в VFX Studio'
    bl_description = 'Реальный Z-pass активной камеры, белое ближе / чёрное дальше; фиксированная шкала всей анимации'
    def execute(self, context): return _start_export(self, context, 'depth')


class VFX_OT_export_tracking(Operator):
    bl_idname = 'vfx_studio.export_tracking'
    bl_label = 'Отправить точки трекинга'
    bl_description = 'Отправить готовые MovieClip tracking markers как дополнительный трекинг в VFX Studio'
    def execute(self, context):
        global _uploading
        if _render_job is not None or _uploading or bpy.app.is_job_running('RENDER'):
            self.report({'ERROR'}, 'Дождитесь окончания текущего рендера или отправки.')
            return {'CANCELLED'}
        scene, settings = context.scene, _settings(context)
        clip = settings.tracking_clip
        if clip is None and context.area is not None and context.area.type == 'CLIP_EDITOR':
            clip = context.space_data.clip
        try:
            if clip is None: raise VFXStudioError('Выберите MovieClip с готовым трекингом.')
            first = settings.frame_start if settings.frame_start != -1 else scene.frame_start
            last = settings.frame_end if settings.frame_end != -1 else scene.frame_end
            document = tracking_document(clip, first, last, selected_only=settings.tracking_selected_only,
                                         source_name=Path(bpy.path.abspath(clip.filepath)).name)
            destination = save_tracking(document, _destination(settings, scene, '_tracking.json'))
            _new_bridge(scene, status='live', first=first, last=last)
            _bridge.upload(destination, 'tracking')
            _uploading = True
            settings.last_message = f'Отправка трекинга: {len(document["tracks"])} треков…'
            _ensure_timer()
            return {'FINISHED'}
        except Exception as exc:
            settings.last_message = str(exc)
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}


class VFX_OT_open_studio(Operator):
    bl_idname = 'vfx_studio.open_studio'
    bl_label = 'Открыть VFX Studio'
    def execute(self, context):
        webbrowser.open(_api_url(_settings(context)))
        return {'FINISHED'}


def _draw_panel(layout, context):
    settings, scene = _settings(context), context.scene
    layout.prop(settings, 'api_url')
    layout.prop(settings, 'api_token')
    layout.prop(settings, 'prompt')
    row = layout.row(align=True)
    row.operator('vfx_studio.test_connection', icon='URL')
    row.operator('vfx_studio.open_studio', icon='WORLD')
    live = layout.box()
    live.label(text='Живой просмотр в VFX Studio', icon='HIDE_OFF')
    live.prop(settings, 'preview_view')
    row = live.row(align=True)
    row.prop(settings, 'preview_interval')
    row.prop(settings, 'preview_size')
    live.operator('vfx_studio.live_stop' if settings.live_running else 'vfx_studio.live_start', icon='PAUSE' if settings.live_running else 'PLAY')
    layout.separator()
    layout.label(text='Анимация → исходное видео', icon='RENDER_ANIMATION')
    row = layout.row(align=True)
    layout.prop(settings, 'export_mode')
    layout.prop(settings, 'use_preview_range')
    if settings.export_mode == 'edges':
        layout.prop(settings, 'edge_low')
        layout.prop(settings, 'edge_high')
    row.prop(settings, 'frame_start')
    row.prop(settings, 'frame_end')
    layout.label(text='-1: диапазон сцены')
    row = layout.row()
    row.enabled = _render_job is None and not _uploading
    row.operator('vfx_studio.export_animation', icon='EXPORT')
    depth = layout.box()
    depth.label(text='Глубина камеры (Z-pass)', icon='CAMERA_DATA')
    row = depth.row(align=True)
    row.prop(settings, 'depth_near')
    row.prop(settings, 'depth_far')
    depth.label(text='Белый: ближе. Чёрный: дальше / фон.')
    row = depth.row()
    row.enabled = _render_job is None and not _uploading
    row.operator('vfx_studio.export_depth', icon='EXPORT')
    tracking = layout.box()
    tracking.label(text='Точки трекинга (дополнительно)', icon='TRACKING')
    tracking.prop(settings, 'tracking_clip')
    tracking.prop(settings, 'tracking_selected_only')
    row = tracking.row()
    row.enabled = _render_job is None and not _uploading
    row.operator('vfx_studio.export_tracking', icon='EXPORT')
    layout.separator()
    layout.prop(settings, 'frame_role')
    row = layout.row()
    row.enabled = _render_job is None and not _uploading
    row.operator('vfx_studio.export_frame', icon='EXPORT')
    layout.prop(settings, 'export_directory')
    layout.prop(settings, 'open_after_upload')
    if settings.last_message: layout.box().label(text=settings.last_message, icon='INFO')
    layout.operator('vfx_studio.import_result', icon='SEQUENCE')
    layout.label(text=f'Кадры сцены: {scene.frame_start}–{scene.frame_end}', icon='TIME')


class VFX_PT_panel(Panel):
    bl_idname = 'VFX_PT_studio_ai'
    bl_label = 'VFX Studio AI'
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = 'output'
    def draw(self, context): _draw_panel(self.layout, context)


class VFX_PT_view_panel(Panel):
    bl_idname = 'VFX_PT_studio_ai_view'
    bl_label = 'VFX Studio AI'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'VFX Studio'
    def draw(self, context): _draw_panel(self.layout, context)


class VFX_PT_clip_panel(Panel):
    bl_idname = 'VFX_PT_studio_ai_clip'
    bl_label = 'VFX Studio AI'
    bl_space_type = 'CLIP_EDITOR'
    bl_region_type = 'UI'
    bl_category = 'VFX Studio'
    def draw(self, context): _draw_panel(self.layout, context)


CLASSES = (VFXStudioAISettings, VFX_OT_test_connection, VFX_OT_live_start, VFX_OT_live_stop,
           VFX_OT_export_animation, VFX_OT_export_frame, VFX_OT_export_depth, VFX_OT_export_tracking, VFX_OT_import_result,
           VFX_OT_open_studio, VFX_PT_panel, VFX_PT_view_panel, VFX_PT_clip_panel)
HANDLERS = ((bpy.app.handlers.render_post, _on_render_post), (bpy.app.handlers.render_complete, _on_render_complete),
            (bpy.app.handlers.render_cancel, _on_render_cancel), (bpy.app.handlers.load_pre, _on_load_pre))


def register():
    for cls in CLASSES: bpy.utils.register_class(cls)
    bpy.types.Scene.vfx_studio_ai = PointerProperty(type=VFXStudioAISettings)
    for collection, handler in HANDLERS:
        if handler not in collection: collection.append(handler)


def unregister():
    _on_load_pre()
    for collection, handler in HANDLERS:
        if handler in collection: collection.remove(handler)
    if hasattr(bpy.types.Scene, 'vfx_studio_ai'): del bpy.types.Scene.vfx_studio_ai
    for cls in reversed(CLASSES): bpy.utils.unregister_class(cls)


if __name__ == '__main__': register()
