"""Real Blender control validation: blender -b -t 1 --python thisfile.

Creates isolated factory-scene fixtures and saves a tiny actual Z-pass MP4.
Optional --api-url=http://... additionally checks real bridge attachment.
Optional --addon-dir=... tests an extracted packaged add-on instead of source.
"""
import bpy
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
ADDON_DIR = Path(next((arg.split('=', 1)[1] for arg in sys.argv if arg.startswith('--addon-dir=')),
                      str(ROOT / 'blender_addon'))).resolve()
sys.path.insert(0, str(ADDON_DIR))
import vfx_studio_ai as addon
from vfx_studio_ai.depth import DepthExport
from vfx_studio_ai.tracking import tracking_document, save_tracking

folder = Path(next((arg.split('=', 1)[1] for arg in sys.argv if arg.startswith('--output-dir=')),
                   str(ROOT.parent.parent / 'work' / 'blender-controls-smoke'))).resolve()
folder.mkdir(parents=True, exist_ok=True)
api_url = next((arg.split('=', 1)[1] for arg in sys.argv if arg.startswith('--api-url=')), None)
evidence = {'blender': bpy.app.version_string, 'addon_directory': str(ADDON_DIR),
            'addon_version': list(addon.bl_info['version'])}
addon.register()
scene = bpy.context.scene
try:
    scene.render.engine = 'CYCLES'
    scene.cycles.device, scene.cycles.samples = 'CPU', 1
    scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = 96, 64, 100
    scene.render.fps, scene.frame_start, scene.frame_end = 12, 1, 3
    for obj in tuple(scene.objects): bpy.data.objects.remove(obj, do_unlink=True)
    camera_data = bpy.data.cameras.new('DepthCamera')
    camera_data.type, camera_data.ortho_scale = 'ORTHO', 6
    camera = bpy.data.objects.new('DepthCamera', camera_data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    for name, x, z in (('Near', -1.5, -3), ('Far', 1.5, -8)):
        bpy.ops.mesh.primitive_plane_add(size=2, location=(x, 0, z))
        bpy.context.object.name = name
    near_obj = bpy.data.objects['Near']
    near_obj.keyframe_insert(data_path='location', frame=1)
    near_obj.location.z = -4
    near_obj.keyframe_insert(data_path='location', frame=3)
    scene.frame_set(1)
    original_group = bpy.data.node_groups.new('UserCompositorSentinel', 'CompositorNodeTree')
    original_group.interface.new_socket(name='Image', in_out='OUTPUT', socket_type='NodeSocketColor')
    original_group.nodes.new('NodeGroupOutput')
    scene.compositing_node_group = original_group
    scene.render.image_settings.color_management = 'OVERRIDE'
    scene.render.image_settings.view_settings.view_transform = 'AgX'
    original = addon._save_render_settings(scene)
    original_pass = scene.view_layers[0].use_pass_z
    scene_count, group_count = len(bpy.data.scenes), len(bpy.data.node_groups)
    export = DepthExport(scene, bpy.context.view_layer.name, 1, 10)
    depth_scene = export.scene
    try:
        assert depth_scene.render != scene.render
        assert depth_scene.view_layers[0] != scene.view_layers[0]
        assert depth_scene.compositing_node_group != original_group
        assert depth_scene.view_settings.view_transform == 'Raw'
        assert depth_scene.render.image_settings.color_management == 'FOLLOW_SCENE'
        assert depth_scene.view_layers[0].use_pass_z
        result = addon._render_current_frame(depth_scene, folder / 'depth-first.png')
        image = bpy.data.images.load(str(result), check_existing=False)
        image.colorspace_settings.name = 'Non-Color'
        width, height = image.size[:]
        pixels = tuple(image.pixels)
        def sample(x, y):
            start = (y * width + x) * 4
            return [round(value * 255) for value in pixels[start:start + 3]]
        samples = {'near': sample(24, 32), 'far': sample(72, 32), 'background': sample(48, 2)}
        bpy.data.images.remove(image)
        assert max(samples['background']) <= 1, samples
        assert max(samples['near']) - min(samples['near']) <= 1, samples
        assert 160 <= samples['near'][0] <= 225 and 25 <= samples['far'][0] <= 90, samples
        assert samples['near'][0] > samples['far'][0] + 80, samples
        video = addon._render_animation(depth_scene, folder / 'depth.mp4', 1, 3)
        evidence['depth'] = {'path': str(video), 'samples': samples, 'near': 1, 'far': 10, 'range_fixed': True}
    finally:
        export.close()
    assert addon._save_render_settings(scene) == original
    assert scene.view_layers[0].use_pass_z == original_pass
    assert scene.compositing_node_group == original_group and len(original_group.nodes) == 1
    assert scene.render.image_settings.color_management == 'OVERRIDE'
    assert len(bpy.data.scenes) == scene_count and len(bpy.data.node_groups) == group_count
    evidence['original_scene_restored'] = True
    try: DepthExport(scene, bpy.context.view_layer.name, 10, 1)
    except ValueError: pass
    else: raise AssertionError('Invalid range accepted')
    assert len(bpy.data.scenes) == scene_count
    # Exercise the state delivered by Blender's cancel handler: no upload,
    # no retained copy or group, and source settings remain unchanged.
    cancelled = DepthExport(scene, bpy.context.view_layer.name, 1, 10)
    from types import SimpleNamespace
    closed = []
    addon._bridge = SimpleNamespace(close=lambda **values: closed.append(values))
    addon._render_job = {'scene': cancelled.scene, 'source_scene': scene, 'depth_export': cancelled,
                         'original': addon._save_render_settings(cancelled.scene), 'kind': 'depth', 'cancelled': True}
    addon._finish_export()
    addon._bridge = None
    assert closed and closed[0]['status'] == 'error'
    assert addon._render_job is None and len(bpy.data.scenes) == scene_count
    assert len(bpy.data.node_groups) == group_count and addon._save_render_settings(scene) == original
    evidence['cancel_handler_cleanup'] = True

    clip = bpy.data.movieclips.load(str(video), check_existing=False)
    clip.frame_start, clip.frame_offset = 101, 8
    obj = clip.tracking.objects[0]
    track = obj.tracks.new(name='Tracked point', frame=1)
    track.select = True
    track.offset = (.1, -.1)
    for frame, co, muted in ((1, (.25, .75), False), (2, (.5, .5), True), (3, (.75, .25), False)):
        marker = track.markers.find_frame(frame, exact=True) or track.markers.insert_frame(frame=frame)
        marker.co, marker.mute = co, muted
    other = obj.tracks.new(name='Unselected', frame=1)
    other.select = False
    document = tracking_document(clip, 101, 103, selected_only=True, source_name=video.name)
    assert document['fps'] == 12 and document['width'] == 96 and document['height'] == 64, document
    assert len(document['tracks']) == 1
    points = document['tracks'][0]['points']
    assert [p['frame'] for p in points] == [101, 103], points
    assert abs(points[0]['x'] - .35) < 1e-6 and abs(points[0]['y'] - .35) < 1e-6
    assert abs(points[1]['x'] - .85) < 1e-6 and abs(points[1]['y'] - .85) < 1e-6
    assert document['source_frame_start'] == 93
    assert abs((points[0]['frame'] - document['source_frame_start']) / document['fps'] - 8 / clip.fps) < 1e-6
    tracking_file = save_tracking(document, folder / 'tracking.json')
    evidence['tracking'] = {'path': str(tracking_file), 'fps': clip.fps, 'frames': [p['frame'] for p in points],
                            'muted_skipped': True, 'clip_offset_preserves_marker_frames': True,
                            'source_frame_start': document['source_frame_start'], 'track_offset': list(track.offset),
                            'coordinates': document['coordinates']}
    if api_url:
        settings = scene.vfx_studio_ai
        settings.api_url, settings.export_directory = api_url, str(folder)
        settings.depth_near, settings.depth_far = 1, 10
        settings.frame_start, settings.frame_end = 1, 3
        settings.open_after_upload = False
        before = addon._save_render_settings(scene)
        assert 'FINISHED' in bpy.ops.vfx_studio.export_depth()
        deadline = time.monotonic() + 20
        while addon._bridge is not None and time.monotonic() < deadline:
            addon._poll()
            time.sleep(.05)
        assert settings.last_asset_id and addon._bridge is None, settings.last_message
        depth_asset = settings.last_asset_id
        assert addon._save_render_settings(scene) == before
        settings.frame_start, settings.frame_end = 101, 103
        settings.tracking_clip, settings.tracking_selected_only = clip, True
        settings.last_asset_id = ''
        assert 'FINISHED' in bpy.ops.vfx_studio.export_tracking()
        deadline = time.monotonic() + 20
        while addon._bridge is not None and time.monotonic() < deadline:
            addon._poll()
            time.sleep(.05)
        assert settings.last_asset_id and addon._bridge is None, settings.last_message
        evidence['api'] = {'depth_asset': depth_asset, 'tracking_asset': settings.last_asset_id, 'operators': True}
    print('BLENDER_CONTROLS_OK', json.dumps(evidence, ensure_ascii=False), flush=True)
    (folder / 'validation.json').write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding='utf-8')
finally:
    addon.unregister()
    assert not hasattr(bpy.types.Scene, 'vfx_studio_ai')
