"""Actual CPU scene projection to managed FFmpeg control video, shared by API/AI."""
import asyncio
import uuid


def render_control(store,scene,*,project_id,revision_id,camera_id,frame,end_frame,contour_ids=None,line_width=1):
    import numpy as np
    from scene_geometry import render_contours
    from .media import VideoStreamWriter
    from .model_adapter import Frame
    if not scene['frame_start']<=frame<=end_frame<=scene['frame_end'] or end_frame-frame+1>81:
        raise ValueError('Экспорт контуров должен содержать 1..81 кадров внутри диапазона 3D-сцены.')
    ident = uuid.uuid4().hex
    path = store.folder/(ident+'.mp4')
    writer = metadata = None
    try:
        try:
            for index in range(frame,end_frame+1):
                pixels,metadata = render_contours(scene,camera_id,index,contour_ids=contour_ids,line_width=line_width)
                if not metadata['contour_ids']: raise ValueError('В экспорте не выбрано ни одного 3D-контура.')
                if writer is None:
                    writer = VideoStreamWriter(path,pixels.width,pixels.height,scene['fps_num']/scene['fps_den'])
                    writer.__enter__()
                rgb = np.frombuffer(pixels.pixels,dtype='uint8').repeat(3).tobytes()
                writer.append(Frame(pixels.width,pixels.height,rgb))
        except BaseException as error:
            if writer is not None: writer.__exit__(type(error),error,error.__traceback__)
            raise
        else:
            if writer is not None: writer.__exit__(None,None,None)
        item = store.inspect(ident,path,'Объектные 3D-контуры','edges')
        item['world_origin'] = {'project_id':project_id,'scene_revision':revision_id,'camera_id':camera_id,
            'frame_start':frame,'frame_end':end_frame,'scene_key':metadata['scene_key'],'kind':'projected_3d_contours'}
        return item
    except BaseException:
        for suffix in ('.mp4','.partial.mp4','.thumb.jpg'):
            (store.folder/(ident+suffix)).unlink(missing_ok=True)
        raise


async def export_control(store,lock,scene,**params):
    if lock.locked(): raise ValueError('Уже выполняется экспорт контуров проекта.')
    async with lock:
        task = asyncio.create_task(asyncio.to_thread(render_control,store,scene,**params))
        try: item = await asyncio.shield(task)
        except asyncio.CancelledError:
            item = await task
            store.add(item)
            raise
        store.add(item)
        return {name:value for name,value in item.items() if name!='path'}
