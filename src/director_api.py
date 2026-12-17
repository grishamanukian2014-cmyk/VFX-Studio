"""Director/world HTTP routes over the existing generation application."""
import asyncio
from pathlib import Path
from typing import Literal
import uuid

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field

ID = r'^[0-9a-f]{32}$'


class ProjectDocument(BaseModel):
    model_config = ConfigDict(extra='forbid')
    document: dict


class RevisionDocument(ProjectDocument):
    parent_revision: str = Field(pattern=ID)


class PlanRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    revision_id: str = Field(pattern=ID)
    shot_id: str = Field(pattern=ID)
    planner: Literal['manual','ollama'] = 'manual'
    model: str | None = Field(default=None,max_length=256)
    settings: dict = Field(default_factory=dict,max_length=20)


class ContourRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    camera_id: str = Field(pattern=ID)
    frame: int = Field(strict=True)
    contour_ids: list[str] | None = Field(default=None,max_length=1024)
    line_width: int = Field(default=1,ge=1,le=9,strict=True)


class ContourExport(ContourRequest):
    end_frame: int = Field(strict=True)


def register_director_routes(app, *, config):
    from world import RevisionConflict
    from orchestration import PlanValidationError, PlannerUnavailable, ToolRegistry
    from orchestration.service import CoordinatorBusy
    router = APIRouter(prefix='/api/v1')

    @app.exception_handler(RevisionConflict)
    async def revision_conflict(request,exc):
        return JSONResponse({'detail':str(exc),'current_revision':exc.current_revision},status_code=409)

    @app.exception_handler(CoordinatorBusy)
    async def coordinator_busy(request,exc):
        return JSONResponse({'detail':str(exc),'code':'coordinator_busy'},status_code=409)

    @app.exception_handler(PlanValidationError)
    async def invalid_plan(request,exc):
        return JSONResponse(exc.as_dict(),status_code=400)

    @app.exception_handler(PlannerUnavailable)
    async def unavailable(request,exc):
        return JSONResponse({'detail':str(exc),'code':exc.code,
            'release_required':getattr(exc,'requires_release',False)},status_code=503)

    @router.get('/director/status')
    async def status():
        return await app.state.director.status()

    @router.post('/director/release')
    async def release():
        return await app.state.director.release()

    @router.get('/director/materials')
    async def materials():
        return [{k:v for k,v in item.items() if k!='path'} for item in app.state.assets.items.values()]

    @router.get('/director/tools')
    async def tools():
        from orchestration.preparation import preparation_catalog
        return preparation_catalog()

    @router.get('/projects')
    async def projects():
        return await asyncio.to_thread(app.state.world.list_projects)

    @router.post('/projects',status_code=201)
    async def create_project(request:ProjectDocument):
        return await asyncio.to_thread(app.state.world.create_project,request.document)

    @router.get('/projects/{project_id}')
    async def project(project_id:str):
        def read():
            project = app.state.world.get_project(project_id)
            return {'project':project,'revision':app.state.world.get_revision(project_id,project['head_revision'])}
        return await asyncio.to_thread(read)

    @router.get('/projects/{project_id}/revisions')
    async def history(project_id:str):
        return await asyncio.to_thread(app.state.world.history,project_id)

    @router.post('/projects/{project_id}/revisions',status_code=201)
    async def revise(project_id:str,request:RevisionDocument):
        return await asyncio.to_thread(app.state.world.revise,project_id,request.parent_revision,request.document)

    @router.get('/projects/{project_id}/revisions/{revision_id}')
    async def revision(project_id:str,revision_id:str):
        return await asyncio.to_thread(app.state.world.get_revision,project_id,revision_id)

    @router.get('/projects/{project_id}/plans')
    async def plans(project_id:str):
        return await asyncio.to_thread(app.state.world.plans,project_id)

    @router.post('/projects/{project_id}/plans',status_code=201)
    async def prepare(project_id:str,request:PlanRequest):
        return await app.state.director.prepare(project_id,request.revision_id,request.shot_id,
            planner=request.planner,model=request.model,settings=request.settings)

    @router.get('/projects/{project_id}/plans/{plan_id}')
    async def plan(project_id:str,plan_id:str):
        return await asyncio.to_thread(app.state.world.get_plan,project_id,plan_id)

    @router.post('/projects/{project_id}/plans/{plan_id}/run',status_code=202)
    async def run(project_id:str,plan_id:str):
        return await app.state.director.execute(project_id,plan_id)

    @router.get('/projects/{project_id}/runs')
    async def runs(project_id:str):
        # JobService state belongs to the event-loop thread.
        return app.state.director.runs(project_id)

    def scene_for(project_id,revision_id):
        revision = app.state.world.get_revision(project_id,revision_id)
        scene = revision['document'].get('scene')
        if scene is None: raise ValueError('В этой версии проекта нет импортированной 3D-сцены.')
        return scene

    @router.post('/projects/{project_id}/revisions/{revision_id}/contours/preview')
    async def contour_preview(project_id:str,revision_id:str,request:ContourRequest):
        def render():
            from scene_geometry import render_contours
            from core.model_adapter import Frame
            from core.progressive import frame_png
            import numpy as np
            frame,metadata = render_contours(scene_for(project_id,revision_id),request.camera_id,request.frame,
                contour_ids=request.contour_ids,line_width=request.line_width)
            rgb = np.frombuffer(frame.pixels,dtype='uint8').repeat(3).tobytes()
            return frame_png(Frame(frame.width,frame.height,rgb)),metadata
        data,metadata = await asyncio.to_thread(render)
        return Response(data,media_type='image/png',headers={'Cache-Control':'no-store',
            'X-VFX-Dependency-Key':metadata['dependency_key']})

    @router.post('/projects/{project_id}/revisions/{revision_id}/contours/export',status_code=201)
    async def contour_export(project_id:str,revision_id:str,request:ContourExport):
        if request.end_frame<request.frame or request.end_frame-request.frame+1>81:
            raise ValueError('Для одного экспорта контуров выберите от 1 до 81 кадров.')
        if app.state.contour_export_lock.locked():
            raise HTTPException(409,'Уже выполняется экспорт контуров проекта.')
        from core.scene_controls import export_control
        scene = await asyncio.to_thread(scene_for,project_id,revision_id)
        return await export_control(app.state.assets,app.state.contour_export_lock,scene,
            project_id=project_id,revision_id=revision_id,**request.model_dump())

    app.include_router(router)
