"""Analytic rigid-scene checks; no GPU, learned model or inferred camera."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from scene_geometry import (validate_manifest,mesh_revision,scene_key,project_points,render_contours)

MESH,OBJ,CAMERA,CURVE = [f'{i:032x}' for i in range(1,5)]
I = [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]
P = [[1,0,0,0],[0,1,0,0],[0,0,-11/9,-20/9],[0,0,-1,0]]


def fixture():
    vertices = [[-2,-2,-4],[2,-2,-4],[0,2,-4]]
    triangles = [[0,1,2]]
    return dict(version=1,units='meters',coordinate_system='blender_z_up',
        matrix_convention='row_major_column_vector',clip_space='opengl',fps_num=24,fps_den=1,
        frame_start=1,frame_end=3,
        meshes=[dict(id=MESH,vertices=vertices,triangles=triangles)],
        objects=[dict(id=OBJ,name='moving object',mesh_id=MESH,transform=deepcopy(I))],
        cameras=[dict(id=CAMERA,name='camera',width=64,height=64,view=deepcopy(I),projection=deepcopy(P))],
        contours=[dict(id=CURVE,object_id=OBJ,mesh_revision=mesh_revision(vertices,triangles),
                       points=[[-.5,0,-4],[.5,0,-4]],closed=False)])


class SceneGeometryTests(unittest.TestCase):
    def test_normalization_does_not_mutate_and_ids_survive_names(self):
        source = fixture(); original = deepcopy(source)
        normalized = validate_manifest(source)
        self.assertEqual(source,original)
        self.assertEqual(normalized['meshes'][0]['revision'],source['contours'][0]['mesh_revision'])
        normalized['objects'][0]['name']='renamed'
        self.assertEqual(normalized['objects'][0]['id'],OBJ)
        normalized['meshes'][0]['vertices'][0][0]=-99
        self.assertEqual(source,original)

    def test_perspective_projection_and_clip_semantics(self):
        points = project_points(fixture(),OBJ,CAMERA,1,[[0,0,-4],[1,0,-4],[0,0,1],[0,0,-.5],[100,0,-4]])
        self.assertEqual((points[0]['x'],points[0]['y']),(32,32))
        self.assertAlmostEqual(points[0]['depth'],5/6)
        self.assertEqual(points[1]['x'],40)
        self.assertTrue(points[0]['in_frame'])
        self.assertIsNone(points[2]['x']); self.assertFalse(points[2]['in_frame'])
        self.assertFalse(points[3]['in_frame']); self.assertFalse(points[4]['in_frame'])

    def test_exact_sampled_motion_and_camera_no_interpolation(self):
        scene=fixture(); obj=scene['objects'][0]
        del obj['transform']
        moved=deepcopy(I); moved[0][3]=1
        obj['transforms']=[dict(frame=1,matrix=I),dict(frame=3,matrix=moved)]
        self.assertEqual(project_points(scene,OBJ,CAMERA,1,[[0,0,-4]])[0]['x'],32)
        self.assertEqual(project_points(scene,OBJ,CAMERA,3,[[0,0,-4]])[0]['x'],40)
        with self.assertRaisesRegex(ValueError,'No exact object transform'): project_points(scene,OBJ,CAMERA,2,[[0,0,-4]])
        with self.assertRaises(ValueError): project_points(scene,OBJ,CAMERA,4,[[0,0,-4]])
        obj['transform']=I
        with self.assertRaisesRegex(ValueError,'one static'): validate_manifest(scene)

    def test_real_curve_raster_moves_with_object_and_has_provenance(self):
        scene=fixture()
        image,meta=render_contours(scene,CAMERA,1)
        self.assertEqual((image.width,image.height,image.mode),(64,64,'L'))
        self.assertGreater(sum(image.pixels),0)
        scene['objects'][0]['transform'][0][3]=1
        moved,changed=render_contours(scene,CAMERA,1)
        xs=lambda frame:[i%frame.width for i,b in enumerate(frame.pixels) if b]
        self.assertAlmostEqual(sum(xs(moved))/len(xs(moved))-sum(xs(image))/len(xs(image)),8,delta=.6)
        self.assertNotEqual(changed['dependency_key'],meta['dependency_key'])
        self.assertEqual(meta['contour_ids'],[CURVE]); self.assertTrue(meta['occlusion'])
        self.assertEqual(meta['scene_key'],scene_key(validate_manifest(fixture())))

    def test_foreground_mesh_occludes_curve_and_removed_mesh_restores_it(self):
        scene=fixture()
        base,_=render_contours(scene,CAMERA,1)
        front_mesh,front_obj=[f'{i:032x}' for i in (5,6)]
        scene['meshes'].append(dict(id=front_mesh,vertices=[[-2,-2,-2],[2,-2,-2],[0,2,-2]],triangles=[[0,1,2]]))
        scene['objects'].append(dict(id=front_obj,mesh_id=front_mesh,transform=I))
        hidden,_=render_contours(scene,CAMERA,1)
        self.assertGreater(sum(base.pixels),0)
        self.assertEqual(sum(hidden.pixels),0)
        scene['objects'].pop(); scene['meshes'].pop()
        restored,_=render_contours(scene,CAMERA,1)
        self.assertEqual(restored.pixels,base.pixels)

    def test_homogeneous_line_and_triangle_clipping_are_finite(self):
        scene=fixture()
        # Curve crosses the near plane; the triangle also intersects it.
        scene['contours'][0]['points']=[[-.3,0,-.5],[.3,0,-4]]
        scene['meshes'][0]['vertices'][0][2]=-.5
        scene['contours'][0]['mesh_revision']=mesh_revision(scene['meshes'][0]['vertices'],scene['meshes'][0]['triangles'])
        image,meta=render_contours(scene,CAMERA,1)
        self.assertEqual(len(image.pixels),4096)
        self.assertGreater(meta['raster_work'],0)

    def test_stale_binding_mesh_revision_and_bad_references_rejected(self):
        scene=fixture(); scene['meshes'][0]['vertices'][0][0]-=1
        with self.assertRaisesRegex(ValueError,'stale'): validate_manifest(scene)
        scene=fixture(); scene['meshes'][0]['revision']='0'*64
        with self.assertRaisesRegex(ValueError,'does not match'): validate_manifest(scene)
        scene=fixture(); scene['contours'][0]['object_id']='f'*32
        with self.assertRaisesRegex(ValueError,'unknown object'): validate_manifest(scene)
        scene=fixture(); scene['objects'][0]['mesh_id']='f'*32
        with self.assertRaisesRegex(ValueError,'unknown mesh'): validate_manifest(scene)

    def test_invalid_numeric_data_and_ambiguous_camera_rejected(self):
        for value in (float('nan'),float('inf'),True,10**1000):
            scene=fixture(); scene['objects'][0]['transform'][0][0]=value
            with self.subTest(value=str(value)[:20]),self.assertRaises(ValueError): validate_manifest(scene)
        scene=fixture(); scene['cameras'][0]['projection']=[[0]*4 for _ in range(4)]
        with self.assertRaisesRegex(ValueError,'singular'): validate_manifest(scene)
        scene=fixture(); scene['cameras'][0]['samples']=[dict(frame=1,view=I,projection=P)]
        with self.assertRaisesRegex(ValueError,'mix'): validate_manifest(scene)

    def test_render_budgets_and_disabled_contours(self):
        scene=fixture()
        image,meta=render_contours(scene,CAMERA,1,contour_ids=[])
        self.assertFalse(any(image.pixels))
        self.assertEqual(meta['raster_work'],0)
        for bad in (True,{},[{}],['not-found']):
            with self.subTest(bad=bad),self.assertRaises(ValueError): render_contours(scene,CAMERA,1,contour_ids=bad)
        with self.assertRaisesRegex(ValueError,'work budget'): render_contours(scene,CAMERA,1,max_work=1)
        scene['cameras'][0]['width']=2048
        with self.assertRaisesRegex(ValueError,'at most 1024'): render_contours(scene,CAMERA,1)

    def test_selected_camera_and_frame_dependency_only(self):
        scene=fixture()
        _,before=render_contours(scene,CAMERA,1)
        other=deepcopy(scene['cameras'][0]); other['id']='a'*32; other['name']='unused'
        scene['cameras'].append(other)
        _,after=render_contours(scene,CAMERA,1)
        self.assertEqual(before['dependency_key'],after['dependency_key'])
        self.assertNotEqual(before['scene_key'],after['scene_key'])
        scene['cameras'][0]['view'][0][3]=.2
        _,changed=render_contours(scene,CAMERA,1)
        self.assertNotEqual(before['dependency_key'],changed['dependency_key'])


if __name__=='__main__': unittest.main()
