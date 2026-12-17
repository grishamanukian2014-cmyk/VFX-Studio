"""Camera Z-pass export using an isolated scene and a fixed depth range."""
import math


def validate_depth_range(near, far):
    near, far = float(near), float(far)
    if not math.isfinite(near) or not math.isfinite(far) or near < 0 or far <= near:
        raise ValueError('Глубина: дальняя граница должна быть больше ближней; значения должны быть конечными.')
    return near, far


class DepthExport:
    """Own all temporary Blender IDs; the source scene is never edited.

    Blender 5 uses a CompositorNodeTree group on Scene. Older versions use
    the scene's embedded node_tree; only the copied scene's tree is edited.
    Shared geometry/camera IDs are read-only and retain their animations.
    """
    def __init__(self, source, layer_name, near, far):
        import bpy
        near, far = validate_depth_range(near, far)
        if source.camera is None:
            raise ValueError('Экспорт глубины требует активную камеру сцены.')
        self.scene, self.group = None, None
        try:
            scene = self.scene = source.copy()
            scene.name = '__VFX_Depth_Export__'
            if scene.render.engine == 'BLENDER_WORKBENCH':
                scene.render.engine = 'BLENDER_EEVEE_NEXT' if bpy.app.version >= (4, 2, 0) else 'BLENDER_EEVEE'
            # Native H.264 needs even dimensions; preserve the effective size
            # and isolate rounding from the original scene's render settings.
            scale = source.render.resolution_percentage / 100
            scene.render.resolution_x = max(2, round(source.render.resolution_x * scale / 2) * 2)
            scene.render.resolution_y = max(2, round(source.render.resolution_y * scale / 2) * 2)
            scene.render.resolution_percentage = 100
            scene.render.use_compositing = True
            scene.render.use_sequencer = False
            scene.render.use_border = False
            scene.render.film_transparent = False
            scene.view_settings.view_transform = 'Raw'
            # A user's file-saving override can otherwise apply AgX/sRGB
            # despite the scene's Raw view and distort the numeric Z map.
            if hasattr(scene.render.image_settings, 'color_management'):
                scene.render.image_settings.color_management = 'FOLLOW_SCENE'
            try: scene.view_settings.look = 'None'
            except TypeError: pass
            scene.view_settings.exposure, scene.view_settings.gamma = 0, 1
            scene.view_settings.use_curve_mapping = False
            if hasattr(scene.render, 'dither_intensity'): scene.render.dither_intensity = 0
            layer = scene.view_layers.get(layer_name) or scene.view_layers[0]
            for item in scene.view_layers: item.use = item == layer
            layer.use_pass_z = True
            if hasattr(scene, 'compositing_node_group'):
                tree = self.group = bpy.data.node_groups.new('__VFX_Depth_Compositor__', 'CompositorNodeTree')
                tree.interface.new_socket(name='Image', in_out='OUTPUT', socket_type='NodeSocketColor')
                scene.compositing_node_group = tree
                output = tree.nodes.new('NodeGroupOutput')
            else:
                scene.use_nodes = True
                tree = scene.node_tree
                if tree == source.node_tree:
                    raise RuntimeError('Blender не изолировал compositor исходной сцены.')
                tree.nodes.clear()
                output = tree.nodes.new('CompositorNodeComposite')
            render = tree.nodes.new('CompositorNodeRLayers')
            render.scene, render.layer = scene, layer.name
            # Clamp((far - Z)/(far - near), 0, 1). Background Z is huge and
            # consequently black. Zero/negative invalid Z is explicitly black.
            math_type = 'ShaderNodeMath' if bpy.app.version >= (5, 0, 0) else 'CompositorNodeMath'
            subtract = tree.nodes.new(math_type)
            subtract.operation = 'SUBTRACT'
            subtract.inputs[0].default_value = far
            tree.links.new(render.outputs['Depth'], subtract.inputs[1])
            divide = tree.nodes.new(math_type)
            divide.operation, divide.use_clamp = 'DIVIDE', True
            divide.inputs[1].default_value = far - near
            tree.links.new(subtract.outputs[0], divide.inputs[0])
            valid = tree.nodes.new(math_type)
            valid.operation = 'GREATER_THAN'
            valid.inputs[1].default_value = 0
            tree.links.new(render.outputs['Depth'], valid.inputs[0])
            multiply = tree.nodes.new(math_type)
            multiply.operation = 'MULTIPLY'
            tree.links.new(divide.outputs[0], multiply.inputs[0])
            tree.links.new(valid.outputs[0], multiply.inputs[1])
            tree.links.new(multiply.outputs[0], output.inputs['Image'])
        except Exception:
            self.close()
            raise

    def close(self):
        import bpy
        if self.scene is not None:
            scene, self.scene = self.scene, None
            bpy.data.scenes.remove(scene)
        if self.group is not None:
            group, self.group = self.group, None
            if group.users == 0: bpy.data.node_groups.remove(group)
