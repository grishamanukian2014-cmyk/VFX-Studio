"""Scoped hook optimization for the inspected Accelerate 1.11 implementation.

Only hooks owned by the supplied model are replaced. No Accelerate global,
Torch function or installed package is monkeypatched. Unknown runtime versions
retain their standard hooks until their lifecycle has been inspected/tested.
"""
from accelerate.hooks import AlignDevicesHook, SequentialHook
from accelerate.utils import find_device, named_module_tensors, send_to_device, set_module_tensor_to_device


class ScopedAlignDevicesHook(AlignDevicesHook):
    """Accelerate 1.11 pre-forward with allocator reuse between parameters.

    All placement, tied-parameter and int8-statistic semantics below match the
    installed implementation; the sole change is clear_cache=False. Inherited
    post_forward moves parameters to meta, where Accelerate never empties CUDA's
    allocator. Inherited init_hook and detach_hook retain their normal lifecycle.
    """
    def pre_forward(self, module, *args, **kwargs):
        if self.io_same_device:
            self.input_device = find_device([args, kwargs])
        if self.offload:
            self.tied_pointers_to_remove = set()
            for name, _ in named_module_tensors(module,
                    include_buffers=self.offload_buffers,
                    recurse=self.place_submodules, remove_non_persistent=True):
                fp16_statistics = None
                value = self.weights_map[name]
                if "weight" in name and name.replace("weight", "SCB") in self.weights_map.keys():
                    import torch
                    if value.dtype == torch.int8:
                        fp16_statistics = self.weights_map[name.replace("weight", "SCB")]
                if name in self.tied_params_names and value.data_ptr() not in self.tied_params_map:
                    self.tied_params_map[value.data_ptr()] = {}
                if (value is not None and self.tied_params_map is not None and
                        value.data_ptr() in self.tied_params_map and
                        self.execution_device not in self.tied_params_map[value.data_ptr()]):
                    self.tied_pointers_to_remove.add((value.data_ptr(), self.execution_device))
                set_module_tensor_to_device(module, name, self.execution_device,
                    value=value, fp16_statistics=fp16_statistics,
                    tied_params_map=self.tied_params_map, clear_cache=False)
        return send_to_device(args, self.execution_device), send_to_device(
            kwargs, self.execution_device, skip_keys=self.skip_keys)


def optimize_offload_hooks(model):
    """Transfer initialized model-owned hook state; return replacement count.

    Accelerate's installed new_forward resolves module._hf_hook at each call.
    Replacing an initialized hook therefore needs neither another init_hook
    (which would erase original devices) nor detach_hook (which reloads weights).
    The original state objects/maps remain owned by exactly one live hook chain.
    """
    import accelerate
    if accelerate.__version__.split('.')[:2] != ['1', '11']:
        return 0
    replaced = 0

    def upgrade(hook):
        nonlocal replaced
        if type(hook) is SequentialHook:
            return SequentialHook(*(upgrade(child) for child in hook.hooks))
        if type(hook) is AlignDevicesHook and hook.offload:
            scoped = ScopedAlignDevicesHook.__new__(ScopedAlignDevicesHook)
            scoped.__dict__.update(hook.__dict__)
            replaced += 1
            return scoped
        return hook

    for module in model.modules():
        if hasattr(module, '_hf_hook'):
            module._hf_hook = upgrade(module._hf_hook)
    return replaced
