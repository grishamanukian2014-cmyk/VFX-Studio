"""Explicit wrappers around existing CPU tool services; never imports arbitrary code."""
from dataclasses import dataclass


@dataclass(frozen=True)
class ToolDefinition:
    id: str
    label: str
    input_roles: tuple[str,...]
    output_role: str
    uses_ai: bool = False
    requires_gpu: bool = False


class ToolRegistry:
    def __init__(self): self._tools = {}

    def register(self, definition, execute):
        if definition.id in self._tools: raise ValueError('Duplicate tool: '+definition.id)
        if not callable(execute): raise TypeError('Tool executor must be callable')
        self._tools[definition.id] = (definition,execute)

    def describe(self):
        from dataclasses import asdict
        return [asdict(value[0]) for _,value in sorted(self._tools.items())]

    def execute(self, name, arguments):
        if name not in self._tools: raise ValueError('Unknown registered tool: '+name)
        if not isinstance(arguments,dict): raise ValueError('Tool arguments must be an object')
        return self._tools[name][1](arguments)

    @classmethod
    def for_services(cls, edges, edits):
        registry = cls()
        def canny(arguments):
            from core.edges import CannySettings
            if set(arguments)-{'source','settings'}: raise ValueError('Unknown Canny arguments')
            return edges.submit(arguments['source'],CannySettings(**arguments.get('settings',{})))
        def ffmpeg(arguments):
            from core.video_editor import EditSettings
            if set(arguments)-{'source','generation','settings'}: raise ValueError('Unknown FFmpeg arguments')
            return edits.submit(arguments.get('source'),arguments.get('generation'),EditSettings(**arguments.get('settings',{})))
        registry.register(ToolDefinition('canny.video','Canny contours',('source',),'edges'),canny)
        registry.register(ToolDefinition('ffmpeg.edit','FFmpeg video edit',('source',),'source'),ffmpeg)
        return registry
