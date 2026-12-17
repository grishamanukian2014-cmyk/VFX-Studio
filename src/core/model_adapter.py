"""Backend-neutral contracts. No torch, PIL, VACE or network dependencies."""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, Literal


class UnsupportedControl(ValueError):
    pass


@dataclass(frozen=True)
class Frame:
    width: int
    height: int
    pixels: bytes
    mode: Literal['RGB', 'L'] = 'RGB'

    def __post_init__(self):
        if self.mode not in ('RGB', 'L') or self.width <= 0 or self.height <= 0:
            raise ValueError('Invalid frame format')
        if len(self.pixels) != self.width * self.height * (3 if self.mode == 'RGB' else 1):
            raise ValueError('Frame byte length does not match dimensions')


@dataclass(frozen=True)
class Video:
    frames: tuple[Frame, ...]
    fps: float

    def __post_init__(self):
        import math
        if not self.frames or not math.isfinite(self.fps) or self.fps <= 0:
            raise ValueError('Video requires frames and a finite positive FPS')
        if any((f.width, f.height, f.mode) != (self.frames[0].width, self.frames[0].height, self.frames[0].mode) for f in self.frames):
            raise ValueError('Video frames must have consistent dimensions and format')


@dataclass(frozen=True)
class Control:
    kind: str  # Open capability identifiers allow future backends to add controls.
    video: Video


@dataclass(frozen=True)
class FrameAnchor:
    index: int
    image: Frame


@dataclass(frozen=True)
class GenerationRequest:
    prompt: str
    width: int
    height: int
    frame_count: int
    fps: float
    seed: int
    steps: int = 50
    guidance: float = 5.0
    negative_prompt: str = ''
    source: Video | None = None
    generation_mask: Video | None = None  # Canonical: white generates, black conditions.
    references: tuple[Frame, ...] = ()
    controls: tuple[Control, ...] = ()
    anchors: tuple[FrameAnchor, ...] = ()  # Desired RGB frames at temporal positions.


@dataclass(frozen=True)
class Capabilities:
    backend_id: str
    controls: frozenset[str]
    max_control_streams: int
    supports_source_with_controls: bool
    validation_status: str


@dataclass(frozen=True)
class Audio:
    sample_rate: int
    channels: int
    pcm16: bytes

    def __post_init__(self):
        if self.sample_rate not in (16000,24000,32000,44100,48000) or self.channels not in (1,2):
            raise ValueError('Unsupported audio sample rate/channels')
        if not self.pcm16 or len(self.pcm16)%(2*self.channels):
            raise ValueError('Invalid interleaved PCM16 audio')


@dataclass(frozen=True)
class GenerationResult:
    video: Video
    backend_id: str
    seed: int
    audio: Audio | None = None


ProgressCallback = Callable[[int, int], None]


class VFXModelAdapter(ABC):
    def configure_workload(self, request: GenerationRequest) -> None:
        """Optional admission hint before load; backend owns hardware decisions."""
        pass

    def set_event_callback(self, callback):
        """Optional stage/diagnostic events; no backend internals in the engine."""
        self._event_callback = callback

    def set_checkpoint_context(self, context):
        """Optional durable step recovery; adapters without it replay unfinished windows.

        Context contains directory, request_identity, chunk, seed and resume.
        Implementations own the format and validation of their saved model state.
        """
        pass

    @abstractmethod
    def capabilities(self) -> Capabilities: ...

    @abstractmethod
    def load(self) -> None: ...

    @abstractmethod
    def unload(self) -> None: ...

    @abstractmethod
    def validate(self, request: GenerationRequest) -> None: ...

    @abstractmethod
    def generate(self, request: GenerationRequest, progress: ProgressCallback | None = None) -> GenerationResult: ...

    def __enter__(self):
        self.load()
        return self

    def __exit__(self, *_):
        self.unload()
