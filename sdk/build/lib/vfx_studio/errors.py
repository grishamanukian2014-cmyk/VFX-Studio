"""Errors callers can handle without parsing human-readable text."""
from typing import Any


class VFXError(Exception):
    """Base class for SDK, transport, and job lifecycle errors."""


class InvalidRequest(VFXError, ValueError):
    """The client rejected invalid arguments before contacting the engine."""


class TransportError(VFXError):
    """The engine could not be reached or a stream was interrupted."""


class ProtocolError(VFXError):
    """The HTTP endpoint did not return the expected API document."""


class APIError(VFXError):
    def __init__(self, status: int, message: str, *, code: str | None = None, detail: Any = None):
        super().__init__(message)
        self.status = status
        self.status_code = status
        self.code = code or f"http_{status}"
        self.detail = detail


class AuthenticationRequired(APIError):
    """HTTP 401: a configured API token is absent or incorrect."""


class LicenseRequired(APIError):
    """HTTP 402: activate the purchased desktop edition before inference."""


class ValidationError(APIError):
    """HTTP 400/422: the engine rejected the requested settings or inputs."""


class JobFailed(VFXError):
    def __init__(self, job):
        self.job = job
        super().__init__(job.error or f"Generation {job.id} failed")


class JobCancelled(VFXError):
    def __init__(self, job):
        self.job = job
        super().__init__(f"Generation {job.id} was cancelled")


class JobTimeout(VFXError, TimeoutError):
    def __init__(self, job):
        self.job = job
        super().__init__(f"Waiting for generation {job.id} timed out; the engine job is still running")
