"""Single-adapter ownership for a sequential, persistent inference worker.

Only model parameters survive a successful job. Adapters explicitly opt in by
implementing reset_request_state(); no request callback or conditioning tensor
is retained by the session itself. This module never imports a model runtime.
"""
import hashlib
import json


class AdapterSession:
    def __init__(self):
        self._adapter = self._identity = None
        self._loaded = self._busy = False
        self._closed = False

    @property
    def loaded(self):
        return self._adapter is not None and self._loaded

    def acquire(self, plugin, backend, options, fingerprint, workload):
        if self._closed:
            raise RuntimeError('Adapter session is closed')
        if self._busy:
            raise RuntimeError('Adapter session supports one job at a time')
        # Missing immutable-file identity deliberately disables warm retention.
        identity = None
        if isinstance(fingerprint, str) and fingerprint:
            document = {'provider': backend['provider'], 'config': backend['config'],
                        'options': options, 'fingerprint': fingerprint, 'workload': workload}
            identity = hashlib.sha256(json.dumps(document, sort_keys=True,
                separators=(',', ':'), allow_nan=False).encode()).hexdigest()
        reused = bool(identity is not None and identity == self._identity and self._loaded)
        if not reused:
            self._evict()
            self._adapter = plugin.create(backend['config'], options)
            self._identity = identity
        self._busy = True
        return self._adapter, reused

    def mark_loaded(self, adapter):
        if not self._busy or adapter is not self._adapter:
            raise RuntimeError('Adapter is not owned by the current session job')
        self._loaded = True

    def release(self, adapter, *, success):
        if not self._busy or adapter is not self._adapter:
            raise RuntimeError('Adapter is not owned by the current session job')
        self._busy = False
        reset = getattr(adapter, 'reset_request_state', None)
        reusable = bool(success and self._loaded and self._identity and callable(reset))
        errors = []
        # Detach callbacks first: even cleanup diagnostics must never be sent to
        # a finished user's job or retain its closure through the loaded model.
        actions = [lambda: adapter.set_event_callback(None)]
        clear_checkpoint = getattr(adapter, 'set_checkpoint_context', None)
        if callable(clear_checkpoint):
            actions.append(lambda: clear_checkpoint(None))
        for action in actions:
            try:
                action()
            except BaseException as error:
                errors.append(error)
        if callable(reset):
            try:
                reset()
            except BaseException as error:
                errors.append(error)
        if not reusable or errors:
            try:
                self._evict()
            except BaseException as error:
                errors.append(error)
        if errors:
            for error in errors[1:]:
                errors[0].add_note(f'Adapter session cleanup also failed: {error}')
            raise errors[0]

    def _evict(self):
        adapter, self._adapter = self._adapter, None
        self._identity, self._loaded = None, False
        if adapter is not None:
            adapter.unload()

    def close(self):
        if self._busy:
            raise RuntimeError('Cannot close an adapter session during a job')
        self._closed = True
        self._evict()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
