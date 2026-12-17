"""Debounced CPU-only input revision monitoring for explicitly selected assets.

Only existing AssetStore IDs can be subscribed. No filesystem path supplied by
an HTTP client is watched, and a new revision never mutates an active inference.
"""
import asyncio
from copy import deepcopy
from dataclasses import dataclass
import re
import threading
import time
import uuid

from .input_dependencies import (content_key, file_fingerprint,
                                 generation_dependencies, stat_identity)


_ID = re.compile(r'^[0-9a-f]{32}$')


def _asset_roles(spec):
    inputs = spec.get('inputs', {})
    if not isinstance(inputs, dict):
        raise ValueError('Input watch requires an input object')
    references, controls = inputs.get('references', []), inputs.get('controls', {})
    if not isinstance(references, list) or not isinstance(controls, dict):
        raise ValueError('Invalid reference/control input list')
    result = [(ident, 'reference') for ident in references]
    result.extend((ident, kind) for kind, ident in controls.items())
    result.extend((inputs[role], role) for role in ('source', 'mask', 'end_frame') if inputs.get(role))
    if len(result) > 32:
        raise ValueError('At most 32 inputs can be monitored in one revision')
    if any(not isinstance(ident, str) or not _ID.fullmatch(ident) for ident, _ in result):
        raise ValueError('Input watches accept managed asset IDs only')
    return tuple(result)


@dataclass
class _AssetState:
    fingerprint: dict | None = None
    identity: tuple | None = None
    pending_identity: tuple | None = None
    pending_since: float | None = None
    last_verified: float = 0
    error: str | None = None


class InputWatcher:
    def __init__(self, assets, *, interval=1.0, debounce=.35, verify_interval=60,
                 max_sessions=16, clock=time.monotonic):
        if interval < .1 or debounce < 0 or verify_interval < interval or max_sessions < 1:
            raise ValueError('Invalid input watcher timing/capacity')
        self.assets = assets
        self.interval, self.debounce, self.verify_interval = interval, debounce, verify_interval
        self.max_sessions, self.clock = max_sessions, clock
        self._lock = threading.RLock()
        self._scan_lock = threading.Lock()
        self._sessions, self._assets = {}, {}
        self._task = None
        self._closing = False
        self._last_error = None

    def _authorized_path(self, ident, role=None):
        item = self.assets.items.get(ident)
        if item is None:
            raise KeyError(ident)
        if role is not None and item.get('role') != role:
            raise ValueError('Asset role does not match the watched input')
        # Resolve again on each read: replaced symlinks cannot escape the store.
        from pathlib import Path
        path = Path(item['path']).resolve()
        if path.parent != self.assets.folder.resolve():
            raise ValueError('Input watch cannot leave managed asset storage')
        if not path.is_file():
            raise ValueError('Watched input file is missing')
        return path

    def _validate_spec(self, spec):
        content_key(spec)  # finite JSON; no mutable caller-owned nested dictionaries
        roles = _asset_roles(spec)
        for ident, role in roles:
            self._authorized_path(ident, role)
        return deepcopy(spec), roles

    def _register(self, roles):
        for ident, _ in roles:
            self._assets.setdefault(ident, _AssetState())

    def create(self, spec, *, model_identity=None, tensor_context=None):
        spec, roles = self._validate_spec(spec)
        content_key({'model': model_identity, 'context': tensor_context})
        with self._lock:
            if len(self._sessions) >= self.max_sessions:
                raise ValueError('Input watch capacity reached; close an unused subscription')
            ident = uuid.uuid4().hex
            self._register(roles)
            self._sessions[ident] = {'id': ident, 'spec': spec, 'roles': roles,
                'model_identity': deepcopy(model_identity), 'tensor_context': deepcopy(tensor_context),
                'revision': 0, 'snapshot': None, 'changed': (), 'updated': time.time()}
        # Called via asyncio.to_thread by HTTP transport. Only the subscribed
        # assets are hashed, never every media file or large model checkpoint.
        self.scan(force=True, selected={asset for asset, _ in roles})
        return self.get(ident)

    def update(self, ident, spec, *, model_identity=None, tensor_context=None):
        spec, roles = self._validate_spec(spec)
        content_key({'model': model_identity, 'context': tensor_context})
        with self._lock:
            session = self._sessions[ident]
            self._register(roles)
            session.update(spec=spec, roles=roles, model_identity=deepcopy(model_identity),
                           tensor_context=deepcopy(tensor_context))
        self.scan(force=True, selected={asset for asset, _ in roles})
        return self.get(ident)

    def remove(self, ident):
        with self._lock:
            self._sessions.pop(ident)
            selected = {asset for session in self._sessions.values() for asset, _ in session['roles']}
            self._assets = {asset: state for asset, state in self._assets.items() if asset in selected}

    def _fingerprints(self, spec):
        inputs = spec.get('inputs', {})
        def fingerprint(ident):
            return deepcopy(self._assets[ident].fingerprint) if ident else None
        return {'source': fingerprint(inputs.get('source')), 'mask': fingerprint(inputs.get('mask')),
            'end_frame': fingerprint(inputs.get('end_frame')),
            'references': [fingerprint(ident) for ident in inputs.get('references', [])],
            'controls': {kind: fingerprint(ident) for kind, ident in inputs.get('controls', {}).items()}}

    def _refresh_sessions(self):
        with self._lock:
            for session in self._sessions.values():
                if any(self._assets[ident].fingerprint is None or self._assets[ident].error
                       for ident, _ in session['roles']):
                    continue
                snapshot = generation_dependencies(session['spec'], self._fingerprints(session['spec']),
                    model_identity=session['model_identity'], tensor_context=session['tensor_context'])
                previous = session['snapshot']
                if previous is None:
                    session.update(snapshot=snapshot, revision=1, changed=(), updated=time.time())
                else:
                    changed = snapshot.changed(previous)
                    if changed:
                        session.update(snapshot=snapshot, revision=session['revision'] + 1,
                                       changed=changed, updated=time.time())

    def scan(self, *, force=False, selected=None):
        """One bounded scan. All content hashing runs off the HTTP/GPU thread."""
        # A new subscription and periodic monitor can arrive simultaneously;
        # serializing reads avoids hashing the same large file twice in parallel.
        with self._scan_lock:
            return self._scan(force=force, selected=selected)

    def _scan(self, *, force=False, selected=None):
        with self._lock:
            records = [(ident, state) for ident, state in self._assets.items()
                       if selected is None or ident in selected]
        now = self.clock()
        for ident, state in records:
            if self._closing:
                return
            try:
                path = self._authorized_path(ident)
                identity = stat_identity(path.stat())
                if not force and state.identity is not None and identity != state.identity:
                    if state.pending_identity != identity:
                        with self._lock:
                            state.pending_identity, state.pending_since = identity, now
                        continue
                    if state.pending_since is not None and now - state.pending_since < self.debounce:
                        continue
                if (state.identity == identity and state.fingerprint is not None
                        and now - state.last_verified < self.verify_interval and not state.error):
                    with self._lock:
                        state.pending_identity = state.pending_since = None
                    continue
                fingerprint = file_fingerprint(path, should_stop=lambda: self._closing)
                after = stat_identity(path.stat())
                if identity != after:
                    raise ValueError('Input changed during revision verification')
                with self._lock:
                    state.fingerprint, state.identity = fingerprint, after
                    state.pending_identity = state.pending_since = None
                    state.last_verified, state.error = now, None
            except (OSError, ValueError, KeyError) as exc:
                with self._lock:
                    state.error = str(exc)
        self._refresh_sessions()

    def get(self, ident):
        with self._lock:
            session = self._sessions[ident]
            errors = {asset: self._assets[asset].error for asset, _ in session['roles']
                      if self._assets[asset].error}
            pending = any(self._assets[asset].pending_since is not None or
                          self._assets[asset].fingerprint is None for asset, _ in session['roles'])
            return {'id': ident, 'revision': session['revision'], 'updated': session['updated'],
                'ready': session['snapshot'] is not None and not pending and not errors,
                'pending': pending, 'changed_nodes': list(session['changed']), 'errors': errors,
                'keys': dict(session['snapshot'].keys) if session['snapshot'] is not None else {},
                'mode': 'immutable_request_revisions', 'active_inference_mutated': False,
                'interval_seconds': self.interval, 'debounce_seconds': self.debounce,
                'watcher_error': self._last_error}

    async def start(self):
        if self._task is not None:
            return
        self._closing = False
        async def monitor():
            while not self._closing:
                try:
                    await asyncio.to_thread(self.scan)
                    self._last_error = None
                except Exception as exc:
                    # A monitoring error must not kill an active AI job.
                    self._last_error = str(exc)
                await asyncio.sleep(self.interval)
        self._task = asyncio.create_task(monitor())

    async def close(self):
        self._closing = True
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
