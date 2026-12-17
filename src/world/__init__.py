"""Versioned author intent and world data; no inference or UI dependencies."""
from .store import WorldStore, RevisionConflict
from .validation import normalize_document, validate_id

__all__ = ['WorldStore', 'RevisionConflict', 'normalize_document', 'validate_id']
