# Importing desktop materials

Click anywhere in a material card or drop one file onto it. The source, mask,
depth, contours, reference and ending-frame cards use their existing upload
handlers and backend validation. Clicking an occupied card replaces that material;
the remove control remains separate. Enter or Space opens the picker when the
card is focused. The source can also be dropped onto the canvas, or selected by
clicking its empty state.

In the editor, click/drop onto the empty monitor or the source filename. Dropping
onto the monitor also replaces the source after import. Playback controls remain
normal video controls. While importing/exporting, editor file input is disabled.

Contours accepts click/drop on its source tile and source preview. Tracking
accepts JSON on its tracking filename tile and video on its video filename tile.
These inputs retain their existing validation and processing behavior.

Drop zones highlight during a file drag. Unsupported file types and multiple-file
drops are rejected before upload. Dropping elsewhere in the window does not
navigate away from the project. File-type checks in JavaScript only improve
feedback; actual file contents are still validated by the server.

Uploads of the same material are protected against duplicate submission while
in progress. Existing imported media remains available if a replacement fails.
No generation is started by clicking or dropping a file.

UI checks: `tests/browser_desktop_file_interactions.cjs` uses Playwright against
the running loopback studio and mocks upload responses; it never submits real
inference. It covers chooser/keyboard access, six material roles, nested canvas
and editor drops, invalid/multiple/misplaced drops, contours and tracking.
