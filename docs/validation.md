# Validation record — 2026-09-23

Historical record. The subsequent resolution fix and real GTX 1650 inference measurements are in [the September 28 report](vram-validation.md). The EXE results below describe the earlier build, not the updated source engine.

## Passed

- 24 automated tests: neutral contracts, no implicit download, unsupported controls, mask polarity, short clips, serial queue, configuration snapshot, pending/active cancellation, real child-process termination, shutdown, restart recovery, directory locking, HTTP validation, local origin/Host guards, server token, asset path isolation, upload cleanup, original JPEG preservation and persistent assets.
- Both local merge files: complete safetensors layout; all 1331 converted names/shapes match a meta-device official transformer. No missing/unexpected/mismatched parameters. Exact evidence in `checkpoint-validation.json`.
- Installed inference packages import; tiny random VACE CPU forward succeeds. It does not use the merge weights.
- Browser UI at desktop window size 1400×960 and default narrow viewport: model state, empty prompt validation, control mode switching, settings, actual job submission, completed error handling, MP4 import with thumbnail, asset restoration after reload and removing a project input.
- An actual worker launched through the UI using the downloaded checkpoint and installed runtime. The load attempt stopped at the measured VRAM lower-bound check, before full parameter allocation. No result MP4 was produced. Error: transformer parameters alone need about 32.3 GiB; local free VRAM was about 3.2 GiB.
- PyInstaller Windows build started its native WebView2 shell, served the UI and answered health/capability requests. A worker launched from the packaged EXE reached the same VRAM check and returned a structured, readable failure with no result URL. No missing imports or DLL errors occurred on this path. The UI preview and API were tested separately from complete inference.

Tests use failing lifecycle executors in the test directory; the shipped registry contains only the real VACE/SkyReels provider. No mock video generator is exposed as a model.

## Still UNKNOWN / not certified

Full checkpoint tensor loading, sampling, output quality, peak inference memory, performance, reproducibility, FP8 numerical behavior, Linux deployment, public multi-user operation, cloud providers and cross-machine project asset migration. The application is an engineering preview, not a verified production inference release.
