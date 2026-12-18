# VFX Studio

**Open-source AI video creation.**

> **ALPHA SOFTWARE:** VFX Studio is an early alpha. Bugs, errors, crashes, and incomplete features are possible. Save your work regularly. Please report reproducible issues on GitHub.

## Your desktop launcher and workspace for AI video

**Import your footage. Add your controls. Click Generate.**

VFX Studio brings prompts, source video, masks, depth, edges, references, and editing into one desktop workspace. I am building it for creators who want to work on their shots without assembling a graph of ComfyUI nodes for every project.

The goal is simple: prepare your shot, choose your settings, and start generation with one button. Model and runtime setup come first. **The native H3 integration is currently experimental: complete pretrained H3 inference has not yet been verified.**

[Download for Windows](https://github.com/grishamanukian2014-cmyk/VFX-Studio/releases/tag/v1.0.0) · [Support on Patreon](https://patreon.com/GrishaManukian) · [Report an issue](https://github.com/grishamanukian2014-cmyk/VFX-Studio/issues)

Building tools for creators, powered by open-source AI.

## Why I am building this

Hi, I am Grisha, the creator of VFX Studio. VFX stands for *visual effects*.

I want AI video tools to feel like a creative workspace. You bring the footage and the direction; the application handles the workflow around the model. Instead of connecting nodes yourself, you work with inputs, settings, a generation timeline, and an editor.

I originally started VFX Studio as a paid product. I later decided to make the desktop application free and publish its source code. I want to develop it with feedback from people who need these tools and make it easier for other developers to contribute.

This is a project in progress. I would rather explain what still needs testing than promise results I cannot demonstrate yet.

## A workspace around your video model

- **Launch and prepare:** runtime installation and model download scripts, with a disk-space check before downloading weights.
- **Bring your footage:** import video, masks, prepared depth maps, edges, and reference images.
- **Prepare controls:** create Canny edges and align dimensions to the selected backend.
- **Work in parts:** split longer inputs into bounded chunks, pass a boundary frame forward, and save completed parts for recovery.
- **Follow the render:** view completed parts, progress, and approximate time estimates.
- **Build your edit:** arrange clips on four tracks, trim, split, undo/redo, and export MP4 through FFmpeg.
- **Connect your tools:** use the Blender addon or Python API.

These are implemented application and engine features, not proof that every model/input combination produces a correct result. H3 source + mask + depth conditioning remains experimental.

The H3 adapter uses native Python inference code and does not import or require ComfyUI. VFX Studio provides an alternative interface for the workflows implemented here; it does not reproduce every ComfyUI node or extension.

## Download and setup

Get [Release 1.0.0](https://github.com/grishamanukian2014-cmyk/VFX-Studio/releases/tag/v1.0.0):

- `VFX-Studio-Portable.exe`: launch the desktop shell without installing it.
- `VFX-Studio-Setup.exe`: Windows installer with shortcuts and an uninstaller.
- `VFX-Studio-Blender.zip`: Blender addon.
- `VFX-Studio-source.zip`: source code.
- `SHA256SUMS.txt`: download checksums.

Release 1.0.0 is the first public release. The internal Windows build version is **0.10.0 preview**. Portable refers to the application shell; the inference runtime and models are separate installations. This is a local desktop release.

The desktop window requires Microsoft Edge WebView2 Runtime. Runtime preparation uses Python 3.13 with the `py -3.13` launcher and Git. Downloads require internet access; the H3 adapter requires a compatible NVIDIA CUDA GPU. The EXE starts background preparation when required files are missing. Check the Engine page for errors.

**Model weights are NOT included.** The selected pinned H3 + ControlNet files total **157,602,824,766 bytes** (about **157.6 GB**) according to recorded Hugging Face metadata. Allow additional space for the runtime and outputs. The downloader checks available space first.

Default scripts use `D:/AI`; the default setup log is `D:/AI/VFXStudio/model-setup/setup.log`. Model and Python paths are configurable through `config/desktop.json` next to the EXE. Other drive layouts also require adjusting temporary/cache paths in the scripts.

## Verification status

Checked: the built EXE starts in local HTTP mode; its interface was exercised in a browser. Real FFmpeg montage export, Canny, and selected checkpoint/recovery scenarios were tested. Native H3 classes import; a small transformer forward with random weights passed. All 144 ControlNet tensor names and shapes match the expected structure in the inspected checkpoint header.

**Still unverified:** complete pretrained H3 inference, combined conditioning quality, parity with the reference workflow, full-model RAM/VRAM requirements, complete automatic setup on a clean PC, and the native desktop window on a clean Windows installation. The installer was compiled; a clean-machine installation test has not been performed.

Small-model and header checks do not establish generation quality or sufficient hardware. See [H3 integration notes](docs/h3-integration.md).

## Help me keep building

I want to keep improving VFX Studio, but I need support to do that. Development takes time, and testing large video models requires access to powerful GPUs and money for compute.

If you like the idea and want to help me move it forward, please consider supporting me on **[Patreon](https://patreon.com/GrishaManukian)**. Support is voluntary. You do not need a subscription to use the desktop application.

You can also help by reporting reproducible bugs, suggesting improvements, contributing code, or sharing the project with other creators. Thank you to everyone helping me build it.

## Development

The interface and inference runtime use separate Python environments. From the repository root in PowerShell:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-studio.txt
.\install_h3_runtime.ps1
.\download_h3_models.ps1 -CheckOnly
.\download_h3_models.ps1
.\.venv\Scripts\python.exe studio_app.py --config config/desktop.json --port 0
```

`-CheckOnly` checks metadata and disk space without downloading weights. Without that switch, the download script downloads model files.

Architecture: desktop application → VFX Engine → Model Adapter → native model implementation. The adapter contract is in `src/core/model_adapter.py`; H3-specific code is in `src/models/minimax_h3/`. See [Desktop API documentation](docs/desktop-api.md).

Build the EXE:

```powershell
.\.venv\Scripts\python.exe -m pip install PyInstaller==6.22.3
.\build_windows.ps1 -SingleFile -Python .\.venv\Scripts\python.exe
```

After building the EXE, compile `packaging/desktop.iss` with Inno Setup 6 to produce the installer.

## Code and model terms

The source is public, but a license for the application's own code has not yet been assigned. The open-source slogan describes the project's direction; it does not replace a code license.

Models and dependencies have their own terms. Review the [MiniMax H3 model license](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE) before using its weights.
