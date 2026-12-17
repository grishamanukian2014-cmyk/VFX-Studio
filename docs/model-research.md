# VACE/SkyReels integration research

Research date: 2026-09-22; structural validation: 2026-09-23; real inference update: 2026-09-28. NOT a production quality certification.
After subsequent user authorization, both merge checkpoints and supporting components were downloaded to D:. A real FP16 smoke test now completes on GTX 1650 4 GB using streamed sequential offload; see [current memory and resolution validation](vram-validation.md). Original research and historical results below are retained with their original scope.

## Conclusion

The target is a community weight merge, not an official combined VACE/SkyReels software release. Its author provides two safetensors files and points to the Phantom merge workflow. No merge-specific Python implementation or tested dependency lock is published in that repository. The original VACE and SkyReels codebases have Python inference APIs, but they are different implementations. Their existence does not establish that this exact merge works unchanged in either one.

ComfyUI is not intrinsically required by the Wan/VACE architecture. A concrete candidate route is Diffusers `WanVACETransformer3DModel.from_single_file` plus `WanVACEPipeline`, using local original merge weights and local supporting components. The loader actually registers a Wan/VACE conversion function. End-to-end compatibility and image quality for this merge remain **UNKNOWN** until full checkpoint loading and GPU inference are tested.

The earlier VaceStudio UI, downloader and custom multiple-control transformer are experimental work and are **not** dependencies or validated evidence for this foundation.

## Sources and inspected revisions

1. [Merge repository](https://huggingface.co/Inner-Reflections/VACE_Skyreels_V3_R2V_Merge/tree/a4473e06004dbafd47ac456e5549dfadf3c748d9): README, file listing and safetensors header.
2. [Official VACE](https://github.com/ali-vilab/VACE/tree/48eb44f1c4be87cc65a98bff985a26976841e9f3): `vace/vace_wan_inference.py`, `vace/models/wan/wan_vace.py`, `vace/models/wan/modules/model.py`, `vace/configs/video_preproccess.py`, requirements.
3. [Official Wan2.1](https://github.com/Wan-Video/Wan2.1): dependency used by VACE. Wan dependency revision is not pinned in VACE's install command; no fully reproducible upstream environment is established by that command alone.
4. [Official SkyReels-V3 code](https://github.com/SkyworkAI/SkyReels-V3/tree/28c771e8456341be6a213e3d1133ed1fd19bf75d): `generate_video.py`, `skyreels_v3/pipelines/reference_to_video_pipeline.py`, requirements.
5. [Diffusers source](https://github.com/huggingface/diffusers/tree/a3e0b8ec235c27a6c17a21976daf7fd32d819d05): `src/diffusers/pipelines/wan/pipeline_wan_vace.py`, `models/transformers/transformer_wan_vace.py`, `loaders/single_file_model.py`, `loaders/single_file_utils.py`.
6. [Original VACE components](https://huggingface.co/Wan-AI/Wan2.1-VACE-14B/tree/main) and [Diffusers components](https://huggingface.co/Wan-AI/Wan2.1-VACE-14B-Diffusers/tree/main): file lists and transformer configurations. Component revision must be pinned before a reproducible inference test.

## Implementations and exact entry points

### Original VACE route

CLI: `python vace/vace_wan_inference.py --model_name vace-14B --ckpt_dir <local-directory> --src_video <video> --src_mask <mask> --src_ref_images <comma-separated-images> --prompt <text>`.

The script imports `WanVace` from `models.wan` within its `vace` script import context. This is not an installed top-level API named `vace.generate`.
Construction calls `WanVace(config=cfg, checkpoint_dir=..., device_id=..., t5_cpu=..., ...)`.
`prepare_source([...], [...], [...], frame_num, image_size, device)` decodes and prepares sources.
`generate(input_prompt, input_frames, input_masks, input_ref_images, size, frame_num, context_scale, shift, sample_solver, sampling_steps, guide_scale, n_prompt, seed, offload_model)` performs inference.

Loading: custom `T5EncoderModel`, `WanVAE`, then `VaceWanModel.from_pretrained(checkpoint_dir)`. This expects an original VACE directory, not the merge's bare Comfy-style checkpoint filename. A conversion/repackaging step would be needed and has not been validated here.

Flow: tokenize prompt → T5 embeddings → split masked video into inactive/reactive RGB streams → VAE encode → concatenate stream latents and spatial mask channels → VACE branch hints injected into Wan denoising blocks → scheduler iterations and classifier-free guidance → remove reference latent frames → VAE decode. The native method returns RGB frame tensors; the CLI encodes MP4 separately. It does not return a compositing project, depth buffer or alpha layer.

### SkyReels route is not the merged route

`generate_video.py --task_type reference_to_video` constructs `ReferenceToVideoPipeline(model_path=..., use_usp=..., offload=..., low_vram=...)` and calls `generate_video(ref_imgs, prompt, duration, seed, resolution=...)`.
Its wrapper loads `SkyReelsA2WanI2v3DModel.from_pretrained(.../transformer)`, `AutoencoderKLWan`, and its custom pipeline. It supports 1–4 reference images in the inspected implementation. This limit must not be blindly transferred to VACE references.
Video extension and talking-avatar tasks use separate pipelines/checkpoints. Their video/audio capabilities are not established capabilities of the merge.

### Candidate direct Diffusers route used in the adapter

1. Require explicitly supplied local checkpoint and local component directory.
2. Inspect local safetensors metadata, without reading tensor payloads at research time.
3. `WanVACETransformer3DModel.from_single_file(checkpoint, config=components, subfolder='transformer', local_files_only=True, torch_dtype=...)`.
4. Load local VAE and call `WanVACEPipeline.from_pretrained(components, transformer=transformer, vae=vae, local_files_only=True, torch_dtype=...)`.
5. Call `pipeline(prompt=..., video=..., mask=..., reference_images=..., height=..., width=..., num_frames=..., num_inference_steps=..., guidance_scale=..., generator=..., output_type='pil')`.
6. Return decoded frames through the engine's neutral result contract; encoding/container/audio are engine responsibilities.

These functions are present in the inspected source. This is a real inference call path, not a simulated `generate`. The implementation is **GPU-UNVALIDATED** and raises errors when files, dependencies, controls or devices are unavailable.

## Checkpoints and conversion evidence

The merge publishes `wan-14B_vace_skyreels_v3_R2V_e4m3fn_v1.safetensors` and `wan-14B_vace_skyreels_v3_R2V_fp16_v1.safetensors`.
The completed FP8 file has 17,344,681,528 bytes; FP16 has 34,679,965,944 bytes. Do not confuse repository total storage with one checkpoint's size.

The FP8 header contains 1,331 tensors, prefixed `model.diffusion_model.`. Main patch embedding: `[5120,16,1,2,2]`; VACE patch embedding: `[5120,96,1,2,2]`; 40 main blocks and 8 VACE blocks. Many tensors are F8_E4M3; patch embeddings are F32. This is not a uniformly quantized runtime.

Diffusers' `convert_wan_transformer_to_diffusers` strips this prefix and renames attention, feedforward, timestep and VACE projection keys (`before_proj`/`after_proj` to `proj_in`/`proj_out`). The standard 14B configuration uses VACE layers `[0,5,10,15,20,25,30,35]`. These observations support a conversion candidate; they do not prove tensor completeness, correct numerics or equivalence to the author's workflow.

Original VACE additionally needs `models_t5_umt5-xxl-enc-bf16.pth`, `Wan2.1_VAE.pth`, tokenizer files and configuration. The Diffusers route instead needs local `text_encoder/`, `tokenizer/`, `vae/`, `scheduler/`, `transformer/config.json`, `model_index.json`. The base transformer's weights must not silently replace the target merge. Depth extraction, pose estimation and segmentation weights are separate optional preprocessing models.

## Controls: model versus preprocessing

| Control | Actual implementation | Classification / limits for the merge |
|---|---|---|
| Text and negative prompt | T5 embeddings and classifier-free guidance | Direct VACE input; merge quality UNKNOWN |
| Video | One video conditioning stream encoded by VAE | Direct; not ordinary strength-based img2img denoising |
| Mask | Inactive/reactive stream split plus mask channels; white generates, black conditions | Direct; user black-generation mask must be inverted; preserving pixels exactly requires separate compositing |
| Reference images | VAE latents prepended in time, decoded reference prefix removed | Direct; identity fidelity and useful merge reference count UNKNOWN |
| Depth video | Rendered RGB depth map passed as the video stream | Control representation, no `depth=` inference argument |
| Depth from footage | `DepthVideoAnnotator` uses DPT/MiDaS; `DepthV2VideoAnnotator` uses Depth Anything V2 | Preprocessing by another model, separate weights |
| Edges/contours | Edge/scribble raster video through the shared video stream | No dedicated `edges=` API. Official scribble annotator uses learned `netG_A_latest.pth`; arbitrary Canny conventions and merge quality UNKNOWN |
| Camera matrices / 3D mesh / scene | No intrinsics, extrinsics, mesh or scene argument in inspected VACE forward/pipeline | Not directly supported; render depth/other control externally; metric 3D recovery not established |
| Temporal information | Ordered frames, spatiotemporal latents/attention, frame count and scheduler | Direct sequence processing; use 4n+1 frames; no arbitrary timestamp track API |
| FPS | Decoding/resampling and video export | Preprocessing/output metadata; not a separate Diffusers VACE conditioning argument |
| Optical flow | RGB flow visualization; official RAFT-based annotator | Another model plus preprocessing; shared video stream |
| Pose | Rendered skeleton; YOLOX and pose ONNX models in official annotator | Another model plus preprocessing; not raw joint coordinates |
| Grayscale | Frame conversion | Deterministic preprocessing; shared video stream |
| First/last frames, extension | Frame expansion and masks in VACE preprocessors | Composition of existing video/mask inputs, not a new camera or timeline API |
| Automatic segmentation/tracking | SAM2, GroundingDINO and other annotators | Separate models; not intrinsic mask prediction by this merge |
| Source + depth + edges simultaneously | Not separate parameters in inspected native APIs | UNKNOWN. Community nodes/custom branch summation are additional implementations, not confirmed native support; adapter rejects this request |
| Audio / alpha / EXR multilayer | No such I/O in inspected VACE path | Not supported by this adapter; separate models or engine processing required |

The list arguments in native VACE do not establish independently weighted simultaneous control streams for a single output. Diffusers explicitly limits generation to one video at a time. Do not concatenate channels, average maps or sum noise predictions and label it official multicontrol support.

## Environment requirements

| Route | Evidence | What remains unknown |
|---|---|---|
| Original VACE | README tested Python 3.10.13, CUDA 12.4, torch >=2.5.1; example torch 2.5.1 + torchvision 0.20.1 | Exact merged-checkpoint environment and Windows support |
| Original SkyReels V3 | README recommends Python 3.12+, CUDA 12.8+; requirements pin torch 2.8.0, torchvision 0.23.0, diffusers 0.34.0, transformers 4.53.2, accelerate 1.8.1, flash_attn 2.7.4.post1 | Applicability to VACE merge; these are not merge requirements |
| Proposed Diffusers adapter | Source revision pinned above; requires torch, diffusers, transformers, accelerate, safetensors, Pillow and tokenizer dependencies including sentencepiece/ftfy | Tested compatible Python/CUDA/package lock for exact merge: UNKNOWN |

Original VACE's framework list also includes tokenizers, numpy<2, OpenCV, imageio, imageio-ffmpeg, easydict, tqdm, einops, flash_attn, decord, gradio, dashscope, scikit-image, scikit-learn, pycocotools, timm, onnxruntime-gpu and BeautifulSoup4. These broad framework/annotation dependencies are not all intrinsic requirements of a minimal Diffusers adapter. The framework's diffusers>=0.31.0 bound is not proof that every such version contains the candidate APIs. The current deliverable includes an explicit installer; imports never install dependencies.

## Hardware

Minimum and recommended VRAM/RAM for the exact merge: **UNKNOWN**. Throughput, peak memory, maximum clip duration and safe concurrent jobs: **UNKNOWN**.
The FP8 disk size does not imply it fits in that much VRAM. Casting about 17 billion parameters to two-byte compute storage alone is roughly 34 GB decimal, before activations, text encoder, VAE, scheduler buffers and temporary copies. This is an order-of-magnitude storage estimate, not a measured requirement. Native loading can temporarily retain original and converted tensors. Module CPU offload is not equivalent to blockwise transformer offload. Resolution, frame count, attention implementation and number of references affect memory.

Do not claim 4GB, 16GB, 24GB or any other specific GPU is supported without a recorded test. For the test record capture GPU/driver, RAM, OS, Python, package versions, all weight hashes, dtype/offload settings, resolution/frame count/references, peak allocated/reserved VRAM, peak RAM and wall time.

## Validation plan before product integration

1. With explicit permission, download only using the user-specified CLI destination on D:. No download during research.
2. Record hashes/revisions; audit all key names/shapes against model state dict; reject missing/unexpected tensors, do not silently initialize them.
3. Pin a working environment, test full local load/unload and no-network behavior. FP8 cast and FP16 route separately.
4. Tiny deterministic generation, then source-only, mask (both polarities), reference-only, depth-only and edge-only clips; inspect temporal quality and output dimensions.
5. Compare with author-provided reference outputs/workflow settings. Mask-conditioning alone is not a guarantee of exact preservation.
6. Investigate simultaneous controls as a separate experiment; only expose after a supported implementation and quality tests exist.
7. Measure memory, cancellation/cleanup and reproducibility. Current adapter is synchronous and not thread-safe; the engine should own a single worker per instance and process-level cancellation.

At the original research date no complete GPU inference had run. Contract tests alone prove validation and isolation only. The separate September 28 report records actual inference.

## Recorded local validation, 2026-09-23

The installed candidate runtime is Python 3.13.12, PyTorch 2.8.0+cu128, Diffusers 0.35.1, Transformers 4.57.1 and Accelerate 1.11.0. The stable Diffusers wheel's converter, single-file VACE registration and step callback were inspected separately from the main-source revision above. A tiny randomly initialized VACE transformer CPU forward passed; this was a dependency test, not the merge.

`verify_checkpoint.py` instantiated the real 14B configuration on the meta device and passed both local headers through the installed official key converter. All 1,331 parameter names and shapes match exactly, without missing, unexpected or mismatched tensors. See [machine-readable evidence](checkpoint-validation.json). Header/data-offset file-length checks also passed for both checkpoints. Payload hashes and numerical tensor validation are still pending.

The configuration contains 17,337,592,896 parameters. At FP16/BF16, parameter storage alone is 34,675,185,792 bytes (32.29 GiB). This is an exact structural lower bound, **not** a complete VRAM requirement. Current module CPU offload transfers the full transformer; the loader rejects a GPU whose free VRAM is below that bound, before allocating its weights. FP8 source files are cast to the selected compute dtype, not executed as an FP8 quantized model. Blockwise offload, CPU generation and quantized inference are not implemented or certified. The local GTX 1650 cannot satisfy this loader mode; that does not restrict deployments to this user's machine.

Full checkpoint load, denoising, decoded video quality, peak RAM/VRAM and performance remain **UNKNOWN**. The complete engine/UI path is tested separately from model inference. Depth and edge extraction, exact mask compositing, audio preservation and simultaneous control composition are not implemented.

## Temporal anchors and full source length, 2026-09-30

The installed Diffusers 0.35.1 `pipelines/wan/pipeline_wan_vace.py` was inspected again for this change. Its own first/last-frame example constructs RGB video with a black mask at known frames and a white mask elsewhere. `preprocess_conditions` accepts video, mask and reference images separately; `prepare_video_latents` encodes inactive (`video * (1-mask)`) and reactive (`video * mask`) streams. Reference images are encoded separately and have no implicit ending-frame position.

The adapter's `conditioning.py` now converts neutral `FrameAnchor(index, image)` inputs into this supported video/mask representation. A provided depth/edge reactive video is retained outside anchor positions. User masks retain their canonical polarity; the ending anchor overrides the mask at that frame. Reference images are passed as one batch containing the appearance references. Ending images are fitted with aspect-preserving padding. An anchor is a conditioning target, **not** an exact pixel replacement or a guarantee of similarity.

Full-length generation is engine-side windowing, not an unlimited native attention context: `core/timeline.py` plans 17-frame windows with one shared frame. After each native inference the last generated frame conditions the next window at index 0. The duplicate overlap output is omitted. The final window is padded internally to `4n+1`; its ending image anchors the last real frame and any padding frames. Padding is stripped before continuous MP4 encoding. Only the last window gets the requested ending anchor. Each window uses seed `(base_seed + window_index) mod 2^63` and the same prompt/references. No source or generated movie is accumulated in RAM; media decoding and inference are bounded by the configured window size.

HTTP/CLI `match_source=true` uses the active source/control video's frame count and nominal FPS. No 241-frame timeline limit remains. VFR timestamps and audio are not preserved. Short mask/control streams still fail; extending short user inputs silently is not supported. Exact exported counts, overlap removal, end-anchor placement, fractional FPS and cleanup are covered by orchestration tests. These use an explicitly test-only recording adapter and do not validate the model. See `timeline-validation.md` for the separate real checkpoint test and its limits.
