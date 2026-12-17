# Resolution and low-memory inference — 2026-09-28

Real local weights, no ComfyUI, no new downloads. Hardware: GTX 1650 4096 MiB (SM 7.5), 32 GiB system RAM, Windows. Runtime: Python 3.13.12, PyTorch 2.8.0+cu128, Diffusers 0.35.1, Accelerate 1.11.0, Transformers 4.57.1. Exact checkpoint: `wan-14B_vace_skyreels_v3_R2V_fp16_v1.safetensors` (34,679,965,944 bytes), with local Wan VACE components. Payload hash/identity remains as in the earlier research: not independently certified.

## Resolution

The common engine reads actual source/control video geometry before validating the model request. The HTTP route uses imported metadata, and the engine rechecks the actual decoded file. Missing/null manual dimensions are supported. Stale positive dimensions do not override the source. Width and height are aligned to the backend's multiple (16 for this model), with a 1920-pixel long-side limit. Video 270 × 480 becomes 272 × 480 and reaches actual inference. The limit is an API resource limit, not a guarantee that a workload fits in memory.

Video and masks are fitted with preserved aspect ratio and centered borders; video borders are RGB 128, mask borders generate under either input polarity. Masks use nearest-neighbor resizing. No stretching or manual resolution selection is needed for video-conditioned inference. Short input timelines remain validation errors.

## Actual measurements

- `benchmarks/baseline/report.json`: resolution passed; the old whole-transformer mode stopped at its 32.3 GiB parameter-size guard. This was **not** a CUDA OOM.
- `benchmarks/sequential-1/report.json`: stock full-checkpoint CPU loading was stopped after observed private commit reached 37,850,316,800 bytes (35.25 GiB). No CUDA OOM occurred. The exact allocation responsible for all this Windows commit was not isolated; do not label this a measured GPU minimum.
- `benchmarks/streamed-1/report.json`: completed real inference, 272 × 480, **1 frame / 1 step**, guidance 1, seed 42. Peak allocated CUDA memory 342,428,672 bytes (326.565 MiB); peak reserved 465,567,744 bytes (444 MiB); 584.15 seconds. Output MP4 decoded successfully at 16 FPS. The image is blurred at one sampling step; this is a functionality test, not a quality demonstration.
- `benchmarks/streamed-5/report.json`: **completed**, 272 × 480, **5 frames / 1 step**, guidance 1, seed 42, with trimmed text padding and finite-value checks enabled. Peak allocated CUDA memory **360,934,912 bytes (344.214 MiB)**; peak reserved **580,911,104 bytes (554 MiB)**; **396.81 seconds**. Text encoding took 4.22 seconds, transformer 361.56 seconds, VAE decode 11.52 seconds. Peak process resident RAM **10.60 GiB**, peak private commit **17.15 GiB**. Largest sampled total-board usage was **1951.47 MiB**, not a continuous peak measurement. All 5 frames decode at 272 × 480 / 16 FPS; see `benchmarks/streamed-5/output-validation.json` and `result.mp4`. Finite checks passed for text embeddings, denoising latents and decoded pixels. No OOM occurred.

29 lightweight application tests passed, including real portrait-file handling, omitted/null/stale resolution through HTTP, mask-border polarity, queue/worker regressions and the no-fake-inference contract. The separate ML runtime checks also passed. The inference tests establish that **4 GB is sufficient for these small workloads**; no claim is made about arbitrary resolutions/frame counts or useful video quality at one sampling step.

`allocated`/`reserved`/`peak_*` are PyTorch CUDA allocator statistics, not total board usage. CUDA context, driver, display and other applications are additional. `cuda_free` is sampled at stage boundaries and is not a continuous board-usage peak. Windows `ram_peak_working_set` measures peak resident process memory; `peak_private_commit` measures peak process private commit, including nonresident memory. These are different quantities.

## Optimizations and compatibility

| Mechanism | Implementation and scope |
|---|---|
| Sequential CPU/GPU offload | Accelerate `cpu_offload` on transformer and VAE; weights are materialized only for the executing submodule, then returned to meta storage. Whole-transformer GPU allocation is avoided. |
| Bounded checkpoint reads | `StreamedSafetensors` supplies Accelerate's `state_dict` mapping using the installed official key converter. Header keys/shapes match all 1331 model parameters. Each access reads one tensor into owned CPU storage; no full transformer state dictionary or file mapping is created. Existing checkpoint is read-only. |
| CPU text encoder | Original UMT5 BF16 weights stay on CPU; only final embeddings go to CUDA. The pipeline convenience offload method would move excluded models to GPU in this installed version, so offload hooks are installed explicitly. |
| Prompt padding | UMT5 computes actual token length, then embeddings are zero-padded to the original transformer conditioning length. Tiny real UMT5 comparison: max FP32 difference 7.15e-7, BF16 difference 0; masked token semantics preserved. Full input is still truncated at the original token limit. |
| Compute dtype | FP16 transformer; native `_keep_in_fp32_modules` exceptions preserved. GTX 1650 has no native BF16, so BF16 CUDA requests fall back to FP16. CPU UMT5 remains BF16 to avoid doubling RAM and destabilizing T5 with FP16. |
| Attention | Native PyTorch SDPA. Profiling on this GPU confirms `aten::_scaled_dot_product_efficient_attention`; explicit efficient attention also passes. No FlashAttention/xFormers installation required. |
| VAE | FP32 for numerical stability; spatial tiles 128 × 128, stride 96. Slicing enabled (no additional saving at batch 1). Native Wan temporal caching/chunking retained. |
| Autograd and batches | `torch.inference_mode`, eval, gradients disabled, `num_videos_per_prompt=1`. CFG uses native sequential conditional/unconditional calls. One-frame smoke test followed by minimum moving sequence of 5 frames. |
| Lifetime | Accelerate removes per-submodule CUDA parameters after use; adapter removes instrumentation hooks on unload, drops pipeline, runs GC and empties CUDA cache. No full-weight CPU cache introduced. |
| Numerical checks | Non-finite T5 embeddings, denoising latents and decoded VAE pixels fail explicitly; no invalid MP4 is reported as success. |
| Quantization | True int4/int8/FP8 compute is **not enabled or validated**. The FP8 source file can be decoded by the reader but is cast to compute dtype; it is not a claim of quantized inference. Once the FP16 test fits, unsupported quantization is unnecessary. |
| Arbitrary temporal chunking | Not added: independently generating chunks changes temporal context and is not equivalent to native inference. Long-video stitching remains outside this fix. |

Streaming sacrifices speed: each transformer invocation rereads roughly 34.7 GB of weights. File-system cache and disk throughput affect timing. RAM is still substantial because UMT5 stays resident on CPU. These tests do not establish quality, higher-resolution/long-duration limits, mask/reference fidelity, FP8 behavior, or another machine's performance. The application does not silently shorten requested clips.

## Reproduce from this source folder

```powershell
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
& 'D:\AI\VFXRuntime\Scripts\python.exe' src\probe_inference.py `
  --source 'PATH_TO_VIDEO.mp4' --frames 5 --steps 1 `
  --output-dir 'NEW_EMPTY_OUTPUT_DIRECTORY'
```

This uses the real adapter, writes MP4 and request metadata, and captures a JSON report even on a Python exception, including the traceback and last instrumented component. Use a new output directory per run. `src/vfx.py` and the app worker call the same engine. The old EXE is not rebuilt by this backend-only task.

Opt-in ML checks: `D:\AI\VFXRuntime\Scripts\python.exe tests\inference_runtime_checks.py`. They verify real safetensors read equivalence, repeated Accelerate GPU offload on a small network, rejection of truncated payloads, UMT5 padding equivalence and the selected attention kernel. Lightweight application tests remain separate from the ML runtime.
