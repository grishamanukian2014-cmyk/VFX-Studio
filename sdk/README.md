# VFX Studio — Python client

A small, dependency-free client for an **already running desktop engine**. It does not load model weights or run inference inside your custom application.

```sh
python -m pip install ./sdk
```

```python
from vfx_studio import VFXClient

client = VFXClient("http://127.0.0.1:7866")
source = client.upload("input.mp4", role="source")
job = client.generate("A moonlit city with wet streets", source=source)
finished = client.wait(job, timeout=7200,
    on_progress=lambda job: print(job.status, job.stage, job.progress))
client.download(finished, "result.mp4")
```

Start VFX Studio first. Its desktop listener normally uses port 7866; use the actual port chosen at launch. Desktop is free and does not require activation.

If the independent engine service requires `VFX_API_TOKEN`, pass the raw token via `VFXClient(url, token=...)`. Do not embed it in a URL. HTTP is appropriate for loopback; use HTTPS for a separately managed remote engine. This client targets the desktop `/api/v1` contract, not the website's account/billing `/api/site/v1` API.

| Method | Result |
| --- | --- |
| `health()`, `info()`, `queue()` | Engine/API and queue metadata |
| `backends()` | Configured model backends and readiness |
| `upload(path, role="source")` | Typed `Asset` with a managed ID |
| `generate(prompt, source=..., mask=..., ...)` | Typed queued/running `Job` |
| `get_job(job)`, `jobs()` | Current job(s) |
| `wait(job, timeout=..., on_progress=...)` | Completed `Job`, or a typed lifecycle exception |
| `cancel(job)`, `resume(job)` | Updated `Job` |
| `download(job, path, overwrite=False)` | Published local `Path` |

`source`, `mask`, `depth`, `edges`, `references` and `end_frame` accept returned `Asset` objects or their IDs. H3 accepts source + mask + one depth/edges stream through the native adapter. The server validates combinations for the selected backend; VACE retains its one-stream limit. Full pretrained H3 inference is not yet verified. Inputs must already belong to this running engine.

Dimensions and source duration are automatic by default (`match_source=True`). Use `match_source=False, frames=..., fps=...` only when explicitly generating part of a clip; for video inputs, source geometry remains authoritative. No source: optional `width`, `height`, `frames`, `fps` select the text/reference workload. Supported combinations remain subject to backend validation.

Uploads/downloads stream in bounded chunks. Download uses a temporary sibling and publishes the result only after the stream completes. Existing output is preserved unless `overwrite=True`; interrupted transfers remove their own partial file. Redirects are rejected, so credentials cannot be forwarded to another origin. Local filesystems must support atomic rename (Windows) or hard-link publication (POSIX) for no-overwrite downloads.

`client.timeout` limits each HTTP request; `wait(timeout=...)` separately limits how long the caller waits for generation. A wait timeout **does not cancel** the expensive server job. Run blocking client calls in your application's worker thread when integrating with a GUI.

For recoverable submission, provide `generate(..., idempotency_key="saved-request-0001")` and retain the key before sending. Retrying the identical request with that key returns the existing job; using it with different settings is a server-side conflict. The SDK sends `Idempotency-Key` as a header and never retries POST automatically. Without a key, another `generate()` creates another job.

```python
from vfx_studio import APIError, JobFailed, JobTimeout

try:
    finished = client.wait(job, timeout=300)
except JobTimeout as error:
    print("Still queued/running:", error.job.id)
except JobFailed as error:
    print("Engine failure:", error.job.error)
except APIError as error:
    print(error.status, error.code, error.detail)
```

`Asset.raw`, `Job.raw` and `to_dict()` retain additional engine metadata. The SDK has its own version (`0.1.0`); API routes remain versioned as `/api/v1`.

`steps=None, guidance=None` select backend defaults (H3: 50 and 1; VACE: 30 and 5). H3 fixes FPS to 24. `chunk_seconds=10` limits each generated part, also bounded by the native temporal grid. Completed H3 parts survive cancellation; its unfinished part restarts. See [H3 validation notes](../docs/h3-integration.md).
