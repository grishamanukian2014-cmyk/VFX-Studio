# Input revisions and progressive final frames

The CPU input watcher monitors only explicitly selected, imported AssetStore IDs.
It polls once per second, debounces filesystem edits, and hashes file content off
the HTTP thread. Unchanged media hashes are reused; a periodic verification also
checks content. It does not traverse a user's desktop or hash model weights.

`POST /api/v1/input-watches` accepts the same JSON request as `POST /api/v1/jobs`.
It returns a subscription ID, revision, readiness, content dependency keys and
changed nodes. `PUT /api/v1/input-watches/{id}` replaces its selected inputs or
parameters. `GET` polls its current state; `DELETE` stops that subscription.
Subscriptions are transient and bounded to 16 sessions, 32 inputs per session.

The dependency graph separates prompt/negative embeddings, source features,
reference features, mask, depth and contour preprocessing. Changing only depth
preserves unchanged prompt/source/reference identities, but invalidates combined
conditioning, denoising and decoding. Model identity, precision, preprocessing
context, geometry, temporal layout, seeds and sampling parameters are included
where they affect the result. Adapters decide which safely reusable tensors to
cache using these content identities.

An input revision never edits an in-flight denoising tensor or checkpoint. VACE
attention and temporal operations couple the frame/video globally. Changing a
small depth region does **not** prove that only that output region can be rendered
again with an identical final result. Submit a new coherent generation request
for changed inputs. Existing checkpoint validation still rejects changed source
files during resume. This implementation does not claim exact local incremental
denoising or interactive frame rates.

`GET /api/v1/jobs/{id}/progressive` reports the committed frame prefix, its exact
latest frame URL, and completed chunk ranges while inference continues. `GET
/api/v1/jobs/{id}/frames/{index}` returns a lossless PNG of one actual final decoded
RGB frame. It can be displayed before the remaining chunks or final MP4 finish.
It is not a separately generated preview and never decodes intermediate noise.
The same durable RGB chunks supply the final MP4. Overlap anchors are shown once.

Only atomic committed chunk manifests are readable. Content checksums are
verified and cached by file identity, future/uncommitted frames are unavailable,
and paths stay inside managed job storage. Frame reads and PNG encoding run on
CPU outside the HTTP event loop, with a 32 MiB maximum frame read budget. The
bounded reader cache retains at most 32 readers and their checksum identities.

CPU tests cover targeted depth/text invalidation, precision/geometry keys,
content hashing, debounce and periodic verification, authorization/path checks,
missing files, lifecycle, immutable revisions, exact RGB/PNG equality, overlap,
progressive HTTP reads while a job is still running, and corrupt checkpoints.
Fixtures in these tests verify orchestration and are not model inference.
