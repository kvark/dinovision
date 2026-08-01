# Dinovision: running DINOv3 on a Quest through Meganeura

A report on what was built, how it works, and what the device measurements
say. The project encodes the Quest's passthrough camera with DINOv3,
decodes the features back to RGB, and shows the result in both eyes — so
the wearer sees the world through a DINO roundtrip.

The point is portability: Meganeura's graph IR, autodiff, and Vulkan
backend running unmodified on a Qualcomm Adreno, doing something you can
look at.

---

## 1. What runs where

| Stage | Where | What it produces |
|---|---|---|
| DINOv3 ViT-S/16 encoder graph | Meganeura, device + host | `[201, 384]` features |
| Feature → RGB decoder | Meganeura, **trained on host**, run on device | `[3, 224, 224]` image |
| Passthrough capture | Camera2 NDK, device | `1280×960` YUV420 @ 60 Hz |
| Display | Blade + OpenXR, device | Two eyes, 2D scale+offset |

Both halves of the roundtrip are Meganeura graphs. The decoder is trained
with Meganeura's own autodiff and Adam — not imported from PyTorch — which
is the part that makes the portability claim non-trivial: the same IR
runs the forward pass on an Adreno and the backward pass on an RTX 3050.

**Model**: DINOv3 ViT-S/16 — `hidden 384`, `12 layers` (we run 3), `6 heads
× 64`, `FFN 1536`, GELU, LayerScale, 4 register tokens + CLS, 2D axial RoPE
(θ=100), no learned position embedding. At 224² that is a 14×14 patch grid,
196 patches + 5 prefix = **201 tokens**.

---

## 2. Training, on the host

`examples/train_decoder.rs`. Two phases, because the encoder is frozen.

### Phase 1 — encode the corpus once

Running the encoder inside the training loop would cost ~30× the decoder's
own forward pass for no gradient, so every image is encoded once up front
and cached in RAM:

```
image → patches_from_rgb8 → encoder.step() → read_output → patch_features_to_nchw
```

Two caches are built:

- **features**, `f32`, `[N, 384, 14, 14]` NCHW — transposed out of the
  encoder's token-major layout, prefix tokens dropped.
- **targets**, kept as **`u8`** and widened per batch. As `f32` a target is
  900 KB per image; a few thousand images then stop fitting in RAM.

### Phase 2 — train the decoder

```
[384,14,14] → 256@28 → 128@56 → 64@112 → 32@224 → conv→3 → sigmoid
```

Each stage is `conv3x3 → bias → group-norm(16ch/group) → SiLU`, then
`upsample_2x`. **2,012,547 parameters.**

Deliberate choices, each with a reason that survived being tested:

- **L1, not MSE.** Squared error optimises the conditional mean, so wherever
  a feature is ambiguous the decoder hedges by averaging every possibility —
  blur by construction. L1 optimises the median and commits.
- **Sigmoid, not clamp.** A hard clamp has zero gradient outside `[0,1]`,
  which strands any channel that starts saturated.
- **No skip connections.** The decoder must not have its own path to the
  input, or the experiment stops measuring what the *features* carry.
- **Adam 2e-3 with cosine-ish decay** to `0.05×`. A constant rate leaves the
  reconstruction visibly noisier.
- **Blend only the early stages** (see §6) — a second conv at 14² and 28²
  only.

### The two-stage recipe

A decoder trained only on the 503 headset captures memorises them (2M
parameters, 503 images). A decoder trained only on photos is off-distribution
for passthrough. So:

| Stage | Data | Steps | Result |
|---|---|---|---|
| 1 | imagenette, 2500 images | 12,000 | **20.28 dB** |
| 2 | 503 captures + 498 photos, `DINOVISION_INIT` from stage 1 | 20,000 | **22.98 dB** |

`decoder.bin` is raw `f32` in graph declaration order — no names, no shapes.
That makes it strictly tied to the graph that produced it, which is a
feature: `load_parameters` fails loudly on a length mismatch rather than
loading garbage after an architecture change. It caught exactly that when
the stage count changed.

---

## 3. Inference, on the device

### Threading

`meganeura::Session` is **not `Send`** — it owns a `CommandEncoder` holding
raw Vulkan handles — so the worker cannot be built on the main thread and
moved. What *is* shareable is `Arc<blade_graphics::Context>`, so
`inference::spawn` hands the context to the thread and the session is built
in place.

One worker **per eye**. Each owns its own session, its own camera, and its
own copy of the weights.

The renderer never waits on inference. It draws the most recent completed
result and inference lands whenever it lands. `Worker::submit` returns
`false` while busy and the frame is **dropped, not queued** — a queued frame
would be stale by the time it ran.

### The graph

For the reconstruction path, encoder and decoder are **one graph**:

```rust
let features = dinov3::build_encoder(&mut g, &config);
let rgb = decoder::attach_to_encoder(&mut g, &config, features);
g.set_outputs(vec![rgb]);
```

`attach_to_encoder` does in the graph what phase 1 does on the CPU during
training: slices off CLS and the 4 register tokens, transposes token-major →
channel-major. So the features never touch the CPU at inference time.

### Queue contention

Both threads submit to the same Vulkan queue. Threading decouples *CPU*
orchestration, not GPU occupancy — a long compute submission delays the
render submission queued behind it. Measured: unthrottled inference drops
rendering from 90 Hz to 15 Hz, with render rate pinned at
`(1 − duty cycle) × 90 Hz`.

The fix was upstreamed into Meganeura as
`Session::set_submission_chunks(n)`, which splits the plan across `n`
submissions so the compositor can interleave. Costs ~4% throughput in
isolation (`148.58 ms` vs `139.40 ms` at 12 chunks).

---

## 4. The camera path, and the copies

You asked specifically whether Meganeura is wired to the camera stack
without extra copies. **It is not.** Here is the honest accounting.

### The path

```
ISP → gralloc YUV420 1280×960        (AImageReader, no copy by us)
  ↓  C1  yuv420_to_square_rgb        → 224×224×3 u8   150 KB
  ↓  C2  patches_from_rgb8           → [196,768] f32  602 KB
  ↓      mpsc::send                    (move, no copy)
  ↓  C3  session.set_input           → GPU buffer     602 KB
  ═══════ GPU: encoder + decoder ═══════
  ↓  C4  read_output_by_index        → planar [3,H,W] 602 KB
  ↓  C5  transpose → [H*W,3]                          602 KB
  ↓  C6  colors_out.clone()                           602 KB
  ↓  C7  Worker::latest() clone                       602 KB
  ↓  C8  EMA blend → smoothed                         602 KB
  ↓  C9  view.upload → GPU buffer                     602 KB
       render
```

**Nine passes, ~5 MB of CPU memory traffic per frame per eye**, for a result
that was already sitting in GPU memory when the decoder finished.

### What's defensible and what isn't

Some of those are transforms, not copies — they change layout or type and
have to happen somewhere:

- **C1** resamples *and* converts colour space. Note it resamples the **full**
  1280×960 frame rather than centre-cropping: cropping to 960×960 would throw
  away a quarter of the horizontal field of view, and the aspect is restored
  at draw time instead. Luma is box-averaged over each destination pixel's
  footprint — point-sampling 960→224 aliases badly enough to change what the
  patch embedding sees.
- **C2** patchifies, normalises, and widens `u8 → f32`.
- **C5** is the `[3,H,W] → [H*W,3]` the renderer needs.
- **C8** is the temporal smoothing (§7).

**C3, C4, C6, C7 and C9 are pure copies**, and the round trip through host
memory is the wrong shape architecturally. Two things make that clear:

1. Meganeura's input buffers are allocated `Memory::Shared` — device-local,
   host-visible, host-coherent. `set_input` is already a plain memcpy into
   GPU-visible memory with **no staging buffer**. And the API to skip C2's
   intermediate `Vec` entirely already exists:

   ```rust
   pub fn input_host_ptr(&self, name: &str) -> Option<(*mut u8, usize)>
   pub fn input_buffer(&self, name: &str) -> Option<blade_graphics::BufferPiece>
   ```

   `patches_from_rgb8` could write straight into the session's input buffer,
   removing C2's allocation and C3 outright.

2. The render side is the same story — `GridView::upload` memcpys into a
   mapped `cells_buf`. The decoder's output buffer and the renderer's cell
   buffer are both `blade_graphics` buffers on the **same context**. There is
   no interop barrier between them; C4 through C9 exist because the code
   moves the image through the CPU, not because anything requires it.

### How much does it cost?

Being precise about what is and isn't measured: the reported `~125 ms/frame`
**already includes** C3–C5, because `latency_ms` is measured from before
`set_input` to after the transpose. The copies are inside that number, not on
top of it.

I have **not** isolated them. The arithmetic — ~5 MB of memcpy plus a
cache-hostile strided transpose, per eye per frame — suggests single-digit
milliseconds out of 125, so this is a correctness-of-design issue and a
latency nibble, **not** the reason the app runs at 12 Hz. Confirming that
needs an instrumented run, which has not been done.

---

## 5. What the device actually says

Measured on a Quest 3S, Adreno 740, no cooperative matrix.

### Two hazards that invalidate naive measurements

**The GPU clocks up over a session.** Identical binary, identical settings,
back-to-back runs: `4.46 ms` then `1.91 ms` for the same matmul. **The first
measurement is ~2.3× slow.** Any unbracketed A/B comparison is noise. All
comparisons below are bracketed (A, B, A) or same-run.

**A benchmark taken with the headset asleep lies.** The 85 ms figure for the
encoder was measured with the compositor idle. In a live VR session it is
~140 ms. Not thermal — `Thermal Status: 0` at 35 °C.

### Where the time goes

ViT-S is ~100% matmul by MAC count (4.64 GMAC at 224², 12 layers). Yet:

| | GFLOP/s |
|---|---|
| Isolated matmul at the encoder's own shapes | **124** |
| The whole encoder | **67** |

If every matmul ran at its isolated rate they would account for ~77 ms of the
140 ms frame. **The other ~45% is elementwise work** — softmax, layernorm,
RoPE, transposes, GELU, LayerScale, residual adds.

### The f16 question, closed

| | |
|---|---|
| f32 | 139.40 ms |
| f16 weight storage | 137.68 ms |

**1.2%.** Meganeura converts `array<f16>` to `f32` on read, so it only saves
bandwidth — and bandwidth is not the constraint.

For f16 *arithmetic*, the case is worse than it looks. The same register-tiled
kernel reaches **174 GFLOP/s at 2048³ on this device** but **124** at the
encoder's shape — and only ~12% of peak on an RTX 3050 too. **An inefficiency
that follows a kernel across two unrelated architectures is not about the
datatype.** Combined with the 45% that isn't matmul, even a *perfect* 2× on
matmul takes 140 ms → 105 ms. The task was closed without implementing it.

### Tile size: the desktop answer was wrong here

Meganeura drops to 32×32 tiles below 16 workgroups. The encoder's attention
projection `[201,384]×[384,384]` is 24 workgroups — just above the line —
and looked starved.

| `201×384×384` | RTX 3050 | Adreno 740 |
|---|---|---|
| 64×64 tiles (default) | 0.12 ms | **0.60 ms** |
| 32×32 tiles | **0.10 ms** | 1.16 ms |

**+17% on desktop, −48% on device.** Opposite signs. The existing threshold
of 16 is correct for the Adreno and was left alone; the change shipped as an
override (`MEGANEURA_SMALL_TILE_BELOW`) rather than a new default.

### The one that paid: tail waste

Every token-major matmul has `m = tokens`. 201 tokens occupy four 64-row
tiles — **256 rows, of which 55 are padding**. And:

| | best |
|---|---|
| `201×384×1536` | 1.91 ms |
| `256×384×1536` — **+27% MACs** | 1.93 ms |

The padding is **already paid for**. So a 240² input buys a 15×15 grid inside
the same four tiles — 225 patches instead of 196:

| | |
|---|---|
| `dinov3 @224 3L` | 41.30 ms |
| `dinov3 @240 3L` | **42.32 ms** |
| `dinov3 @224 3L` | 41.60 ms |

**15% more feature cells for 2.1%.** Not yet implemented — it needs the
decoder's stages retargeted 15→30→60→120→240 and both training stages rerun.

### Other measured findings

- **Layer truncation is a free lunch.** 3 layers is 3.69× faster *and*
  reconstructs **better** (20.94 vs 19.82 dB) — the deep layers discard
  exactly the colour a decoder needs. This is why the app runs 3 of 12 layers.
- **Dropping resolution barely helps.** 128² has a third of the tokens and is
  only 1.22× faster; efficiency collapses 67 → 27 GFLOP/s because the matmuls
  get too small to fill the device, and all 376 dispatches are paid anyway.
- **Dispatch count is the *desktop* bottleneck, not the device one.** Forcing
  f16 coop matmul on the RTX 3050 changed nothing. Conclusions do not transfer
  between the two machines in either direction.

---

## 6. The decoder architecture change

The decoder input is piecewise constant — one feature vector per 16×16 patch —
so patch seams are only hidden if the receptive field mixes across them. One
3×3 per scale reaches a single neighbouring cell and the grid stays visible as
tiling. Adding a second conv per stage fixed the tiling and doubled the
decoder.

Each stage halves the channels and quadruples the pixels, so **all four second
convolutions cost the same 116 MMAC.** But the seams originate at the 14×14
grid; by 56² they have already been blended and the extra pass mostly smooths
detail away. Keeping the second conv on the first two stages only:

- 1373 → 1142 MMAC, **17% off the decoder**
- **20.28 dB vs 20.16 dB** on the identical recipe — no measurable loss
- No visible tiling in the samples

---

## 7. Things that were wrong, and what fixed them

Kept because the failures are more informative than the successes.

**Reconstruction showed red/green/blue balls, not the camera.** Synthetic
weights and a fallback path, twice. Then a genuinely wrong camera: the app
picked the front-facing *avatar* camera, which advertises the same resolutions
and denies `openCamera` with `-10013 PERMISSION_DENIED`.

**`UnsatisfiedLinkError` on `ACameraManager_getTagFromName`.** Horizon OS v205
does not export it, and merely *linking* it stops the whole library loading.
Meta's vendor tags are therefore unusable; the passthrough cameras are
identified by **lens facing + advertised stream configurations** instead. All
24 remaining NDK symbols were then audited against the device.

**Up/down inverted.** Blade's viewport is always negative-height. Fixed in the
shader, not the maths.

**Everything zoomed in.** The conversion was centre-cropping 1280×960 to a
square. Replaced with a full-frame resample; the 4:3 aspect is restored at
draw time.

**Four degrees of stereo divergence.** An image filling the buffer puts its
centre at −2.0° in the left eye and +2.0° in the right, because the frusta are
asymmetric and mirrored (left eye L −49.0 R +45.0; right eye L −45.0 R +49.0).
Against a fusion limit of roughly 1°, that reads exactly as *"the object is
further left in my left eye"* and cannot converge. Fixed by recentring each
eye on its own axis — still a pure 2D scale and offset, nothing projected.

**Constant flickering with the head still.** DINO features are sensitive
enough that sensor noise and auto-exposure make individual patches jump
between consecutive frames. An EMA blend (`SMOOTHING = 0.35`) toward each new
result rather than snapping to it.

**Image glued to the screen when turning the head.** Now reprojected: the head
orientation at submit time is remembered per eye, and the result is placed
back where the head was pointing when the camera saw it. Residual lag is
render-rate-bound — the correction is recomputed per *rendered* frame, so at
12 Hz it can be up to 80 ms stale.

**Camera reconnect looked like a bug and was one.** Android revokes the camera
from background apps; the reopen loop was masking a lifecycle error. The app
now releases on focus loss and reopens deliberately.

**Captures blocked by SELinux.** `avc: denied { write } ... tcontext=
u:object_r:shell_data_file`. Moved to the app's own external directory.

**Every `adb push` silently went to the wrong place.** Git Bash rewrites
`/data/local/tmp/...` into a Windows path. `adb push` reports *"1 file pushed"*
while writing to the mangled destination, and the stale binary at the real path
keeps running — so new code that demonstrably exists in the local binary
appears to have no effect on device. This wasted two rounds of debugging.
Only `adb shell mkdir` fails loudly (`mkdir: 'C:': Read-only file system`), and
that message is the tell. **Run adb from PowerShell.**

**The bench APK was killed by Horizon OS** with *"Timeout while requesting
window placement"* — a 2D activity that never creates a surface. Compute
benchmarks are now plain native binaries in `/data/local/tmp`; **Vulkan compute
needs no activity, no window, and no awake headset.**

**App launches blocked with "a Reprojected OS dialog is currently showing."**
Misleading — it means the **headset is not being worn**. If
`topResumedActivity` is `SensorLockActivity`, only putting the headset on
clears it. `mWakefulness=Awake` is not sufficient and `wm dismiss-keyguard`
does nothing.

---

## 8. Upstream changes to Meganeura

All on branch `android-cross-compile` unless noted.

| Commit | Change | Why |
|---|---|---|
| `6f42dd0` | `hub` feature gate; `tokenizers`/`env_logger` → dev-deps | `tokenizers`/`onig` drags in a C library that will not cross-compile to `aarch64-linux-android` |
| `c399174` | `Session::set_submission_chunks(n)` | One Vulkan queue; unthrottled inference starved the renderer 90 → 15 Hz |
| `d5b3fd8` | `Display` elides `Constant` payloads | Graph dumps were flooding logcat |
| `0c0192a` | `MEGANEURA_SMALL_TILE_BELOW` override | Measure the tile crossover per device instead of hardcoding a desktop-derived constant |

Also `unsafe impl Send for ScratchBuffer` in blade (`command-encoder-send`,
`1aa9d04`) — its only non-`Send` field is a `*mut u8` mapping. Not pulled in;
the per-thread session design made it unnecessary.

---

## 9. Where it stands

**Working**: stereo passthrough through a full DINO roundtrip, both eyes,
real weights, trained decoder, reprojected, no visible tile boundaries.
Confirmed from the device log — `loaded 26 decoder parameters`, twice, one per
eye; cameras `50` and `51` open at `1280x960 → 224x224`.

**Current numbers**: render 12.5 Hz, inference 12.5 Hz, ~125 ms/frame,
unthrottled, `submission_chunks = 4`.

**Two open quality problems**, which point at different work:

- **Too blurry.** The 240² change is measured and cheap (15% more feature
  cells for 2.1%) but needs a retrain. Beyond that, blur is partly intrinsic:
  DINOv3 features are trained for *semantic invariance*, so discarding colour
  and fine texture is the objective, not a defect.
- **Too slow.** 12 Hz is queue contention, and the levers are the throttle
  (`inference_interval_ms`), `submission_chunks`, and the 45% of the frame that
  is elementwise rather than matmul.

**Deliberately not done**: f16 arithmetic (§5 — closed on evidence), RoPE
fusion (~8 ms of 140), an offline weight conversion tool.

### Runtime knobs

All file-existence or file-contents toggles under
`/data/local/tmp/dinovision/`, changeable while the headset is worn:

| File | Effect |
|---|---|
| `raw_camera` | Bypass the model entirely — A/B against plain passthrough |
| `mono` | One camera feeding both eyes |
| `camera_half_fov_deg` | Override the assumed camera half-FOV in degrees |
| `inference_interval_ms` | Minimum ms between submissions; `0` = unthrottled |
| `submission_chunks` | Plan submissions per inference |
| `capture` | Record frames to the app's external dir for retraining |
