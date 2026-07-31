# dinovision

DINOv3 inference on Meta Quest, using [Blade](https://github.com/kvark/blade)
for graphics and [Meganeura](https://github.com/kvark/meganeura) for the
network. The camera image is encoded to DINOv3 patch features and those
features are turned back into something viewable, so the wearer sees the
world through a DINO roundtrip.

Status: **the full roundtrip runs in the headset.** A Quest 3S encodes to
DINOv3 features and reconstructs RGB from them at **34 Hz render / 12.6 Hz
inference**, on real weights.

**Meganeura does both halves.** The encoder is Meganeura inference; the
decoder was *trained* in Meganeura too — its autodiff builds the backward
pass (47 forward nodes → 122 with backward), its Adam runs the updates, and
`session.step()` does forward, backward, and optimizer in one GPU
submission. There is no PyTorch anywhere in this project, at any stage.

Not done: the passthrough camera. Frames come from a synthetic scene, so
this is not yet "seeing the world through DINO" — but everything between
pixels-in and pixels-out is real.

## Layout

| Path | What |
|---|---|
| `src/dinov3.rs` | The encoder as a meganeura graph, plus config and RoPE tables |
| `src/preprocess.rs` | Image → patch tensor, in the order the folded patch-embedding matmul needs |
| `src/weights.rs` | Binding a HuggingFace checkpoint to graph parameters |
| `src/pca.rs` | Features → RGB: on-device PCA fit, folded into the graph as one matmul |
| `src/inference.rs` | The worker thread that owns the session and publishes feature grids |
| `src/render.rs` | Full-screen view of the coloured grid |
| `src/source.rs` | Where frames come from: test pattern, screen capture, and the seam the Quest camera slots into |
| `src/bench.rs` | Throughput measurement, shared by desktop and device |
| `examples/viewer.rs` | Live windowed viewer over screen capture |
| `examples/preview.rs` | Runs the whole pipeline on desktop and writes a PNG |
| `examples/bench.rs` | Desktop benchmark runner |
| `examples/verify.rs` | Numerics comparison against the HuggingFace reference |
| `android/` | The headless benchmark APK |
| `android-xr/` | The XR application |
| `tools/dump_reference.py` | Produces the reference dump `verify` consumes |

## Running

**Live, in a window, no headset needed.** Screen capture through the same
pipeline the headset runs:

```sh
cargo run --release --features capture --example viewer -- [model.safetensors] [monitor]
```

`R` refits the colour basis (worth doing after pointing it at something
new), `Esc` quits. The window title reports display and inference rates.

This is the demo, and it is also how the passthrough-camera work gets
de-risked: capture loop, downscale, and asynchronous-frame structure are all
identical, so the Quest camera becomes one more `source::FrameSource` with
nothing around it changing.

Run the whole pipeline on desktop and look at the result — inference
worker, PCA fit, colour projection, everything but OpenXR:

```sh
cargo run --release --example preview -- preview.png [model.safetensors]
```

Without a checkpoint it uses synthetic weights. The colours are then
meaningless, but the *structure* is not: a ViT with random weights still
preserves patch identity, so the scene's layout must still show through. If
it comes out scrambled, patch extraction or token ordering is broken.

Desktop benchmark:

```sh
cargo run --release --example bench -- 20
```

Weights. `facebook/dinov3-vits16-pretrain-lvd1689m` is licence-gated;
`Tooony133/dinov3-vits16-pretrain-lvd1689m` is an ungated mirror, identical
in size to the byte with the same parameter names and shapes:

```sh
curl -L -o model.safetensors \
  https://huggingface.co/Tooony133/dinov3-vits16-pretrain-lvd1689m/resolve/main/model.safetensors
```

Semantic check — that the features actually separate content:

```sh
DINOVISION_WEIGHTS=model.safetensors cargo test --release --test semantics -- --nocapture
```

On a scene of four flat regions, every same-material patch pair must score
closer than every different-material pair (measured: worst within 0.984,
best across 0.959). This catches more than a numerical diff would: a
transposed projection, a mis-paired RoPE half, or a patch flattening in the
wrong channel order all leave magnitudes healthy while collapsing that
margin — and it needs no torch on the machine.

A strict numerical comparison against HuggingFace is also available, if you
have `torch`/`transformers`:

```sh
python tools/dump_reference.py --out ref/
cargo run --release --example verify -- ref/
```

On device. Needs `cargo-apk`, the `aarch64-linux-android` target, and
`ANDROID_HOME` / `ANDROID_NDK_HOME` set.

**Benchmarking: skip the APK.** Vulkan compute works from a plain adb shell
binary — no activity, no window, no compositor, and the headset does not
even need to be awake. This is much faster to iterate on than an APK, and it
measures compute without the window system anywhere near it:

```sh
cargo build --release --target aarch64-linux-android --example bench
adb shell mkdir -p /data/local/tmp/dinovision
adb push target/aarch64-linux-android/release/examples/bench /data/local/tmp/dinovision/
adb shell "cd /data/local/tmp/dinovision && chmod 755 bench && RUST_LOG=info ./bench 5"
```

(On Git Bash, prefix with `MSYS_NO_PATHCONV=1` or `/data/...` gets rewritten
to `C:/data/...`.)

The `android/` benchmark APK exists but is the wrong shape for Horizon OS —
see the note below.

The XR application:

```sh
# Optional: real weights, and a writable directory for the plan cache.
adb shell mkdir -p /data/local/tmp/dinovision
adb push ref/model.safetensors /data/local/tmp/dinovision/

cargo apk run --manifest-path android-xr/Cargo.toml --release --no-logcat
adb logcat -v time | grep -E "dinovision|RustStdoutStderr"
```

It falls back to synthetic weights if the checkpoint is absent, and logs
render and inference rates separately every five seconds.

**The headset must be worn**, and awake is not enough. `adb shell am start`
silently caches the launch instead of running it:

```text
Launch is blocked because: a Reprojected OS dialog is currently showing
```

That message is misleading. Check what is actually on top:

```sh
adb shell dumpsys activity activities | grep topResumedActivity
```

`com.oculus.os.vrlockscreen/.SensorLockActivity` means the proximity sensor
has locked the headset because nobody is wearing it. `mWakefulness=Awake`
does not help, `wm dismiss-keyguard` does nothing, and there is no adb-side
override — only putting the headset on clears it. With `mWakefulness=Asleep`
the OpenXR session additionally never reaches `READY`.

Two Horizon OS behaviours worth knowing, both learned the hard way:

* A plain 2D activity that never creates a surface — a headless compute
  benchmark, say — is killed by the volumetric window manager with
  `Timeout while requesting window placement`. Use the native binary above
  instead.
* Without a hand-tracking declaration, launches are blocked behind
  `LaunchCheckControllerRequiredDialogActivity` when no controllers are on.
  `android-xr/Cargo.toml` declares `oculus.software.handtracking` as
  optional to avoid it.

## Architecture notes

### One shared GPU context

The renderer and the network run on a **single**
`blade_graphics::Context`, created by `dinovision::init_context` and handed
to meganeura through `SessionConfig::gpu`. No external-memory interop is
involved: `Session::input_buffer` returns a `BufferPiece` that a render pass
can write to directly, and both sides share one device and queue.

This is why the root `Cargo.toml` pins the *exact* blade-graphics revision
meganeura depends on. Two resolved copies of the crate would make the
`Arc<Context>` types incompatible, and the error would be a confusing type
mismatch rather than anything about versions. **Bump both together.**

### Threading, and the constraint that shapes it

The renderer runs free at the headset's refresh rate, always drawing the
most recent completed grid; inference runs on a worker thread and lands
whenever it lands. Locking the display to a 140 ms encoder would be
unusable.

`blade_graphics::Context` is `Send + Sync`, so an `Arc<Context>` can be
shared. `meganeura::Session` is **not** `Send`, so the worker receives the
context and builds its session *in place* rather than being handed one.
`tests/threading.rs` pins this down.

The reason is narrower than it first appears, and fixable: the only
non-`Send` field anywhere in the chain is `ScratchBuffer::mapped`, a raw
pointer into a persistently mapped allocation. `Buffer` carries the same
kind of pointer and has `unsafe impl Send`/`Sync` already. Command buffers
are not thread-affine in Vulkan — the spec asks only that a command pool be
externally synchronized, which `&mut CommandEncoder` guarantees. A one-line
`unsafe impl Send for ScratchBuffer` in blade makes `Session` `Send`
(verified); the branch `command-encoder-send` carries it. The worker does
not need it, so it is not pulled in here.

What threading does not fix, now measured on a Quest 3S at 224²: both
threads submit to the same Vulkan queue, and a 135 ms compute submission
delays every frame queued behind it.

| inference interval | render | inference |
|---:|---:|---:|
| off | **90 Hz** | — |
| 500 ms | 67 Hz | 2.0 Hz |
| 250 ms | 27 Hz | 3.7 Hz |
| 0 (unthrottled) | **15 Hz** | 7.6 Hz |

The renderer alone hits the 90 Hz display cap — a full-screen triangle over
a 3 KB buffer costs nothing. Unthrottled inference drags it to 15 Hz, and
render rate then sits at exactly twice the inference rate, which is what
lockstep looks like. Threading decouples CPU orchestration, not GPU
occupancy.

Render rate tracks `(1 - duty cycle) × 90 Hz` fairly closely, so the
interval knob does not avoid the stall — it only chooses how often to pay
it. The default is 500 ms because comfort wins in VR and the view is nearly
static, but a 135 ms hitch twice a second is still a hitch.

The fix is now in meganeura: `Session::set_submission_chunks` spreads the
plan over several submissions so the renderer can interleave. The app
defaults to 12, roughly one per transformer layer.

That boundary needs no extra synchronization, which is the whole risk of
the change and worth stating explicitly: blade closes every command buffer
with a conservative global memory barrier, opens each new one assuming an
unknown prior producer, and a Vulkan pipeline barrier's scopes cover
commands submitted to the same queue *before and after* it — not merely
those in one command buffer. `meganeura/tests/submission_chunks.rs` checks
a deep dependent chain over several steps and requires chunked output to
match the single-submission result **exactly**, at 2, 3, 5, and 16 chunks.
It costs about 6% when nothing else shares the queue.

### The roundtrip

`src/decoder.rs` reconstructs RGB from patch features — the thing the
project is named for. A plain convolutional upsampler, four ×2 stages from
`[384, 14, 14]` to `[3, 224, 224]`, about 1.3M parameters and ~0.9 GMAC, so
roughly a fifth of the encoder. No skip connections and nothing clever on
purpose: the question is what the *features* carry, and a decoder with its
own path to the input would answer a different one.

```sh
cargo run --release --example train_decoder -- <image-dir> <model.safetensors> [steps] [images]
cargo run --release --features capture --example viewer -- model.safetensors decoder.bin
```

**The training is Meganeura's own**, which is half the point of the
exercise: `train::build` with `Mode::Training` runs the autodiff that turns
47 forward nodes into a 122-node forward-plus-backward graph, `set_adam`
drives the optimizer, and each `session.step()` is forward, backward, and
parameter update in one submission. The same runtime that serves the model
on a headset trained the model on a desktop.

Training precomputes features once per image rather than re-encoding every
step — the encoder is frozen, so running it in the loop would cost ~30× the
decoder's forward pass for no gradient — and caches targets as u8, because
as f32 they are 900 KB an image and a few thousand no longer fit in RAM.

Expect softness. 14×14×384 is only about 2× the raw pixel count, and DINOv3
features are trained for semantic invariance, which means colour and texture
detail are discarded *by design*. Layout and dominant colour come back well;
fine detail does not. That is the result, not a defect in the decoder.

### Features to pixels

The first display mode is the classic DINO visualization: project patch
features onto their top three principal components and read those off as
RGB. No trained decoder, one `[hidden, 3]` matmul, and semantically
meaningful — patches of the same object land on the same colour.

The basis is fitted **on device** from a captured frame rather than shipped
as an asset, because feature statistics depend on what the camera is looking
at. It is folded into the graph as a parameter, so the per-frame readback is
`tokens × 3` floats (~3 KB) instead of `tokens × 384` (~300 KB), and
refitting is a `set_parameter` call rather than a graph rebuild.

One case worth knowing about: when a component carries almost no variance —
a blank wall — normalizing it to full range would amplify numerical noise
into a psychedelic channel. Such components are mapped to flat mid-grey
instead.

### Why the graph is hand-built

`meganeura::load_onnx` recognizes `Add`, `Gemm`, `MatMul`, and `Relu` — not
close to enough for a ViT. Every op DINOv3 needs already exists in the IR,
so `src/dinov3.rs` transcribes
`transformers/models/dinov3_vit/modeling_dinov3_vit.py` directly, following
the pattern of meganeura's own `src/models/`.

### The three things that make DINOv3 not a plain ViT

1. **No learned position embedding.** Position enters only as 2D axial RoPE
   on Q and K inside every layer. The `pos_embed_rescale` in the config is
   applied under `if self.training` in the reference, so inference ignores
   it.
2. **Prefix tokens.** A CLS token and 4 register tokens precede the patch
   tokens, and RoPE deliberately skips them. Rather than split the token
   dimension in the graph, the RoPE tables carry `(cos, sin) = (1, 0)` on
   prefix rows, making the rotation an identity there.
3. **LayerScale.** Each residual branch is scaled by a learned per-channel
   vector, expressed with `mul_per_channel`.

Two conventions differ from the checkpoint and are fixed up in
`src/weights.rs`: `nn.Linear` stores `[out, in]` where meganeura's `matmul`
wants `[in, out]`, and the patch embedding is a 4D conv weight that gets
flattened and transposed. The checkpoint's `k_proj` genuinely has no bias
(`key_bias: false`).

Patch flattening order is **channel-major** (`c * patch_size² + ky *
patch_size + kx`) because that is how PyTorch's `[out, 3, k, k]` conv weight
flattens. Getting it wrong still runs and produces confident nonsense, so
`src/preprocess.rs` pins it with tests.

## Measurements

RTX 3050, `--release`, best of 10 (see `src/bench.rs`):

| Workload | Best | Effective |
|---|---|---|
| `matmul 201×384×384` | 0.12 ms | 510 GFLOP/s |
| `matmul 201×384×1536` | 0.22 ms | 1084 GFLOP/s |
| `matmul 201×1536×384` | 0.33 ms | 724 GFLOP/s |
| DINOv3 ViT-S/16 @224 (14×14 grid, 201 tokens) | 9.32 ms | 1008 GFLOP/s |
| DINOv3 ViT-S/16 @256 (16×16 grid, 261 tokens) | 10.70 ms | 1168 GFLOP/s |

Three findings that shape the design:

**The encoder is dispatch-bound, not compute-bound.** The plan is 376
dispatches. Forcing the f16 cooperative-matrix matmul
(`MEGANEURA_COOP_F16=1`) speeds the MLP-up matmul from 1084 to 1694 GFLOP/s
but moves the whole encoder from 9.32 ms to 9.27 ms — i.e. not at all. So
kernel-level matmul tuning is not the lever; dispatch count is.

**RoPE built from primitives is the biggest single consumer of dispatches.**
`split_a`/`split_b`/`neg`/`concat`/`mul`/`mul`/`add` is 7 dispatches, times
Q and K, times 12 layers — roughly 168 of the 376. A table-driven RoPE op in
meganeura would collapse each to one.

**256 is nearly free.** 30% more tokens for 15% more time, because the
overhead-bound part does not scale. A 16×16 feature grid instead of 14×14 is
worth taking.

Note that the RTX 3050 is *also* running the scalar register-tiled matmul —
meganeura declines f16-only cooperative-matrix tiles by default, because
f16 accumulation overflows on models with large activations. That makes the
desktop figure directly comparable to what an Adreno will run, rather than a
number from a kernel the Quest could never reach.

### Measured on the Quest 3S

Adreno 740, Horizon OS v205, `No cooperative matrix extension support`
(`f32_tile=0, f16_tile=0`), as expected.

| Workload | Best | Effective |
|---|---|---|
| `matmul 201×384×384` | 0.86 ms | 69 GFLOP/s |
| `matmul 201×384×1536` | 2.78 ms | 85 GFLOP/s |
| `matmul 201×1536×384` | 2.78 ms | 85 GFLOP/s |
| **DINOv3 @224 (14×14)** | **140.6 ms** | 67 GFLOP/s |
| DINOv3 @256 (16×16) | 224.9 ms | 56 GFLOP/s |
| DINOv3 @224, f16 weights | 137.7 ms | 68 GFLOP/s |
| DINOv3 @224, 12 submissions | 148.6 ms | 63 GFLOP/s |

**These supersede an earlier set that read 85 ms at 224².** That run was
taken while the headset was *asleep*, so the compositor and VR shell were
not using the GPU. In a live session the same work takes ~140 ms. Thermals
were ruled out — `Thermal Status: 0`, SoC at 35 °C. Roughly 15× the RTX
3050, or ~7 Hz.

**f16 weight storage buys almost nothing here: 2%.** meganeura's generated
matmul reads `array<f16>` and converts to f32, so it saves bandwidth, and
bandwidth is not the constraint — 86 MB of weights per frame at ~50 GB/s is
about 2 ms of a 140 ms frame. Real gains need f16 *arithmetic*, which
Adreno runs at double rate but which the scalar matmul path does not do.

### Making the encoder cheaper

ViT-S/16 is already the smallest DINOv3 — the family only goes up from
there, and ConvNeXt-tiny is *larger* at 29M — so a cheaper encoder means
fewer layers or fewer tokens. The two knobs behave nothing alike:

| variant | Quest 3S | speedup | efficiency |
|---|---:|---:|---:|
| @224, 12 layers | 139.7 ms | 1.00× | 67 GFLOP/s |
| @224, **6 layers** | **72.8 ms** | **1.92×** | 65 GFLOP/s |
| @224, **3 layers** | **37.9 ms** | **3.69×** | 64 GFLOP/s |
| @160, 12 layers | 124.8 ms | 1.12× | 38 GFLOP/s |
| @128, 12 layers | 114.6 ms | 1.22× | 27 GFLOP/s |

**Truncating layers scales almost linearly; dropping resolution barely
helps.** 128² has a third of the tokens and is only 1.22× faster, because
the matmuls get too small to fill the device — efficiency falls from 67 to
27 GFLOP/s — and all 376 dispatches are paid regardless of how much work
each carries. `Config::with_layers` is therefore the lever, and 3 layers at
37.9 ms is 26 Hz.

**For reconstruction, truncation is not a trade at all — it is a free
lunch.** Training the same decoder against a 3-layer encoder gives a
*better* reconstruction than against the full 12:

| encoder depth | reconstruction | Quest 3S |
|---|---:|---:|
| 12 layers | 19.82 dB | 139.7 ms |
| **3 layers** | **20.94 dB** | **37.9 ms** |

Better by 1.1 dB and 3.69× faster. The later layers are where DINO builds
semantic invariance, and that is precisely where colour and texture get
discarded — so for putting pixels back, the deep layers were destroying
information the decoder needed.

This cuts the other way for PCA colouring, which wants the semantics the
deep layers add. Depth is a display-mode choice, not a global one. The
decoder must be retrained per depth: features from layer 3 are not features
from layer 12.

Session build is **0.3 s on device with the cache off**, so the plan cache
is not needed for startup after all. Graph optimization and WGSL→SPIR-V for
376 dispatches are simply not slow.

**Two desktop conclusions did not survive contact with the device.**

*256 is not nearly free.* On desktop it cost +15% for +30% tokens; here it
costs **+51%** (85 → 130 ms). Desktop was dispatch-bound, so extra tokens
rode along free; the Adreno is compute-bound, so they cost — superlinearly,
since attention is O(N²). The app uses 224.

*Dispatch count is not the lever here.* Summing the measured matmuls per
layer — `4 × 0.63 + 1.94 + 1.98 = 6.44 ms`, times 12 layers — gives **77 ms
of the 85 ms total**. Matmul is 91% of the frame, and all ~300 non-matmul
dispatches together cost about 8 ms. Fusing RoPE would win a few
milliseconds at most on device, however dominant it looked on desktop.

The real headroom is in the matmul kernel: ~110 GFLOP/s against an Adreno
740 fp32 peak somewhere near 1.5–2 TFLOP/s is roughly **6% of peak**. f16
weights and compute are the obvious first move — Adreno runs fp16 at double
rate, and meganeura already has `parameter_f16` — followed by tiling tuned
for a 64-lane wave rather than NVIDIA's 32.

Weight bandwidth is *not* the constraint: 21.6M params × 4 B = 86 MB per
frame at ~50 GB/s is ~1.7 ms of an 85 ms frame.

Whatever it turns out to be, inference has to run **decoupled from the render
loop**: render at the headset's 72 Hz reprojecting the most recent decoded
frame, and let inference land at whatever rate it achieves. Locking display
to inference rate would be uncomfortable at best.

## Local patches

`../meganeura` carries an uncommitted, upstreamable change that this project
needs: `hf-hub` moved behind a default-on `hub` feature and `tokenizers`
moved to `[dev-dependencies]`. Without it meganeura does not cross-compile
to `aarch64-linux-android`, because `tokenizers`/`onig` drags in a C library
that only the examples ever needed. `[patch.crates-io]` in the root
`Cargo.toml` points at the local checkout until that lands.

## Toolchain

`.cargo/config.toml` hard-codes the NDK paths for
`aarch64-linux-android`, currently NDK **23.2.8568313**, which is fine for
compute. NDK **27.0.12077973** and the API-34 platform are installed for the
camera work: r23 caps at API 31 and lacks `ACameraManager_getTagFromName`,
which is how Meta's vendor tags get resolved.

## Roadmap

1. ~~Unblock the Android build~~ · ~~encoder graph~~ · ~~bench~~
2. ~~PCA colouring~~ · ~~XR loop with async inference~~
3. ~~Measure on device~~ — ~140 ms at 224² in a live VR session
4. ~~Real weights, semantically verified~~
5. ~~Chunked submission~~ so the renderer can interleave
6. **Passthrough camera** — the last thing between this and the actual idea.
   Quest 3/3S, Horizon OS v74+, 1280×960 YUV420 at 60 Hz,
   `horizonos.permission.HEADSET_CAMERA` (grantable via `adb shell pm grant`
   for a POC). Drops in as a `source::FrameSource`. NDK **r27** and the
   API-34 platform are installed for it: r23 caps at API 31 and lacks
   `ACameraManager_getTagFromName`, which is how Meta's vendor tags
   (`camera_source`, `camera_position`) are found. Also needs YUV→RGB and a
   downscale to 224², best done as a compute pass on the shared context to
   avoid a CPU roundtrip.
7. **f16 arithmetic** in the scalar matmul. Storage alone gave 2%; the
   encoder is ALU-bound at ~5% of the Adreno's fp32 peak, and Adreno runs
   fp16 at double rate. Secondary: `matmul.wgsl` uses a [16,16] workgroup
   with 4×4 register tiles and shared-memory padding (stride 33/65) tuned
   for NVIDIA's 32-lane wave; Adreno is 64-lane.
8. A trained conv decoder for a true RGB roundtrip, replacing PCA colour.
9. Fused RoPE — worth a few ms on device, more on desktop, and a reasonable
   meganeura addition (table-driven RoPE also covers YaRN and NTK schemes).
