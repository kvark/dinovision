# dinovision

DINOv3 inference on Meta Quest, using [Blade](https://github.com/kvark/blade)
for graphics and [Meganeura](https://github.com/kvark/meganeura) for the
network. The camera image is encoded to DINOv3 patch features and those
features are turned back into something viewable, so the wearer sees the
world through a DINO roundtrip.

Status: **encoder runs end to end on desktop; on-device measurement pending
a connected headset.** Nothing is displayed yet.

## Layout

| Path | What |
|---|---|
| `src/dinov3.rs` | The encoder as a meganeura graph, plus config and RoPE tables |
| `src/preprocess.rs` | Image → patch tensor, in the order the folded patch-embedding matmul needs |
| `src/weights.rs` | Binding a HuggingFace checkpoint to graph parameters |
| `src/pca.rs` | Features → RGB: on-device PCA fit, folded into the graph as one matmul |
| `src/inference.rs` | The worker thread that owns the session and publishes feature grids |
| `src/render.rs` | Full-screen view of the coloured grid |
| `src/source.rs` | Where frames come from; the seam the camera slots into |
| `src/bench.rs` | Throughput measurement, shared by desktop and device |
| `examples/preview.rs` | Runs the whole pipeline on desktop and writes a PNG |
| `examples/bench.rs` | Desktop benchmark runner |
| `examples/verify.rs` | Numerics comparison against the HuggingFace reference |
| `android/` | The headless benchmark APK |
| `android-xr/` | The XR application |
| `tools/dump_reference.py` | Produces the reference dump `verify` consumes |

## Running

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

Numerics check (needs `torch`/`transformers`, and DINOv3 is license-gated —
accept it on the model page and `huggingface-cli login`, or pass an ungated
mirror via `--model`):

```sh
python tools/dump_reference.py --out ref/
cargo run --release --example verify -- ref/
```

On device. Needs `cargo-apk`, the `aarch64-linux-android` target, and
`ANDROID_HOME` / `ANDROID_NDK_HOME` set. The headless benchmark:

```sh
cargo apk run --manifest-path android/Cargo.toml --release --no-logcat
adb logcat -v time | grep -E "dinovision|RustStdoutStderr"
```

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
whenever it lands. Locking the display to a 40–60 ms encoder would be
uncomfortable at best.

`blade_graphics::Context` is `Send + Sync`, so an `Arc<Context>` can be
shared. `meganeura::Session` is **not** `Send` — it owns a `CommandEncoder`
holding raw Vulkan handles — so the worker receives the context and builds
its session *in place* rather than being handed one. `tests/threading.rs`
pins this down.

What threading does not fix: both threads submit to the same Vulkan queue,
and a long compute submission can still delay the render submission behind
it. Threading decouples CPU orchestration, not GPU occupancy. If that shows
up as dropped frames on device, the fix is splitting the plan across frames,
which needs meganeura to grow partial execution — `step()` currently submits
every dispatch in one go.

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

### Expectations for the Quest 3

Adreno 740 is not expected to expose `VK_KHR_cooperative_matrix` at all. At
~11% of peak fp32 — the efficiency the same scalar kernel reaches on the
3050 — a ~1.5–2 TFLOP/s Adreno suggests roughly 40–60 ms per encoder pass,
so **15–25 Hz**. Dispatch overhead is worse on mobile, which is exactly why
the RoPE fusion matters. This is the number the APK exists to replace with a
real measurement.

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
`aarch64-linux-android`. Installed here is NDK **23.2.8568313**, which is
fine for compute; the passthrough-camera phase needs **r26+** for the
Camera2 NDK headers at API 34.

## Roadmap

1. ~~Unblock the Android build~~ · ~~build the encoder graph~~ · ~~bench APK~~
2. ~~PCA colouring~~ · ~~XR loop with async inference~~ — skeleton runs
   end to end on desktop; untested on device
3. Measure on device; settle input resolution and inference rate
4. Verify numerics against the reference, then fuse RoPE
5. Passthrough camera (Quest 3/3S, Horizon OS v74+, 1280×960 YUV420 at
   60 Hz, `horizonos.permission.HEADSET_CAMERA`). Drops in as a
   `source::FrameSource`; for a POC the runtime permission prompt can be
   skipped with
   `adb shell pm grant <pkg> horizonos.permission.HEADSET_CAMERA`.
6. A trained conv decoder for a true RGB roundtrip, replacing PCA colour
