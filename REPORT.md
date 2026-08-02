# DinoVision: a Meganeura train-to-deploy case study

## Merge recommendation

**Status: evidence-complete; recommend merging after the public artifacts are
published.** The corrected host-training, held-out-quality,
independent-reference, determinism, Android-build, fixed-frame Quest
correctness, isolated benchmark, and live OpenXR gates pass. Historical
headset numbers remain inadmissible because they used an incorrect encoder
graph and a biased timing statistic.

This experiment is strong paper evidence for a narrow systems claim:

> Meganeura trains a nontrivial image decoder through its graph autodiff and
> Adam path on an NVIDIA Vulkan host, then instantiates that decoder beside a
> frozen transformer through the same compiler and Vulkan runtime in an
> Android XR application that shares Blade's graphics context and queue.

This is evidence of stack breadth and deployment closure. It is not a matched
PyTorch benchmark, an on-device-training result, a zero-copy camera pipeline,
or a capture-to-photon measurement.

No additional training or headset run is needed for that claim. The clean
DinoVision revision and verified Hub artifact are public, and
[Meganeura PR #136](https://github.com/kvark/meganeura/pull/136) is merged at
`bf631cc`. Preserve the frozen evidence revisions when citing the experiment.
The Blade device-creation diagnostics described below must be fixed before
making a validation-clean claim. Multiple devices, scenes, or users would be
new work only if the paper broadens the result into a general
mobile-performance, universal chunk-count, or perceptual-comfort claim.

## System boundary

DinoVision center-crops and resizes an RGB frame to 224 by 224, executes the
first three layers of DINOv3 ViT-S/16, rearranges the 14 by 14 grid of
384-dimensional patch tokens, and decodes it back to RGB. Only patch tokens
enter the decoder.

| Component | Training host | Quest application |
|---|---|---|
| DINOv3 encoder | Frozen; run once per corpus image to cache features | Joined to the decoder in one batch-one inference graph |
| RGB decoder | 2,012,547 parameters; batch-eight Meganeura training graph with autodiff and Adam | Same builder and serialized parameters; forward only |
| Compiler/runtime | Meganeura graph compiler and Vulkan runtime | Meganeura graph compiler and Vulkan runtime |
| GPU integration | Dedicated compute context | Meganeura and Blade share one Vulkan context and queue |

Training and deployment are not literally the same complete graph. Training
optimizes a decoder-only batch graph over cached encoder features; deployment
compiles a joined batch-one encoder/decoder graph. The decoder definition,
learned parameters, graph operators, compiler, memory planner, and runtime are
shared across that boundary.

The decoder upsamples 14 to 28, 56, 112, and 224 pixels while reducing
channels from 384 through 256, 128, 64, and 32. Its convolution kernels total
1.142 GMAC at batch one. Combined with the three-layer encoder, the deployed
graph totals 2.359 GMAC, excluding non-MAC operations that remain present in
the measured execution.

## Correctness before performance

The audit found a silent layout error in the initial DINOv3 implementation.
A `[tokens, hidden]` residual branch was passed directly to Meganeura's
NCHW-flat per-channel multiplication. Only the first token received the
intended hidden-coordinate LayerScale update, yet downstream reconstructions
remained visually plausible.

The corrected graph transposes the branch to `[hidden, tokens]`, flattens it,
applies hidden-channel gains with tokens as the spatial extent, then restores
the original layout. Exact-shape GPU/CPU tests cover attention and LayerScale.
All weights and measurements produced by the faulty graph are rejected in
[`experiments/AUDIT.md`](experiments/AUDIT.md).

An independent Torch/Transformers implementation consumes the same normalized
f32 input and upstream checkpoint. Predeclared thresholds are relative output
L2 at most 0.01, CLS cosine above 0.999, and every patch-token cosine above
0.999.

| Encoder checkpoint | Relative L2 | CLS cosine | Worst patch cosine |
|---:|---:|---:|---:|
| embeddings + final norm | 0.000001 | 1.000000 | 1.000000 |
| 1 layer | 0.000781 | 1.000000 | 0.999989 |
| 3 layers (deployed) | 0.001403 | 1.000000 | 0.999995 |
| 12 layers | 0.002253 | 0.999998 | 0.999995 |

This failure also exposes a Meganeura API-hardening opportunity:
`mul_per_channel` documents flat NCHW data but does not reject inconsistent
rank, element count, channel/spatial product, or gate length at graph
construction. DinoVision now obeys and tests that contract; an upstream shape
assertion would turn this class of semantic error into an immediate failure.

## Host training and held-out quality

Three independent decoder initializations use the same class-balanced 2,500
image prefix of Imagenette's training split and 12,000 batch-eight Adam
updates. Seed 0 was selected for deployment before validation; seed 1 later
scored highest, so the deployed artifact was demonstrably not selected as the
best replicate. Every seed is evaluated on all 3,925 upstream validation
images, retaining per-image MSE, MAE, PSNR, and RGB SSIM.

| Aggregate over three seeds | Mean +/- sample SD |
|---|---:|
| Global validation PSNR | 21.86 +/- 0.11 dB |
| Median-image PSNR | 22.45 +/- 0.12 dB |
| Median RGB SSIM | 0.6405 +/- 0.0076 |
| Median MAE | 0.04672 +/- 0.00070 |

The aggregate covers 11,775 reconstruction executions, with the same held-out
images reused across seeds. A short, fresh 20-update replay also produces
byte-identical decoder files in two runs; this is a deterministic-path smoke
test, not a substitute for repeating the full quality matrix.

Host training wall time is excluded. The machine was interactive and each
replicate contains a recorded suspension or scheduling gap. Optimization is
step-controlled, so the quality result remains usable; the elapsed times do
not support a training-throughput claim. Full seed records, exact manifests,
weights, hashes, and generated summaries live in the
[Hugging Face artifact](https://huggingface.co/mad-bot/dinovision) rather than
being copied here.

## Physical Android gate

The checked Android bundle contains the native fixed-input evaluator, focused
benchmark, and OpenXR APK. Before timing is admitted, the host and Quest run
one public synthetic RGB frame with identical encoder and preselected decoder
weights. The comparison retains preprocessed patches, full encoder output,
spatial decoder input, and reconstruction.

| Tensor | Relative L2 | Cosine | Worst row cosine | Result |
|---|---:|---:|---:|---|
| Patches | 0 | 1.000000000 | -- | pass |
| Encoder output | 0.001059 | 0.999999441 | 0.999973147 | pass |
| Spatial decoder input | 0.001063 | 0.999999438 | -- | pass |
| Reconstruction | 0.000457 | 0.999999938 | -- | pass |

### Isolated submission cost

The native benchmark executes the deployed three-layer encoder/decoder graph
with deterministic synthetic parameter values; dispatches are data
independent. It retains 20 synchronized samples after five warmups in each of
three fresh processes. The headset is awake and unworn, and state is captured
before and after every process. Chunk order is fixed in advance as 4, 16, 1,
12, 2, 8 to expose time drift.

| Submission chunks | Pooled median [IQR] (ms) | Process medians [min, max] (ms) | Cost vs. 1 chunk |
|---:|---:|---:|---:|
| 1 | 96.78 [96.02, 97.41] | 96.78 [96.39, 97.07] | baseline |
| 2 | 100.79 [99.78, 101.46] | 101.06 [100.14, 101.17] | +4.1% |
| 4 | 105.76 [104.75, 107.49] | 105.72 [104.66, 108.81] | +9.3% |
| 8 | 108.25 [107.33, 109.99] | 108.19 [108.04, 108.89] | +11.9% |
| 12 | 112.91 [112.06, 114.43] | 112.91 [112.91, 113.19] | +16.7% |
| 16 | 114.68 [113.67, 115.48] | 114.54 [114.52, 114.96] | +18.5% |

Chunking has a monotonic isolated cost in this implementation: splitting the
same graph into 16 submissions adds 18.5% to synchronized execution time.
That cost is the price of creating more queue-interleaving opportunities; it
does not predict the live optimum by itself.

### Live graphics co-tenancy

The OpenXR sweep loads the published weights and uses two asynchronous eye
workers sharing Blade's Vulkan queue. It runs each chunk count for 90 seconds
in the same predeclared order with inference interval zero. The first two
five-second windows are discarded per cell, leaving 16 windows and about 81
seconds per setting. All 12 before/after snapshots recorded an awake, worn
headset and thermal status 0; maximum reported GPU temperature was 63.9 C.
Render submissions are application submissions, not compositor/display rate;
worker latency is not capture-to-photon latency.

| Chunks | Render submissions (Hz) | Lower-eye updates (Hz) | Worker latency median [IQR] (ms) |
|---:|---:|---:|---:|
| 1 | 10.83 | 5.99 | 149.51 [148.37, 150.99] |
| 2 | 12.87 | 6.51 | 119.25 [118.73, 119.84] |
| 4 | 12.07 | 6.06 | 129.69 [128.11, 142.42] |
| 8 | 12.70 | 6.37 | 128.94 [127.26, 130.13] |
| 12 | 12.61 | 6.33 | 131.57 [126.65, 134.12] |
| 16 | 11.87 | 5.94 | 143.37 [140.24, 145.27] |

Two chunks is the best observed co-tenancy setting: relative to one chunk, it
raises render submission rate by 18.8% and the lower-eye update rate by 8.7%,
while reducing median worker latency by 20.2%. More chunking is not
monotonically better; at 16 chunks, isolated overhead dominates and the
lower-eye rate falls slightly below the one-chunk result. The result therefore
supports submission chunking as a tunable scheduling control, not two chunks
as a device- or model-independent optimum. The application selects the upper
bound; the current runtime partitions ordered compiler barrier groups evenly
by count and neither estimates their duration nor observes renderer latency.

## What the case study can and cannot support

DinoVision supports these Meganeura claims:

- the IR and compiler cover a truncated ViT with prefix tokens, axial RoPE,
  attention, LayerNorm, GELU, LayerScale, and residuals, plus a convolutional
  upsampling decoder;
- Meganeura differentiates and optimizes that decoder with Adam on an NVIDIA
  Vulkan device without training or exporting it through PyTorch;
- the serialized decoder executes through Meganeura on an Android Adreno
  device;
- Meganeura sessions embed in a Blade/OpenXR application and expose submission
  chunking as a measurable compute/graphics co-tenancy control.

The experiment does not support a PyTorch-on-Android speedup, on-device
adaptation, quantitative headset-camera quality, zero-copy integration,
capture-to-photon latency, or general DINOv3 task quality. The camera path
still performs CPU conversion, patchification, explicit transfers, readback,
smoothing, and renderer upload. Stereo comfort and perceived stability remain
single-user observations.

Numerical host tests pass, but the resolved Blade Vulkan setup emits two
device-creation validation diagnostics in the exact GPU tests: one missing
parent extension and one extension-dependency chain. They do not explain the
retained tensors, but the stack must not be described as validation-clean.

## Paper and artifact handoff

[`experiments/paper-section.tex`](experiments/paper-section.tex) is the
merge-ready fragment; [`experiments/PAPER_INTEGRATION.md`](experiments/PAPER_INTEGRATION.md)
places it after Meganeura's functional train-to-deploy check and before the
matched performance results. The small deterministic classifier remains a
fast unit gate; DinoVision supplies the application-scale host-to-Android
closure.

Repository responsibilities are intentionally separated:

- this report owns interpretation, admissible claims, and paper-facing tables;
- [`experiments/README.md`](experiments/README.md) owns the frozen protocol,
  while [`experiments/AUDIT.md`](experiments/AUDIT.md) owns rejected evidence;
- [Hugging Face](https://huggingface.co/mad-bot/dinovision) owns weights, raw
  records, hashes, manifests, exact provenance, and generated summaries;
- the root [`README.md`](README.md) is only the implementation/developer guide.

The gated DINOv3 checkpoint, dataset photographs, and private headset captures
are not redistributed. DinoVision source is MIT-licensed; the decoder is
distributed conservatively under the included DINOv3 terms with the required
notice and acknowledgment.
