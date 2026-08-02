# Audit record for the Meganeura case study

Date: 2026-08-02 (America/Los_Angeles)

## Decision

The historical DinoVision report is not admissible as paper evidence. Its
headline reconstruction value came from six training examples, its device
benchmark selected the minimum observation after one warmup, and its DINOv3
graph contained a silent LayerScale layout error. All weights and timings from
that graph are invalid.

The replacement evidence is generated only by the frozen protocol in
[`README.md`](README.md). Valid results and their interpretation live in the
paper-facing [`../REPORT.md`](../REPORT.md); weights, raw records, source
provenance, and independently regenerated summaries live in the
[Hugging Face artifact](https://huggingface.co/mad-bot/dinovision). This file
keeps the rejection trail and deliberately does not repeat those results.

## Rejected evidence

| Historical evidence | Audit finding | Disposition |
|---|---|---|
| Decoder PSNR | The trainer averaged a diagnostic strip of six cached training images. There was no held-out split, per-image record, or seed replication. | Replaced by all images in Imagenette's upstream validation split, exact manifests, per-image metrics, and three independently initialized decoders. |
| DINOv3 correctness | A `[tokens, hidden]` residual was passed directly to Meganeura's NCHW-flat `mul_per_channel`. Only the first token received the intended hidden-coordinate LayerScale update. | The graph now transposes to `[hidden, tokens]`, flattens, applies the hidden-channel gain, and transposes back. Exact-shape CPU tests and an independent Torch/Transformers reference are mandatory. |
| Isolated Quest timings | One warmup and a minimum-of-samples statistic confounded clock ramp with throughput. Process and headset state were not controlled. | Replaced by at least five warmups, 20 retained synchronized samples, raw observations, and three fresh processes with state snapshots. |
| Live XR “inference Hz” | Completions from two asynchronous eyes were combined; raw-camera mode still submitted hidden inference. | Each eye is recorded independently, worker latencies are retained per completion, and raw-camera mode bypasses model submission. |
| 240-pixel, f16, and operation-share conclusions | These were microbenchmark observations or extrapolations, not matched end-to-end experiments or a deployed-graph profile. | Excluded from the paper. The benchmark sweep remains diagnostic evidence only. |

Invalid pre-fix runs are retained locally for forensic comparison and are
excluded from every staging input. The Hub validator permits only the three
post-fix decoder hashes and fails if the gated base checkpoint, dataset images,
private headset captures, or unrecognized binary payloads appear.

## Root-cause lesson for Meganeura

`Graph::mul_per_channel` documents flat NCHW data and a per-channel gate, but
the audited Meganeura revision does not validate the input element count,
channel/spatial product, or gate length at graph construction. Its compiler
also derives the dispatch length from the first shape coordinate. That
combination allowed an invalid two-dimensional layout to execute and still
produce plausible images.

DinoVision now obeys the documented contract and tests the exact deployed
shape. A separate Meganeura hardening change should assert rank, flattened
element count, channel divisibility, spatial extent, and gate length so the
same mistake becomes a construction-time error. This is a reusable framework
lesson, not a reinterpretation of the corrected measurements.

## Admission gates

Paper evidence is admitted only when all of the following are bound to one
immutable source and weight set:

- complete three-seed held-out quality records with a preselected deployment
  seed;
- independent encoder agreement at embedding, first-layer, deployed-depth,
  and full-depth checkpoints;
- byte-identical short seeded replay as a deterministic-path smoke test;
- checked Android API-34 builds of the native benchmark, evaluator, and XR
  APK;
- fixed-frame host/Quest tensor agreement before any device timing;
- isolated multi-process measurements and a live-worn, non-monotonic
  submission-chunk sweep with battery, thermal, wake, wear, and display-state
  snapshots;
- clean public DinoVision and Meganeura revisions with Cargo-resolved Blade
  provenance.

Host training time is never admitted from these runs: the machine was
interactive and experienced recorded suspension gaps. Optimization quality is
step-controlled and remains usable; wall-clock throughput does not.

## Known non-blocking diagnostic

Numerical tests pass, but the resolved Blade Vulkan setup emits two
device-creation validation diagnostics in a debug host context. They are
tracked separately because they neither explain nor invalidate the corrected
Meganeura tensor results. They should not be hidden or presented as a clean
validation-layer run.
