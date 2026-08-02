# Integrating DinoVision into the Meganeura paper

This guide targets Meganeura `main` at `bf631cc`, which includes the Android
and submission-chunk changes merged by
[Meganeura PR #136](https://github.com/kvark/meganeura/pull/136). Recorded
DinoVision binaries and its Cargo lock remain frozen at the pre-merge
implementation commit `d44803d` for exact evidence provenance. Between that
revision and `bf631cc`, the only `Cargo.toml`/`src` change is API documentation
in `src/runtime.rs`; the scheduling implementation is unchanged. Cite the
merged commit for the paper implementation and retain `d44803d` with the Hub
artifact for experimental provenance. This guide intentionally does not repeat
results: the merge-ready prose and tables live in `paper-section.tex`, while
interpretation remains in `REPORT.md` and machine-readable evidence in the
public Hugging Face artifact.

## Recommended placement

Insert `paper-section.tex` at the end of **Results / Functional
train-to-deploy check**, after the deterministic two-class checkpoint test and
before **End-to-end performance**. The small test remains valuable as a fast,
deterministic unit gate. DinoVision then supplies the application-scale
closure: a nontrivial decoder is trained on one Vulkan GPU, loaded beside a
transformer on another vendor's Android GPU, and run inside a renderer-sharing
OpenXR application.

Copy `paper-references.bib` into Meganeura's bibliography. The fragment uses
the paper's existing `\system{}` and `\code{}` macros and `booktabs` package.

## Claims to keep separate

- DinoVision is an application/integration result for RQ3, not another cell in
  the matched Meganeura/PyTorch performance-portability matrix.
- Training runs on the NVIDIA host. The Quest performs inference. This does
  not satisfy the paper's proposed on-device personalization experiment.
- Isolated native latency is synchronized graph execution. Live worker
  latency includes application orchestration, but neither is
  capture-to-photon latency.
- The decoder-only batch training graph and joined batch-one deployment graph
  are not identical. They share the decoder builder and parameters, IR,
  compiler, memory planner, and runtime.
- Held-out reconstruction quality establishes that training produced a useful
  nontrivial model. It is not a DINOv3 task-quality claim.

## Small edits in the parent paper

The abstract can add one sentence after the deployment-closure sentence:

> A physical Android XR case study carries a Meganeura-trained decoder from an
> NVIDIA host into a live Adreno/OpenXR application and measures its
> interference with rendering.

In the fourth contribution bullet, add “and a physical Android XR
train-to-deploy case study” after “deployment closure.”

The **What an edge demonstration should prove** paragraph currently describes
on-device gesture-head training and ends by saying no physical device has been
evaluated. Replace that ending with:

> DinoVision evaluates the preceding host-to-edge boundary on a physical
> Quest: a host-trained decoder is checkpointed and deployed through the same
> compiler/runtime in an application that shares the graphics queue. It does
> not update parameters on the headset, so on-device adaptation and its memory
> budget remain future work.

Likewise, replace the limitations sentence that conditionally excludes all
Android evaluation with:

> Android is represented by the DinoVision physical-device case study, not by
> a matched PyTorch/Meganeura matrix cell; it therefore supports deployment and
> co-tenancy claims but contributes no value to the paper's aggregate
> performance-portability metric.

Finally, add the DinoVision source and model artifact to **Artifact
Availability**. Link rather than copying their contents:

- source: `https://github.com/kvark/dinovision`
- weights and evidence: `https://huggingface.co/mad-bot/dinovision`

## Space-saving order

If the paper is tight on space, retain the cross-implementation correctness
table and the live co-tenancy table. Move the seed-level quality rows and full
isolated workload table to the artifact, leaving their aggregate values in
one sentence. Do not cut the graph-boundary caveat or the statement that
training is host-side; those are necessary for the systems claim to remain
accurate.
