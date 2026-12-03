# HY4 Decode fusion publication (2026-12-03)

This branch ports the December 2–3 Decode fusion experiments onto
`ea0e8ed6a842e4892c7c2310d3fba92aba5b9170`
(`codex/hy4-decode-bubble-pr-20261202`). It preserves that branch's CPU-wait
overlap and Prefill quantization implementation. It does not copy the older
experimental Draft, Prefill, or runner trees over this base.

## Changes

- Pack Q/K rotary inputs during graph capture and fuse Indexer integer geometry.
- Batch compact C8 reads; gather the raw C8 field directly into CANN's layout.
- Fuse sliding-window selection and attention metadata, plus paged Indexer
  masking and candidate expansion; keep native sorting and Indexer calls.
- Feed fused SwiGLU/MX quantization into dense/shared-expert down projections.
- Enable clamped SwiGLU/MX quantization for eligible HY4 Decode consumers.
  Preserve the existing Prefill gate and helper separately.

Existing capability checks, configuration keys and fallbacks remain. The new
Decode quantization gate requires a consumer, group size 32 and a BF16-exact
clamp limit. No user configuration switch is added.

Dense FFN dispatch also requires `patches/hy4flash-vllm-decode-feedforward.patch`
in the paired vLLM checkout, after the existing HY4 integration patch for
`ba15685ab7f4f5fbed8630bbb7441f8837e76fbe`. It adds the feedforward class hook
while retaining the original default implementation. The companion patch does
not rebind an installation or change service configuration.

## Experimental evidence and limits

The tested experimental runtime is distinct from this publication tree.
Its four-rank steady Decode capture used physical cards 0–3, batch 8 per rank,
and a 3.0000634-second control window after warmup and steady-load confirmation.
All four profiles were parsed. Against an earlier profile on cards 4–7:

| Per-cycle measurement | Earlier | Fusion runtime |
| --- | ---: | ---: |
| Kernel tasks | 11687 | 9134 |
| Target segment including LM head | 69.269 ms | 56.034 ms |
| Whole cycle | 81.863 ms | 68.797 ms |
| Draft segment | 8.428 ms | 8.353 ms |

The target segment is not per-token ITL. Different cards and an earlier baseline
prevent attributing the entire difference to these patches alone.

EvalScope AIME 2026 completed 30/30 correct on the experimental source with
temperature 0.9, top_p 1, top_k -1, 131072-token context capacity and concurrency
16. This used unified Prefill/Decode service with real prompts, not the replay
consumer. Consumer-only routed-expert fusion was therefore outside its coverage.
The prompts were 82–392 tokens; this was not a 128K-input accuracy test. Earlier
long-prompt output differences remain unresolved.

The experimental runtime also has operator-level NPU checks; these do not imply
device acceptance of this newly rebased tree. Publication checks and exact
source hashes are recorded in the local fusion-publication-20261203 delivery.
No NPU workload was started for publication. Existing service bindings remain
unchanged and the experimental NPU allocation was released.

## Provenance

The initial rotary/Indexer sites were traced to Peter's `dc5c653b` implementation
and the later `4911ae6b` move. The main-path experiment explicitly authorized
the additional relevant contributor scope. This port uses the archived stage
baseline/candidate pairs instead of replacing files with the experimental tree.
Conflict adaptations retain the existing PackedC8KV ownership in fia_lengths,
the base's sparse CANN branch and the base's Prefill quantization helper.
