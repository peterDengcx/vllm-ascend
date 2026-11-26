# HY4 Decode candidate after the November 26 revert

This candidate is based on revert commit edc7c505f. It restores the November 25
Decode/Draft implementations with automatic capability and layout selection.
An eight-card PD compatibility run completed on November 26 with 128 successful
requests and no failures. This result does not establish model quality or a
performance improvement against the reverted baseline.

## Configuration

The only HY4 optimization boolean is `hy4flash_dfly_dp_graph` in
`--additional-config`. It defaults to false. Set it to true for local TP1/DP
Draft graphs with FULL_DECODE_ONLY and DFly speculation. Unsupported distributed
layouts retain eager Draft. Supported raw-input preparation is captured with
the Draft body automatically. Explicit eager mode takes precedence.

The former HY4 optimization booleans, environment variables and HY4_* aliases
are removed. Remove them from launch scripts. Removed additional-config names
are rejected instead of silently accepted. Old environment exports have no
consumer. Generic vLLM/Ascend options and Engram storage configuration remain.

Decode fusion, hash preparation, embedding preparation and row staging select
supported paths automatically. Helpers retain shape/device/layout fallbacks.
Native CPU row lookup falls back when its library is absent. CPU tables read
through host gather use pageable storage; mapped Prefill storage retains UVA.
Precise iHC Pre arithmetic is preserved; this candidate does not restore the
historical full native Decode MHC Pre replacement. C8 scaling retains the
established checkpoint contract. Experimental alternative MLA prolog/logit
backends are not selected.

## Dependencies

Use the matching HY4 vLLM source and existing
`patches/hy4flash-vllm-ba15685.patch`. The recorded runtime used CANN 9.3,
torch-npu 2.10.0.post7 and CANN transformer custom operators. These external
binary dependencies are not supplied by this candidate.

For native CPU lookup, compile the packaged source before service startup:

```sh
g++ -O3 -std=c++17 -shared -fPIC -fvisibility=hidden \
  vllm_ascend/models/hy_v4_flash/engram_row_lookup_cpu.cpp \
  -o /tmp/hy4-engram-row-lookup.so
```

After preserving an existing library, install it beside the source as
`engram_row_lookup_cpu.so`. Missing libraries retain normal row preparation.
The optional `VLLM_ASCEND_HY4_MOONCAKE_LOCAL_COMM_RES_DIR` is a per-device
transport descriptor directory, not an optimization boolean. The existing
connector `ascend_local_comm_res_path` configuration remains supported.

## Recorded validation

The completed run used P TP4/DP1 eager on devices 0-3 and D TP1/PCP1/DP4
external load balancing on devices 4-7, with DFly5 and Draft graphs enabled.
All 128 requests produced 1024 output tokens. The configured input length was
131072; the API counted 131093 tokens including the chat template. All four D
ranks recorded Draft capture, raw-input preparation capture and actual replay.
The run had no preemptions and did not collect profiling. CPU checks after the
initialization fix passed 982 tests; checks for the two prerequisite commits
passed 480 tests with 11 skipped.

The missing `use_eager_prefill_rotary` initialization was restored before this
successful run. The later manual launch exposed a separate initialization
failure in upstream `RopeState.prepare_positions`: a plain Python function was
used as a Triton launchable kernel. Its exact trigger in the failed workers
has not been established; the earlier compatibility result does not certify
that failed manual launch.

### Check manual launch source selection

An editable-install `.pth` file can prepend an older checkout even when
`PYTHONPATH` names this candidate. Verify the actual imports in both the API
process and spawned workers. The recorded runtime used an explicit Python
entry that prepended the matching vLLM and Ascend source directories before
importing the CLI. A later manual entry also imports `torch_npu` before vLLM
probes Triton and checks `HAS_TRITON` and RoPE kernel launchability before
loading weights. Parent and spawned-child import checks passed for that entry.
These import checks alone do not establish full model startup or end-to-end
compatibility. Do not silently mix the system CLI, an older editable install
and this candidate.

## Further validation

`examples/hy4flash/serve_decode_external_dp.sh` follows the supplied eight
positional arguments and adds only the Draft graph boolean. Use TP1/PCP1 for
the intended DP4 local Draft layout. Check actual source imports, all four
rank captures, raw-input capture and replay before evaluating the workload.
Compare this candidate against the reverted baseline for outputs, acceptance,
memory and profiler-off latency/throughput. CPU checks do not establish NPU
correctness or performance.

For profiling, first observe real target traffic at steady state on every D
rank. Keep loading, compilation, capture and ramp-up outside the window. Record
per-rank batches and throughput/latency observations, then capture only pure
Decode for three seconds. Stop AISBench immediately after capture and parse
later. An early-stopped N128 load is not a complete performance result.
