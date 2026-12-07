# Adaptive head overlap for dense diffusion attention

This offline experiment compares native Ulysses with an adaptive head split on a single NVLink node.
Both engines use `ulysses_a2a_backend="copy_engine"` and set `VLLM_OMNI_PACKED_QKV=1`. With this transport,
the native baseline uses the grouped Q/K/V CE exchange. A selected split sends the Q, K and V head
slices for each peer through the fixed-chunk CE runner. Both engines receive the same inputs.
The current adaptive full-request route executes eagerly; automatic learn-then-capture is not yet validated.

Enable the runtime policy with `--ulysses-a2a-backend copy_engine --ulysses-overlap-chunks auto`. The worker attaches
one policy to each declared DiT component. An eligible native forward discovers actual layouts. Later real
layers time native attention and candidate uneven splits, including both exchanges and output ownership.
The ranks agree on a choice at a component boundary and keep native attention when evidence is weak.

Completed, agreed decisions persist across requests with the same execution signature. Workspace growth
invalidates views of the old allocation. Frozen layouts retain no sampling events; unseen layouts can
still require preparation and exploration. Up to two minimum-wave head pairs and two wave-efficient
three-group partitions (up to 32 rank-local heads) are tried in six paired rounds.
One three-group candidate retains equal edges; the other can give the leading
calculation more heads and shorten the final return, within the same wave budget.
At equal estimated wave cost, a limited pool keeps both two- and three-group pipelines.
Each candidate has its own adjacent native control of the same signature; pair order reverses.
Whole rotations stay inside a component when its layer count permits it; exhausted
low-confidence retries freeze native fallback across requests. The query-wave estimate generates candidates;
it is not an asserted kernel grid. There is no query-tail split. Spare real layers remain native before
sampling so the host can build launch lead after preparation. Sampling still commits at the next
component boundary, which may wait for device events and one asynchronous rank-MAX reduction.
No probe forward is added, but first-use preparation and slow trial choices have real costs.
One mostly-positive candidate that fails the noise guard may use a single later
confirmation batch with the native/candidate order reversed for each round.
The corresponding round means must pass the original guards;
timing events are reused and a failed confirmation freezes native fallback.

For a supported front prefix whose queries read only replicated prefix KV, the original full-head
prefix attention runs while image inputs are in flight. Only the image-query span is split into head
groups. Prefix Q is read directly, candidate groups share an output slot, and all local staging for
the selected partition uses one BF16 launch. Original causal/full spans and packed document boundaries
remain unchanged. Unsupported prefix dependencies keep native attention.

Producer-validated `[real, pad]` FlashAttention layouts retain their original cumulative lengths and
packed-varlen kernel when heads are partitioned. Masks, multi-document batches, sparse gates,
reference-cache hooks and quantized KV remain outside this experiment. Numerical coverage includes
`tests/diffusion/distributed/test_ulysses_packed_head_overlap.py` on two and four ranks. This is not a
claim that every packed model has an end-to-end speedup. Packed exploratory calls use one KV reduction
per head: a smaller head group must not independently enable split-K during trials. Full-size H3 cases
also check exact native equivalence; other layouts still require numerical validation.
New layouts during capture, compiled attention,
incompatible metadata, and unsupported GPUs use native attention.

## Run

From the repository root, use four NVLink GPUs, BF16 FA3 on SM90 and one of the supplied checkpoints.
The benchmark starts independent native and auto engines through the public configuration. It records the
first full request, repeated warm requests and decoded output hashes for seeds 42, 43 and 44.

```bash
bench=benchmarks/diffusion/head_overlap
export VLLM_OMNI_PACKED_QKV=1
python -m benchmarks.diffusion.head_overlap.benchmark --model "$MODEL" \\
  --config "$bench/qwen_image_21.json" --case qwen21-turbo-1536x1536-steps8-ref2 \\
  --rounds 24 --out "$OUT"
```

Use `wan_t2v.json` for 832×480 at 33 or 65 frames and `wan_i2v.json` for 81-frame image-to-video.
Run the selection and two-GPU transport tests with pytest.

```bash
pytest tests/diffusion/attention/test_ulysses_head_policy.py tests/diffusion/distributed/test_ulysses_ce_overlap.py
```

## Offline wave-boundary experiment

The experimental wave path does not change `--ulysses-overlap-chunks auto`.
Before replacing its online measurements, test the assumptions independently:

```bash
python -m benchmarks.diffusion.head_overlap.calibrate_waves --output "$OUT/calibration"
VLLM_OMNI_PACKED_QKV=1 python -m benchmarks.diffusion.head_overlap.compare_partitions \
  --owned --output "$OUT/core-owned"
VLLM_OMNI_PACKED_QKV=1 python -m benchmarks.diffusion.head_overlap.compare_partitions \
  --output "$OUT/core-borrowed"
pytest tests/diffusion/attention/test_wave_boundaries.py \
  'tests/diffusion/distributed/test_ulysses_packed_head_overlap.py::test_packed_flash_attention_head_partitions[2]'
```

Run the kernel calibration on one allocated SM90 GPU and the core/numerical
checks on two. The calibration uses synthetic BF16 attention, not model
forwards. It records automatic and single-split KV reductions separately,
and tests a three-coefficient wave model on held-out query lengths. The
fixed and tail costs cannot be identified independently from total duration;
the fitted model instead includes a per-wave setup term. These kernel constants
alone do not predict the full pipeline or select a partition.

`wave_boundaries.py` constructs at most four pairs and three three-group partitions
from four wave boundaries. Small pipeline edges may be symmetric or asymmetric;
the smallest legal edge need not minimize the rounded total wave count.
It does not enumerate head combinations or token lengths, or execute
trials. Its schedule is an explicit hypothesis: sequential attention calls
must add their rounded wave costs, even though communication overlaps them.
It does not assume `num_splits=1` makes kernel latency exactly stair-linear.

The complete-core experiment uses the same CE workspace, staging, and output
contract for all partitions. It includes a single-group control, real uniform
two/four-group pipelines, existing candidates, and the constructed candidates.
Native means the existing grouped-QKV CE implementation. `--owned` matches its
output lifetime by copying each candidate result; without it, candidate outputs
are borrowed scratch and only candidate-to-candidate differences isolate head
partitioning. Eager and graph timings use alternating execution orders and the
maximum elapsed time across ranks, with 5 discarded and 20 measured cycles.
This is an attention-core experiment, not an end-to-end model benchmark.

### Baselines and attribution

Keep transport/layout improvements separate from head partitioning. The core
benchmark already executes the following controls on the same inputs:

| Arm | Execution | What the comparison measures |
| --- | --- | --- |
| Native | Existing permute/grouped-QKV CE, no head split | Original baseline |
| Common single | The shared CE executor with all local heads in one group | Transport, staging and output-layout changes without head splitting |
| Common uniform 2 | The same executor with two equal head groups | Two-group pipeline relative to common single |
| Common uniform 4 | The same executor with four equal head groups | Four-group pipeline relative to common single |
| Predicted | Frozen-profile decision made before core measurements | Selection versus native, common single and fixed uniform controls |

Report each arm's absolute latency, reduction versus native, and reduction
versus common single. The native-to-common-single difference is not head-overlap
benefit. The predicted-to-common-single difference isolates the additional
partitioning choice only when staging and prefix coverage match. All policy plans
use fused staging, and validated independent prefix-query layouts retain common
single-group execution. Partitioning must beat both unsplit paths by the frozen
noise margin; native transport savings cannot pay that margin. Do not add percentages whose
denominators differ. A predicted native fallback uses the native measurement;
this does not measure runtime selector overhead.

For full-model tests, also retain the public fixed `chunks=2/4` modes as legacy
controls when they execute actual splits. Unsupported joint-KV, packed or graph
layouts must be reported as unsupported/fallback, not as uniform-pipeline
measurements. If the legacy and common arms resolve to the same execution path,
label that equivalence rather than inventing two independent treatments.
The common uniform core controls above bypass runtime admission checks solely
for numerical/performance ablation; they do not establish public CLI support.

Use the same output ownership, graph setting, quantization, VAE parallelism,
inputs and seeds across arms. Keep first-request/calibration cost separate from
steady-state timing. A full-model result requires both an execution-path check
and repeated unprofiled requests; synthetic core results cannot fill that row.

Packed correctness compares both the native automatic KV split and an explicit
single-split reference. A native output exchange may reuse the symmetric input
buffer, so each reference gets a fresh input exchange. Exact equality with the
single-split reference does not establish exact equality with native automatic
dispatch. Kernel absolute error alone cannot establish selection accuracy:
shared errors can cancel when comparing candidates. Check predicted differences,
actual regressions, and distance from the measured best candidate separately.
Unknown hardware/layouts have not been validated by this experiment.

### Select from frozen warmup coefficients

The independent predictor experiment implements synthetic calibration followed
by metadata-only selection. It does not replace runtime `auto` or add a server
startup hook. Run both commands on two allocated GPUs:

```bash
VLLM_OMNI_PACKED_QKV=1 python -m benchmarks.diffusion.head_overlap.calibrate_pipeline \
  --attention "$OUT/calibration/measurements.json" --output "$OUT/pipeline"
VLLM_OMNI_PACKED_QKV=1 python -m benchmarks.diffusion.head_overlap.compare_partitions \
  --owned --cost-profile "$OUT/pipeline/profile.json" --output "$OUT/predicted"
pytest tests/diffusion/attention/test_wave_cost.py
```

Calibration fits the attention wave coefficients from query lengths 1024, 4096
and 9216. Independent synthetic probes fit transfer, staging, and output-copy
costs. Attention-free one/two/three-group controls estimate the remaining fixed
and per-group executor costs, including signal/join and copy interactions; they
do not establish a causal breakdown of synchronization overhead. Short probes
repeat twenty operations inside one graph replay to reduce host launch gaps.
No complete attention-core candidate measurements enter calibration.

`wave_cost.py` predicts the sequential attention/input/output stream schedule
using the frozen profile. Each rank logs `PREDICTED_BEFORE_CORE` and checks
agreement before executing a correctness reference or complete-core candidate.
The later candidate measurements only evaluate that frozen decision. Results
separate predicted selection, measured gain, and regret versus the measured
best candidate; the latter is an offline oracle, not an automatic selection.

The initial profile covers batch-one BF16 D128, 16 rank-local heads, USP2, graph
replay, the recorded GPU/backend versions, queries 1024–9216, and replicated
KV prefixes up to 4161. Unknown configurations retain native attention. The
selection pool includes native, the optimized single group, and at most seven
wave-boundary partitions; an unsplit fallback wins when incremental savings do not exceed
the calibration noise guard. This guard does not bound model error or guarantee
no regressions. Validation additionally covers queries 2048/3072/6144/8192 and
out-of-domain prefix/head layouts. It records eager timings separately but the
profile selects only for graph replay.

Calibration has real startup cost. `io_calibration_wall_s` excludes process
imports, device initialization, and the separate attention sweep; it is not
total cold-start latency. Full-request, first-request, and other backend/layout
acceptance remain necessary before connecting the predictor to runtime auto.

### Frozen-policy full-model experiment

`frozen_selector.py` consumes the runtime's validated attention signature. It
does not inspect model names or resolution labels, execute candidate forwards,
or update coefficients from requests. The optional selector hook reuses the
existing layout agreement, workspace preparation and graph lifecycle, prepares
only the chosen partition, and allocates no sampling events. Discovery still
uses the first real component call; workspace preparation and graph capture
have first-use costs.

The explicit benchmark worker extension
`benchmarks.diffusion.head_overlap.frozen_worker.FrozenWorker` loads a frozen
bundle from `HEAD_OVERLAP_CALIBRATION`. `HEAD_OVERLAP_EXPERIMENT` chooses
`single`, `uniform2`, `uniform4`, or `auto`. These arms use the CLI's `auto`
entry point with this extension; they are not changes to ordinary serving's
public auto or fixed-chunk policies. Ordinary serving never imports the
extension. The fixed controls and predictor share the same executor.

The packed bundle can be created without model weights:

```bash
python -m benchmarks.diffusion.head_overlap.calibrate_packed \
  --dense-profile "$OUT/calibration/profile.json" --output "$OUT/packed-calibration"
python -m benchmarks.diffusion.head_overlap.compare_partitions \
  --packed --owned --cost-profile "$OUT/packed-calibration/profile.json" \
  --output "$OUT/packed-validation"
```

Packed calibration measures native contiguous output and common strided direct
output separately, including the backend's KV reduction choice. The initial
domain remains BF16/D128/batch-one/USP2 on the recorded SM90 GPU and backend
versions, with at most 28 rank-local heads and 65536 packed rows. Dense profiles
retain their own length and prefix domains. Validated independent prefix-query
layouts keep the common single group without extrapolating suffix-only costs.
Other nonempty prefix-query layouts remain native. An uncalibrated
attention signature also stays native; it never starts online trials.

For Qwen full-model comparisons, pass the bundle as `--cost-profile` to
`benchmark_graph_http.py` and compare `base`, `chunk2`, `chunk4`, `common`,
`uniform2`, `uniform4`, and `predicted`. Keep `--profile` absent for latency
measurements. This harness records 5 warmup and 10 measured fixed-input HTTP
requests, first-use latency, output hashes, source/profile identity, and graph
settings. For other models the same extension can be supplied to the ordinary
CI benchmark runner. Eager model experiments using graph-calibrated GPU costs
are transfer tests; they do not establish that host overhead is modeled.

### Concurrent attention in the frozen selector

The experimental selector can return `HeadPartition(widths, concurrent=True)`.
The strategy includes both head widths and scheduling; widths alone do not
describe a concurrent plan. The rank agreement includes that flag before any
workspace rendezvous. Ordinary serving's online policy is unchanged.

Candidate construction adds the first head count above one SM wave and a
matching three-group partition. For eight local heads, 72 query tiles and 132
SMs this admits `2+4+2`, without a model or resolution lookup. Serial and
concurrent schedules are scored separately. Parallel predictions require
independent `concurrent_attention` and `protocol_concurrent` coefficients;
without them the existing serial profile remains valid. Incremental splitting
must beat both native and common single-group costs by the greater of the
noise and held-out model-error margins.

The executor retains the existing staging, peer-copy, and output layout. It
prepares at most three workspace-owned FA streams and two untimed events before
capture, verifies that they do not alias transport streams, forks after staging,
and joins all output returns and the final local copy. Candidate views reuse
these resources; creating streams per partition can wrap the CUDA stream pool
and accidentally serialize FA with a copy stream. No grid-size change is made.

The selected partition is frozen before the one final graph capture. Replay
does not invoke the Python selector, record timing events, try another split,
or allocate streams. First-use discovery, resource preparation, independent
calibration, and capture still have measurable costs. The formula is a model,
not a guarantee of a GPU scheduling order or absence of regressions. Validate
held-out attention primitives, complete-core residuals, fresh graph inputs,
rank agreement, and full requests before promoting a profile.

## Historical measurements

The original four-L20X SP4/VAE4 experiment used FP8 DiTs and BF16 FA3. Relative to packed-QKV native CE,
the measured steady-state latency reductions were 3.01% for Qwen 1536² with two references, 3.84% for
2048² with one, and 3.25% / 2.28% for Wan T2V at 33 / 65 frames. Wan I2V at 81 frames regressed 12.69%
over 18 rounds including a 24 s outlier and improved 2.33% on an independent 36-round repeat.
Qwen 1024² with two references fell back to native and measured 0.43% slower over 24 rounds.
These results predate the current upstream transport and native runtime integration. The original report includes all
shapes, first-request timings, paired intervals and individual observations.
[Historical experiment and request data](https://github.com/Bounty-hunter/vllm-omni/blob/34e7f98434bf70d3f5b12d7ab4579d98fa798fab/benchmarks/diffusion/head_overlap/QUERY-TAIL-RESULTS.md)
