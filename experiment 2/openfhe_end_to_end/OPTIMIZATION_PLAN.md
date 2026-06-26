# OpenFHE Experiment Optimization Plan

Date: 2026-06-08

## Current Workstation

| Item | Value |
| --- | --- |
| CPU | 12th Gen Intel(R) Core(TM) i5-12600KF |
| CPU cores / threads | 10 cores / 16 logical threads |
| Memory | 63.84 GB total, about 42.73 GB available during probe |
| GPU | NVIDIA GeForce RTX 4060, not used by OpenFHE CKKS C++ path |
| OpenFHE build | MSYS2/MinGW64, GCC 15.2.0, CMake 4.3.0 |
| OpenFHE install | `F:/crypto/TenSEAL-main/openfhe-development/install-mingw64` |
| Disk free on F: | about 608 GB |

Current validated one-sample OpenFHE end-to-end timings:

| Model | Match | RMSE | Total time |
| --- | ---: | ---: | ---: |
| Square x1 | 1 | 3.736e-07 | 15.964s |
| Square x2 | 1 | 1.489e-06 | 134.891s |
| Cheb+Square x2 | 1 | 5.043e-07 | 132.848s |

Current implemented project-speed optimization:

- `Square x2` and `Cheb+Square x2` now keep model weights in generated C++
  headers but load selected samples from runtime text files.
- The batch runner builds only the active OpenFHE target.
- One OpenFHE process now runs a whole sample batch, reusing CKKS context,
  secret/public keys, multiplication keys, rotation keys, and sum keys.
- This removes per-sample recompilation and per-sample process/key setup from
  the 100/1000-sample route.

Validated check after this change:

| Model | Samples | Match rate | RMSE | Total time |
| --- | ---: | ---: | ---: | ---: |
| Square x2 | 1 | 1.0000 | 1.488e-06 | 465.974s |

The measured single-sample wall time is higher in the sandboxed MSYS2 run than
the earlier standalone baseline, but the new path is the correct execution
shape for large batches because it avoids generating enormous 1000-sample C++
headers and avoids rebuilding/restarting for each sample.

For the two-convolution models, the current direct 1000-sample estimate is about
37 hours per model. The following plan is designed to make the experiment
publishable and less wasteful before attempting large batches.

## Optimization Goal

Primary goal:

- Keep the OpenFHE end-to-end path fully encrypted between input encryption and
  final logits decryption.
- Preserve the current numerical reliability target: prediction match and RMSE
  around `1e-6` on sampled cases.
- Reduce two-convolution runtime enough to run 10/50/100-sample stratified
  checks.

Secondary goal:

- The user has chosen to skip staged stability testing and run `100 -> 1000`
  directly once the 100-sample gate passes.

## 1. FC1 Packed Matrix Plan

Current FC1 bottleneck:

- `Square x2`: about `48.383s`
- `Cheb+Square x2`: about `45.621s`

Current implementation:

- Keeps Conv2 outputs as 16 ciphertexts.
- For each of 64 hidden units, applies per-channel plaintext masks and
  `EvalSum`.
- This is reliable but repeats many mask multiplications and summations.

Recommended packed plan:

1. Pack all Conv2 outputs into one logical activation layout:

   ```text
   channel 0: slots 0..48
   channel 1: slots 49..97
   ...
   channel 15: slots 735..783
   ```

2. Replace per-hidden `EvalSum` loops with a diagonal/BSGS matrix-vector
   strategy:

   ```text
   y = W x + b
   x length = 784
   y length = 64
   ```

3. Compute multiple hidden units per ciphertext block.

   Suggested first block size: `8 hidden units`.

   Rationale:

   - 64 outputs become 8 output blocks.
   - One block can reuse rotations and masks across 8 hidden units.
   - Memory pressure stays manageable on 64 GB RAM.

4. Cache plaintext masks for each block.

   The masks are model constants. Generate them once per run, not inside each
   sample loop.

Expected impact:

- This should primarily reduce `FC1` time.
- Conservative target: `45-48s -> 15-25s`.
- Aggressive target after BSGS tuning: `45-48s -> 8-15s`.

Implementation order:

1. Add a plaintext-equivalent packed FC1 validator.
2. Implement encrypted packed FC1 for `Square x2`.
3. Compare logits/RMSE against the current reliable implementation on the same
   sample.
4. Reuse the same FC1 code for `Cheb+Square x2`.

## 2. Conv2 Rotation/Mask Merge Plan

Current Conv2 bottleneck:

- `Square x2`: about `67.868s`
- `Cheb+Square x2`: about `67.255s`

Current implementation:

- Precomputes 25 rotations per input channel.
- For each output channel, input channel, and kernel position, applies a
  plaintext mask and accumulates.
- This is easy to audit but repeats work for every output channel.

Recommended merge plan:

1. Group by rotation offset first.

   Instead of:

   ```text
   for output_channel:
     for input_channel:
       for kernel_offset:
         rotate/mask/add
   ```

   Use:

   ```text
   for input_channel:
     for kernel_offset:
       rotated = rotate(input_channel, offset)
       for output_channel_group:
         apply group mask
   ```

2. Precompute and cache all Conv2 plaintext masks:

   ```text
   mask[output_group][input_channel][kernel_offset]
   ```

3. Pack output channels in groups.

   Suggested first group size: `4 output channels`.

   Rationale:

   - 16 Conv2 output channels become 4 groups.
   - Reduces repeated traversal and some mask setup overhead.
   - More aggressive group size 8 may increase memory and slot-placement
     complexity.

4. Avoid regenerating masks inside sample loop.

   The only sample-dependent values are ciphertexts, not weights/masks.

Expected impact:

- Conservative target: `67s -> 35-45s`.
- Aggressive target after output-channel grouping: `67s -> 20-35s`.

Implementation order:

1. Keep current Conv2 as reference.
2. Add `openfhe_square_x2_e2e_fast_conv2` variant.
3. Run both on dataset index `5422`.
4. Accept the fast variant only if:

   ```text
   prediction_match = 1
   RMSE <= 1e-4
   ```

## 3. Parallel Sample Plan

Hardware constraints:

- CPU: 16 logical threads.
- RAM: 64 GB total, about 43 GB available during probe.
- OpenFHE is CPU-heavy and memory-heavy.

Do not start with 4+ workers. Each process creates its own context, keys,
plaintext masks, and ciphertexts.

Current code chooses batch reuse first rather than multi-process parallelism:
one process per model, many samples per process. This is safer for memory and
better for the immediate `100 -> 1000` project route. Parallel chunking can be
added later if the 100-sample run shows that memory remains comfortable.

Recommended schedule:

| Stage | Workers | Samples | Purpose |
| --- | ---: | ---: | --- |
| A | 1 | 3 | Check stability and per-sample memory |
| B | 2 | 10 | First parallel smoke test |
| C | 2 | 30 | Estimate runtime and memory safely |
| D | 3 | 30 | Only if RAM stays below about 50 GB |
| E | 2-3 | 100 | First publishable stratified end-to-end subset |

Initial worker choice:

- Use `2 workers` for double-convolution models.
- Avoid `4 workers` until memory is measured during stage B/C.

Estimated runtime before algorithmic optimization:

| Workers | 100 samples at 133s/sample |
| ---: | ---: |
| 1 | about 3.7h |
| 2 | about 1.9h |
| 3 | about 1.25h |
| 4 | about 0.95h, likely high memory pressure |

Estimated runtime after conservative Conv2 + FC1 optimization:

| Workers | If 60s/sample | If 45s/sample |
| ---: | ---: | ---: |
| 1 | 1.7h | 1.25h |
| 2 | 0.85h | 0.63h |
| 3 | 0.56h | 0.42h |

## Recommended Experiment Policy

Original conservative recommendation was three tiers instead of forcing 1000
full end-to-end samples:

1. `1000 samples`: keep the existing front-end CKKS / partial encrypted
   inference result as the large-subset numerical consistency experiment.
2. `100 samples`: run full OpenFHE end-to-end after Conv2/FC1 optimization.
3. `10 samples`: run full OpenFHE end-to-end before optimization as a
   reliability smoke test.

This makes the paper/report stronger:

- Large sample count is still present.
- Full end-to-end encryption is demonstrated honestly.
- The runtime limitation is quantified rather than hidden.

## Immediate Next Implementation Steps

1. Done: add a batch-case generator for fixed sample counts:

   ```text
   per_class = 1, 5, 10
   total = 10, 50, 100
   ```

2. Done: write batch CSV/JSON/Markdown summaries with per-stage timings.
3. Pending: implement FC1 packed block version with block size 8.
4. Pending: implement Conv2 grouped-output version with group size 4.
5. Pending: re-run the three one-sample baselines and compare:

   ```text
   old runtime vs optimized runtime
   old RMSE vs optimized RMSE
   ```

## Current Decision

Given this workstation, the conservative engineering target would still be:

```text
2 workers
10 samples first
then optimize Conv2/FC1
then 100 samples
```

For the current project deadline, the implemented route follows the user's
instruction:

```powershell
powershell -ExecutionPolicy Bypass -File "experiment 2/openfhe_end_to_end/script/run_100_then_1000.ps1"
```

That script runs 100 samples first and starts 1000 samples only if the first
stage has no failed rows.
