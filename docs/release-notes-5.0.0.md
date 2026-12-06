# resona 5.0.0 — release notes

**Matrix-free operator spectroscopy, free resolvent calculus, and defect geometry.**
`resona` needs only the action `v ↦ Av` of an operator. From it, it reads the
spectral measure, composes free operators through the R/S-transforms, linearizes
nonlinear and transport dynamics, and certifies what it reports.

Every number below is printed by a test or measured on one machine (32-core x86,
RTX 5090, best of N). The full list is in [`CHANGELOG.md`](../CHANGELOG.md).

## 1. The release in three lines

- **numpy is the only dependency.** scipy is gone from the runtime and from the
  test suite: eight solvers in `resona._krylov` replace it, each checked against
  dense numpy, closed forms and optimality certificates.
- **Optional C99 kernel, never required.** `resona._accel` builds when a compiler
  is present and is skipped otherwise. The exact Brown log-potential runs in
  64 ms instead of 4099 ms (N = 200). The Beta quantile runs in 3.1 s instead of
  scipy's 6.9 s (10⁷ points).
- **GPU operators everywhere.** Every Krylov entry point runs on a CuPy operator's
  device: 22 cases on an RTX 5090 agree with numpy to 1e-9.

## 2. Install

```bash
pip install resona            # numpy only; builds resona._accel when a compiler is present
pip install resona[test]      # + pytest
```

`import resona._accel` tells you whether the C kernel was built. Without it, the
pure-numpy paths give the same results.

## 3. What changed for users

| area | 4.0.1 | 5.0.0 |
|---|---|---|
| runtime dependencies | numpy, scipy | numpy |
| `brown` exact log-potential, N = 200, 41×41 | 4099 ms | 173 ms (numpy), 64 ms (C) |
| `wkernel.hessian` from m of N eigenpairs | needs all N | `A0=` → Sternheimer solves; 143× at N = 4000, m = 2 |
| `cost.mp_rank` on a data matrix with a mean | rank pulled toward 1 | `center=True`: 6.87 vs exact 6.91 |
| GPU (CuPy) coverage | `of(lanczos)`, `apply` | all Krylov entry points (see §4) |
| solver non-convergence | silent | `RuntimeWarning` |

## 4. GPU

A dense CuPy array, or a matvec that consumes and returns CuPy arrays, keeps the
whole computation on its device. Only the k-sized Krylov projections cross to the
host, where the small eigenproblems live. Results are the usual host objects;
`apply` returns an array on the input's device.

Covered: `of` (lanczos, kpm, deflate), `zoom`, `apply` (vector and block),
`quadform`, `local_spectrum`, `local_density`, `cost.mp_rank`, `defect.sigma_min`,
`defect.normality`, `defect.hard_points`, `free.freeness_defect`, `cloud`,
`wkernel.kappa_w` / `track` (`modes=k`) and `wkernel.hessian(..., A0=)`. The
`spectral` reads also run on torch and array-API namespaces. The dense `modes='all'`
paths of `wkernel` stay on the host.

| call (dense symmetric N×N) | N = 2 000 | N = 10 000 | N = 20 000 | N = 30 000 |
|---|---|---|---|---|
| `of` lanczos, k = 64, p = 16 | 0.9× | 4.4× (1433 → 329 ms) | 6.7× | 8.2× (20.0 → 2.45 s) |
| `of` kpm, k = 64, p = 16 | 0.6× | 4.4× | 6.5× | 7.5× (71.7 → 9.6 s) |
| `apply`, block of 8 | 0.4× | 3.8× | 6.7× | 7.9× (14.0 → 1.77 s) |
| `local_density`, 8 sites | 0.5× | 3.9× | 6.6× | 8.4× |
| `cost.mp_rank`, N × N/2 data | 0.7× | 2.4× | 3.8× | 3.8× (169 → 44 ms) |
| `defect.normality`, matvec | 1.0× | 3.3× | 4.6× | 5.7× |
| `wkernel.kappa_w`, modes = 4 | 0.7× | 19.5× | 28.0× | 31.3× (259 → 8.3 s) |
| `cloud`, k = 48, p = 4 | 0.5× | 19.5× | 28.6× | 30.5× (27.0 → 0.88 s) |

CPU: numpy/OpenBLAS on 32 cores; GPU: CuPy 14.2 on an RTX 5090; best of 2 (one run at
N = 30 000).  Below N ≈ 2 000 the per-step host synchronisation dominates and the CPU wins.

## 5. Packaging

- The sdist carries `resona/_accel.c` and `setup.py`; `pip install` from the sdist
  compiles the kernel, or prints `WARNING: resona._accel not built` and installs
  the numpy-only package when no compiler is found.
- On CPython ≥ 3.11 the extension is built against the stable ABI, so one
  `cp311-abi3` wheel per platform covers 3.11 and later; Linux wheels are
  repaired to `manylinux` tags with `auditwheel`.
- `_accel.c` is ISO C99 without `<complex.h>`, so it builds with MSVC as well as
  GCC and Clang.

## 6. Fixed

- C kernel: a failed argument no longer pins earlier buffers (`Py_buffer`
  released on every error path); empty matrices are guarded.
- `eigsh` / shift-invert Arnoldi: `ncv > N` no longer produces NaN; the restart
  reuses solves instead of repeating them.
- Device column norms were imaginary on complex blocks.
- `defect.sigma_min` on complex callables, the `cloud_flow` matrix-free path that
  densified, and the `shock_time(caustic=True)` gap choice (from the 4.1 work).

## 7. Notes

- The GPU path pays off once the operator is large enough to keep the device
  busy. Below N ≈ 2·10³ the per-step host synchronisation dominates (table in §4).
- float32 device operators give SLQ only 2–3 significant digits; build the
  operator in float64 for agreement with numpy.
- The Beta quantile's numpy fallback is slower than scipy (Boost). The C kernel
  is faster than scipy.
