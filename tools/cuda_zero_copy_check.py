#!/usr/bin/env python
"""Device pass-through check for torch tensors (CUDA when available, else CPU torch).

Runs ``algebra.polar``, ``operator.probe`` and ``rmt.clean_covariance`` on a torch
tensor through the array-backend layer and asserts:

* ``resona._core.asarray(t)`` returns the tensor itself (same ``data_ptr``: zero copy)
  and ``resona._core.namespace(t)`` is torch;
* polar: every array field (factor, P, V, s, weights) is a torch tensor on the input's
  device and dtype; the input is neither copied in place nor modified; batched input
  (..., m, n) works; the factor agrees with the numpy result;
* probe: the Lanczos recurrence runs on the device (a matvec closure only ever sees
  device tensors, so the operator is never moved to the host), ``backend == 'torch'``,
  and the dense tensor's storage is untouched (same ``data_ptr``);
* probe(..., certify=True): every device→host crossing of the library is counted at
  its single funnel, and NO array with a dimension >= N crosses — the Krylov basis,
  the reorthogonalization and the residual of the Paige certificate stay on the
  device, only scalars and the (k+1)x(k+1) Gram matrix come back;
* clean_covariance: eigenvalues and matrix come back as torch tensors on the input's
  device (computed on the host: device-preserving, not zero copy).

Whatever happens, a smooth ramp-down of the GPU load runs in ``finally``: a small
matmul load stepping down over about 3 s, then ``empty_cache``.

Usage:  PYTHONPATH=<repo> python tools/cuda_zero_copy_check.py [--device cuda|cpu]
Exit code 0 when every check passes; a JSON summary is printed.
"""
from __future__ import annotations

import argparse
import json
import sys
import time


def smooth_torch_rampdown(seconds: float = 3.0, levels=(0.70, 0.45, 0.25, 0.10), final_pause: float = 1.0,
                          n: int = 1024) -> dict:
    """Step the GPU load down gradually instead of dropping it in one instant.

    Short bf16 matmul bursts at decreasing duty cycle ``levels`` (``seconds``/len(levels)
    each), then synchronize, ``empty_cache`` and ``final_pause``.  Never raises; a no-op
    apart from the pause when no CUDA context was created."""
    out = {"ran": False, "levels": list(levels)}
    t0 = time.time()
    try:
        import torch
        if not (torch.cuda.is_available() and torch.cuda.is_initialized()):
            time.sleep(final_pause)
            out["seconds"] = time.time() - t0
            return out
        dev = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.synchronize(dev)
        try:
            a = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
            b = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
        except Exception:                                   # no room: just sleep the ramp out
            a = b = None
        per = seconds / max(len(levels), 1)
        for lv in levels:
            t_end = time.time() + per
            while time.time() < t_end:
                if a is None:
                    time.sleep(per)
                    break
                t1 = time.time()
                for _ in range(4):
                    c = a @ b
                torch.cuda.synchronize(dev)
                dt = time.time() - t1
                time.sleep(min(dt * (1.0 - lv) / max(lv, 1e-3), max(t_end - time.time(), 0.0)))
        a = b = c = None
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
        out["ran"] = True
    except Exception as e:                                  # never mask the check's own outcome
        out["error"] = f"{type(e).__name__}: {e}"
    time.sleep(final_pause)
    out["seconds"] = time.time() - t0
    return out



def _host_crossings():
    """(a context manager counting resona's device->host crossings, the record).

    Every crossing of the library funnels through ``_XP.host``; the record keeps
    the shape of each, so a length-N vector cannot hide behind a small one."""
    import contextlib

    from resona._core import _backend as bk

    seen = {"shapes": []}

    @contextlib.contextmanager
    def counting():
        plain = bk._XP.host

        def host(self, x):
            shape = tuple(getattr(x, "shape", ()) or ())
            seen["shapes"].append(shape)
            return plain(self, x)

        bk._XP.host = host
        try:
            yield seen
        finally:
            bk._XP.host = plain

    return counting, seen


def _is_on(x, torch, device, dtype=None):
    if not isinstance(x, torch.Tensor):
        return False
    want = torch.device(device)
    ok = x.device.type == want.type and (want.index is None or x.device.index == want.index)
    return ok and (dtype is None or x.dtype == dtype)


def run_checks(device_name: str) -> dict:
    import numpy as np
    import torch

    import resona
    from resona import _core, algebra, operator, rmt

    device = torch.device(device_name)
    res = {"device": str(device), "torch": torch.__version__, "resona": resona.__version__, "checks": {}}
    C = res["checks"]

    def check(name, cond, detail=None):
        C[name] = {"ok": bool(cond)} | ({"detail": detail} if detail is not None else {})

    g = torch.Generator(device="cpu").manual_seed(20261206)

    # ---- backend layer: zero copy
    t = torch.randn(64, 48, generator=g, dtype=torch.float64).to(device)
    a = _core.asarray(t)
    check("asarray_returns_same_object", a is t)
    check("asarray_same_data_ptr", a.data_ptr() == t.data_ptr())
    check("namespace_is_torch", getattr(_core.namespace(t), "__name__", "").startswith("torch"))

    # ---- polar
    for dt in (torch.float64, torch.float32):
        X = torch.randn(64, 48, generator=g, dtype=torch.float64).to(device=device, dtype=dt)
        X0 = X.clone()
        ptr = X.data_ptr()
        r = algebra.polar(X)
        tag = str(dt).split(".")[-1]
        fields_on = all(_is_on(getattr(r, f), torch, device) for f in ("factor", "P", "V", "s"))
        check(f"polar_{tag}_fields_on_device", fields_on,
              {f: (type(getattr(r, f)).__name__, str(getattr(getattr(r, f), "device", None)))
               for f in ("factor", "P", "V", "s", "weights")})
        check(f"polar_{tag}_factor_dtype", r.factor.dtype == dt, str(r.factor.dtype))
        check(f"polar_{tag}_input_untouched", X.data_ptr() == ptr and torch.equal(X, X0))
        ref = algebra.polar(X0.cpu().numpy())
        tol = 1e-10 if dt == torch.float64 else 1e-3
        err = float(np.max(np.abs(r.factor.detach().cpu().numpy() - ref.factor)))
        check(f"polar_{tag}_matches_numpy", err <= tol, err)
        check(f"polar_{tag}_certificate", bool(r.certificate.accept), dict(r.certificate.ratios))
    Xb = torch.randn(2, 3, 20, 12, generator=g, dtype=torch.float64).to(device)
    rb = algebra.polar(Xb, denoise="optshrink", solver="randomized", rank=4)
    check("polar_batched_randomized_on_device", _is_on(rb.factor, torch, device) and tuple(rb.factor.shape) == (2, 3, 20, 12))

    # ---- probe
    G = torch.randn(200, 200, generator=g, dtype=torch.float64).to(device)
    A = (G + G.T) / 2
    ptrA = A.data_ptr()
    seen = {"calls": 0, "host": 0}

    def mv(v):
        seen["calls"] += 1
        if not _is_on(v, torch, device):
            seen["host"] += 1
        return A @ v

    s = operator.probe(mv, 200, krylov_dim=40, probes=4, seed=0, snapshot=False)
    check("probe_matvec_sees_only_device_vectors", seen["calls"] > 0 and seen["host"] == 0, dict(seen))
    check("probe_backend_is_torch", s.backend == "torch", s.backend)
    sd = operator.probe(A, krylov_dim=40, probes=4, seed=0)
    check("probe_dense_backend_is_torch", sd.backend == "torch", sd.backend)
    check("probe_dense_storage_untouched", A.data_ptr() == ptrA)
    ev = np.linalg.eigvalsh(A.cpu().numpy())
    nodes = np.asarray(sd.nodes, dtype=float)
    check("probe_dense_nodes_inside_spectrum", nodes.min() >= ev[0] - 1e-8 and nodes.max() <= ev[-1] + 1e-8)

    # ---- probe(certify=True): zero host crossings of any length-N vector
    Nz, Kz = 256, 32
    Gz = torch.randn(Nz, Nz, generator=g, dtype=torch.float64).to(device)
    Az = (Gz + Gz.T) / 2
    counting, _ = _host_crossings()
    for tag, op, dim in (("callable", lambda v: Az @ v, Nz), ("dense", Az, None)):
        with counting() as seen:
            seen["shapes"].clear()
            sz = operator.probe(op, dim, krylov_dim=Kz, probes=4, seed=0, snapshot=False, certify=True)
        big = [sh for sh in seen["shapes"] if sh and max(sh) >= Nz]
        check(f"probe_certify_{tag}_zero_host_vector_transfers", not big,
              {"crossings": len(seen["shapes"]), "ge_N": big[:8]})
        check(f"probe_certify_{tag}_crossings_are_small_projections",
              all(max(sh) <= (Kz + 1) ** 2 for sh in seen["shapes"] if sh),
              sorted({sh for sh in seen["shapes"] if sh})[:8])
        cert = sz.krylov_cert
        check(f"probe_certify_{tag}_paige_relation_at_rounding_floor",
              cert is not None and not cert.breakdown
              and cert.residual_bound <= 1e-12 and cert.orthogonality_loss <= 1e-12,
              None if cert is None else {"residual_bound": cert.residual_bound,
                                         "orthogonality_loss": cert.orthogonality_loss,
                                         "breakdown": cert.breakdown,
                                         "hidden_spike_alert": cert.hidden_spike_alert,
                                         "certified": cert.certified})

    # ---- clean_covariance
    Z = torch.randn(40, 120, generator=g, dtype=torch.float64).to(device)
    Cm = Z @ Z.T / 120
    rc = rmt.clean_covariance(Cm, 40 / 120)
    check("clean_covariance_on_device", _is_on(rc.matrix, torch, device) and _is_on(rc.eigenvalues, torch, device),
          (type(rc.matrix).__name__, str(getattr(rc.matrix, "device", None))))
    ri = rmt.clean_covariance(Cm, 40 / 120, inverse=True)
    check("clean_covariance_inverse_on_device", _is_on(ri.matrix, torch, device))
    refc = rmt.clean_covariance(Cm.cpu().numpy(), 40 / 120)
    errc = float(np.max(np.abs(rc.matrix.cpu().numpy() - refc.matrix)))
    check("clean_covariance_matches_numpy", errc <= 1e-12, errc)

    res["all_ok"] = all(v["ok"] for v in C.values())
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--device", default=None, help="cuda (default when available) or cpu")
    args = ap.parse_args(argv)
    summary = {"all_ok": False}
    try:
        try:
            import torch
        except ImportError:
            summary = {"all_ok": False, "error": "torch is not installed", "exit": 2}
        else:
            dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
            summary = run_checks(dev)
    except Exception as e:                                  # report, then ramp down in finally
        summary = {"all_ok": False, "error": f"{type(e).__name__}: {e}"}
    finally:
        summary["rampdown"] = smooth_torch_rampdown()
        print(json.dumps(summary, indent=1, default=str))
    return 0 if summary.get("all_ok") else summary.get("exit", 1)


if __name__ == "__main__":
    sys.exit(main())
