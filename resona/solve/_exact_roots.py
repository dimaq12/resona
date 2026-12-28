"""Certified polynomial roots in exact arithmetic.

Pipeline (Python integers and Fractions throughout; no step depends on a
fixed-width integer, so coefficient and Sturm-sequence growth never overflow):

1. Yun square-free factorisation P = c·∏ Q_m^m over ℤ (or ℤ[i]) from the first
   step: every Q_m is square-free, so each root of Q_m has multiplicity m.
2. Real-coefficient factors: Sturm sequence, bisection on dyadic points with
   exact integer sign evaluation, one real root per interval.
3. Krawczyk test on each interval with a centred Taylor enclosure of q'
   (q'(m + t) = Σ d_k t^k, so q'(X) ⊂ d₀ ± Σ_{k≥1}|d_k| r^k, free of the
   dependency blow-up of a Horner enclosure).  K(X) ⊂ int X proves a unique
   root; the interval is contracted to the working precision.
4. Non-real roots: approximations at the working precision, then Gerschgorin
   discs of the Weierstrass matrix diag(z) − w1ᵀ (wᵢ = q(zᵢ)/(lc·∏_{j≠i}(zᵢ − zⱼ)))
   evaluated exactly: pairwise disjoint discs D(zᵢ − wᵢ, (n−1)|wᵢ|) each hold
   exactly one root.  For a real factor the approximations are made
   conjugation-symmetric, so the real-centred discs hold the real roots and
   the others the non-real ones.
5. Cluster order q (the precision the float64 roots lose): Mirkin additive
   clustering of the float64 roots on s_ij = log((ρᵢ + ρⱼ)/|zᵢ − zⱼ|) with
   threshold π = 0, ρᵢ = n|p(zᵢ)/p'(zᵢ)| the a-posteriori inclusion radius
   evaluated exactly (π = 0: the inclusion discs overlap).  The largest
   cluster is checked by Pellet's test on a disc around its median.
"""
from __future__ import annotations

import itertools
import math
from fractions import Fraction as Fr

import numpy as np

from .._core.errors import PrecisionLoss

__all__ = ["certify_polynomial"]


# ------------------------------------------------------------------ ascending univariate helpers
def _trim(p):
    p = list(p)
    while p and p[-1] == 0:
        p.pop()
    return p


def _deriv(p):
    return _trim([i * p[i] for i in range(1, len(p))])


def _divmod(a, b):
    a, b = _trim(a), _trim(b)
    q = [Fr(0)] * max(1, len(a) - len(b) + 1)
    r = [Fr(x) for x in a]
    lb = b[-1]
    while len(r) >= len(b) and r:
        c = r[-1] / lb
        dd = len(r) - len(b)
        q[dd] = c
        for i, y in enumerate(b):
            r[i + dd] -= c * y
        r = _trim(r)
    return _trim(q), r


def _ev(p, x):
    acc = 0 * x
    for c in reversed(p):
        acc = acc * x + c
    return acc


def _taylor_shift(p, m):
    """Coefficients of p(m + t), ascending, exact."""
    c = list(p)
    n = len(c)
    for i in range(n):
        for j in range(n - 2, i - 1, -1):
            c[j] += m * c[j + 1]
    return c


def _int_primitive(p):
    """Rational polynomial → integer polynomial with the same signs (positive scaling)."""
    L = 1
    for c in p:
        c = Fr(c)
        L = L * c.denominator // math.gcd(L, c.denominator)
    ip = [int(Fr(c) * L) for c in p]
    g = 0
    for c in ip:
        g = math.gcd(g, abs(c))
    return [c // g for c in ip] if g else ip


def _sturm(q):
    s = [_trim([Fr(c) for c in q]), _deriv([Fr(c) for c in q])]
    while s[-1] and len(s[-1]) > 1:
        _, r = _divmod(s[-2], s[-1])
        r = _trim([-x for x in r])
        if not r:
            break
        s.append(r)
    return s


def _max_bits(seq):
    b = 0
    for p in seq:
        for c in p:
            c = Fr(c)
            b = max(b, abs(c.numerator).bit_length(), c.denominator.bit_length())
    return b


def _to_dyadic(x):
    x = Fr(x)
    e = max(0, (x.denominator - 1).bit_length())
    if x.denominator != 1 << e:
        raise PrecisionLoss("not dyadic")
    return x.numerator, e


def _sign_dyadic(ip, N, e):
    """sign of p(N / 2^e), integer Horner (exact)."""
    d = len(ip) - 1
    acc = 0
    for i in range(d, -1, -1):
        acc = acc * N + ip[i] * (1 << (e * (d - i)))
    return (acc > 0) - (acc < 0)


def _sign_rat(ip, x):
    """Exact sign of ascending integer polynomial ip at Fraction x (pure int Horner)."""
    x = Fr(x)
    p, q = x.numerator, x.denominator
    if q == 1:
        acc = 0
        for c in reversed(ip):
            acc = acc * p + c
        return (acc > 0) - (acc < 0)
    if (q & (q - 1)) == 0:
        e = q.bit_length() - 1
        d = len(ip) - 1
        acc = 0
        for i in range(d, -1, -1):
            acc = acc * p + (ip[i] << (e * (d - i)))
        return (acc > 0) - (acc < 0)
    d = len(ip) - 1
    acc = ip[d]
    qpow = 1
    for i in range(d - 1, -1, -1):
        qpow *= q
        acc = acc * p + ip[i] * qpow
    return (acc > 0) - (acc < 0)


def _refine_real_step(qa, a, b):
    """One exact sign-bisection step on square-free integer ascending polynomial qa over [a, b]."""
    if a >= b or qa is None:
        return a, b
    sa = _sign_rat(qa, a)
    if sa == 0:
        return a, a
    sb = _sign_rat(qa, b)
    if sb == 0:
        return b, b
    mid = (a + b) / 2
    sm = _sign_rat(qa, mid)
    if sm == 0:
        return mid, mid
    if sm == sa:
        return mid, b
    return a, mid


def _two_discs_disjoint(c1, r2_1, c2, r2_2):
    """True iff closed discs D(c1, sqrt(r2_1)) and D(c2, sqrt(r2_2)) are strictly disjoint."""
    dx, dy = c1[0] - c2[0], c1[1] - c2[1]
    D2 = dx * dx + dy * dy
    L = D2 - r2_1 - r2_2
    if L <= 0:
        return False
    return L * L > 4 * r2_1 * r2_2


def _disc_real_disjoint(c, r2, a, b):
    """True iff closed disc D(c, sqrt(r2)) and real segment [a, b] x {0} are strictly disjoint."""
    cx, cy = c
    dx = (a - cx) if cx < a else ((cx - b) if cx > b else Fr(0))
    return dx * dx + cy * cy > r2


def _sign_changes(iseq, x):
    N, e = _to_dyadic(x)
    vals = [v for v in (_sign_dyadic(p, N, e) for p in iseq) if v != 0]
    return sum(1 for u, v in zip(vals, vals[1:]) if (u > 0) != (v > 0))


def _round_rel(x, bits):
    """x rounded to a dyadic with ``bits`` significant bits (nearest)."""
    x = Fr(x)
    if x == 0:
        return x
    e = abs(x.numerator).bit_length() - x.denominator.bit_length()
    sh = bits - e
    if sh >= 0:
        return Fr(round(x * (1 << sh)), 1 << sh)
    return Fr(round(x / (1 << -sh)) * (1 << -sh))


def _floor_rel(x, ref, bits, up):
    """x rounded outward (down / up) on the dyadic grid 2^(exp(ref) − bits)."""
    x, ref = Fr(x), Fr(ref)
    if ref == 0:
        return x
    e = abs(ref.numerator).bit_length() - ref.denominator.bit_length() - bits
    sc = Fr(1 << -e) if e < 0 else Fr(1, 1 << e)       # 1 / grid
    y = x * sc
    k = math.ceil(y) if up else math.floor(y)
    return Fr(k) / sc


# ------------------------------------------------------------------ real roots: Sturm + Krawczyk
def _isolate_real(q):
    """Disjoint dyadic intervals (a, b], one real root each, of the square-free q (ascending ints)."""
    seq = _sturm(q)
    iseq = [_int_primitive(p) for p in seq]
    lead = Fr(q[-1])
    cb = 1 + max(abs(Fr(c) / lead) for c in q[:-1])
    B = Fr(1 << (int(cb) + 1).bit_length())
    stack, out = [(-B, B)], []
    iq = iseq[0]
    while stack:
        a, b = stack.pop()
        n = _sign_changes(iseq, a) - _sign_changes(iseq, b)
        if n == 0:
            continue
        if n == 1:
            out.append((a, b))
            continue
        mid = (a + b) / 2
        k = 2
        while _sign_dyadic(iq, *_to_dyadic(mid)) == 0:      # a root on the split point: shift
            mid = (a + b) / 2 + (b - a) / (1 << (k + 3))
            k += 1
        stack.append((a, mid))
        stack.append((mid, b))
    return sorted(out), _max_bits(seq)


def _iv_mul(x, y):
    p = (x[0] * y[0], x[0] * y[1], x[1] * y[0], x[1] * y[1])
    return min(p), max(p)


def _taylor_shift_dyadic(p, m):
    """p(m + t) for an integer polynomial p and a dyadic m = N/2^e, in integer arithmetic:
    2^(e·n)·p((N + s)/2^e) = Σ c_k s^k, so the coefficient of t^k is c_k / 2^(e(n−k))."""
    N, e = _to_dyadic(m)
    n = len(p) - 1
    c = [int(p[i]) << (e * (n - i)) for i in range(n + 1)]
    for i in range(n + 1):
        for j in range(n - 1, i - 1, -1):
            c[j] += N * c[j + 1]
    return [Fr(c[k], 1 << (e * (n - k))) for k in range(n + 1)]


def _deriv_enclosure(dq, m, r):
    try:
        d = _taylor_shift_dyadic(dq, m)
    except (ArithmeticError, TypeError, ValueError):
        d = _taylor_shift(dq, m)
    B = Fr(0)
    rk = Fr(1)
    for k in range(1, len(d)):
        rk *= r
        B += abs(d[k]) * rk
    return d[0] - B, d[0] + B


def _krawczyk(q, X, bits):
    """Krawczyk certification of [a, b] (one simple root of q inside), then contraction.

    The Krawczyk test runs at a short precision (≤ 64 bits); once K(X) ⊂ int X
    the root is unique in X and q changes sign across it, so the interval is
    contracted to hi − lo ≤ 2^-bits·max(|lo|, |hi|) by exact dyadic sign
    bisection (integer Horner, no rational normalisation).
    """
    ok, (a, b) = _krawczyk_core(q, X, min(bits, 64))
    if not ok or a == b:
        return ok, (a, b)
    sa = _sign_dyadic(q, *_to_dyadic(a))
    if sa == 0:
        return True, (a, a)
    tol = Fr(1, 1 << bits)
    while (b - a) > tol * max(abs(a), abs(b)):
        mid = (a + b) / 2
        sm = _sign_dyadic(q, *_to_dyadic(mid))
        if sm == 0:
            return True, (mid, mid)
        if sm == sa:
            a = mid
        else:
            b = mid
    return True, (a, b)


def _krawczyk_core(q, X, bits):
    a, b = Fr(X[0]), Fr(X[1])
    dq = _deriv(q)
    certified = False
    sa = _ev(q, a)
    for _ in range(4 * bits + 400):
        if certified and (b - a) <= Fr(1, 1 << bits) * max(abs(a), abs(b)):
            break
        m = (a + b) / 2
        dm = _ev(dq, m)
        progressed = False
        if dm != 0:
            Y = _round_rel(1 / dm, 64)            # any Y is valid; a short dyadic keeps rationals small
            D = _deriv_enclosure(dq, m, (b - a) / 2)
            lo1, hi1 = sorted((1 - Y * D[0], 1 - Y * D[1]))
            Kc = m - Y * _ev(q, m)
            R = _iv_mul((lo1, hi1), (a - m, b - m))
            K = (Kc + R[0], Kc + R[1])
            if a < K[0] and K[1] < b:
                certified = True
            elif K[1] < a or K[0] > b:
                return False, (a, b)
            na, nb = max(a, K[0]), min(b, K[1])
            ref = max(abs(na), abs(nb))
            na = max(a, _floor_rel(na, ref, bits + 32, up=False))
            nb = min(b, _floor_rel(nb, ref, bits + 32, up=True))
            if nb - na < (b - a) * Fr(3, 4):
                a, b = na, nb
                sa = _ev(q, a)
                progressed = True
        if not progressed:                         # bisect toward the sign change
            mid = (a + b) / 2
            sm = _ev(q, mid)
            if sm == 0:
                return True, (mid, mid)
            if (sa > 0) != (sm > 0) or sa == 0:
                b = mid
            else:
                a, sa = mid, sm
    return certified, (a, b)


# ------------------------------------------------------------------ complex roots: Weierstrass discs
def _gauss(c):
    """(re, im) Fractions of an exact coefficient (Fraction / int / _GaussQ)."""
    if hasattr(c, "re") and hasattr(c, "im") and not isinstance(c, (int, Fr)):
        return Fr(c.re), Fr(c.im)
    return Fr(c), Fr(0)


def _cmul(x, y):
    return x[0] * y[0] - x[1] * y[1], x[0] * y[1] + x[1] * y[0]


def _cdiv(x, y):
    n = y[0] * y[0] + y[1] * y[1]
    return (x[0] * y[0] + x[1] * y[1]) / n, (x[1] * y[0] - x[0] * y[1]) / n


def _cev(p_asc, z):
    acc = (Fr(0), Fr(0))
    for c in reversed(p_asc):
        acc = _cmul(acc, z)
        acc = (acc[0] + c[0], acc[1] + c[1])
    return acc


def _discs_disjoint(c, r2, n1):
    """Pairwise disjointness of discs D(cᵢ, n1·√r2ᵢ), exact."""
    k = len(c)
    for i in range(k):
        for j in range(i + 1, k):
            dx, dy = c[i][0] - c[j][0], c[i][1] - c[j][1]
            D2 = dx * dx + dy * dy
            L = D2 - n1 * n1 * (r2[i] + r2[j])
            if L <= 0 or L * L <= 4 * n1 ** 4 * r2[i] * r2[j]:
                return False
    return True


def _discs_tight(W, dps):
    """Every inclusion radius (n−1)·|wᵢ| is at most 10^-(dps/2) of |centre|: the centres carry the
    requested digits, not only isolation (exact rational comparison)."""
    cen, r2, n1 = W
    eps2 = Fr(1, 10 ** (2 * (dps // 2)))
    for c, rr in zip(cen, r2):
        if rr * n1 * n1 > eps2 * (c[0] * c[0] + c[1] * c[1]):
            return False
    return True


def _weierstrass(q_asc, z):
    """Exact Gerschgorin–Weierstrass discs for approximations z (list of (re, im) Fractions).

    Returns (centres, squared |w|, n − 1) or None when two approximations coincide."""
    n = len(z)
    lead = q_asc[-1]
    cen, r2 = [], []
    for i in range(n):
        den = lead
        for j in range(n):
            if j != i:
                dz = (z[i][0] - z[j][0], z[i][1] - z[j][1])
                if dz == (0, 0):
                    return None
                den = _cmul(den, dz)
        w = _cdiv(_cev(q_asc, z[i]), den)
        cen.append((z[i][0] - w[0], z[i][1] - w[1]))
        r2.append(w[0] * w[0] + w[1] * w[1])
    return cen, r2, n - 1


def _decimal_approx(q_high, dps):
    """Pure-Python arbitrary-precision complex Aberth–Ehrlich solver using stdlib ``decimal``."""
    from decimal import Decimal, localcontext

    cs_g = [_gauss(c) for c in q_high]
    deg = len(cs_g) - 1
    if deg <= 0:
        return []
    if deg == 1:
        return [_cdiv((-cs_g[1][0], -cs_g[1][1]), cs_g[0])]
    lead = cs_g[0]
    monic = [(Fr(1), Fr(0))] + [_cdiv(c, lead) for c in cs_g[1:]]
    best_l2 = -math.inf
    for k in range(1, deg + 1):
        cr, ci = monic[k]
        m2 = cr * cr + ci * ci
        if m2:
            l2 = 0.5 * (math.log2(m2.numerator) - math.log2(m2.denominator)) / k
            if l2 > best_l2:
                best_l2 = l2
    e = int(math.ceil(best_l2)) if math.isfinite(best_l2) else 0
    cs_sc = [(Fr(1), Fr(0))]
    for k in range(1, deg + 1):
        ek = e * k
        sc_k = Fr(1, 1 << ek) if ek >= 0 else Fr(1 << (-ek), 1)
        cs_sc.append((monic[k][0] * sc_k, monic[k][1] * sc_k))

    try:
        with np.errstate(all="ignore"):
            z0 = np.roots(np.array([complex(float(cr), float(ci)) for cr, ci in cs_sc], dtype=complex))
        ok = len(z0) == deg and np.all(np.isfinite(z0))
    except (OverflowError, np.linalg.LinAlgError):
        ok = False
    if not ok:
        z0 = 1.5 * np.exp(2j * np.pi * (np.arange(deg) + 0.25) / deg)
    idx_k = np.arange(deg)
    z0 = z0 + 1e-11 * (1.0 + np.abs(z0)) * np.exp(1j * (2.39996 * idx_k + 0.3))

    def _cadd(a, b):
        return (a[0] + b[0], a[1] + b[1])

    def _csub(a, b):
        return (a[0] - b[0], a[1] - b[1])

    def _cmul_d(a, b):
        return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])

    def _cdiv_d(a, b):
        br, bi = b[0], b[1]
        if abs(br) >= abs(bi):
            r = bi / br
            den = br + bi * r
            return ((a[0] + a[1] * r) / den, (a[1] - a[0] * r) / den)
        r = br / bi
        den = bi + br * r
        return ((a[0] * r + a[1]) / den, (a[1] * r - a[0]) / den)

    def _cabs_inf(a):
        ar, ai = abs(a[0]), abs(a[1])
        return ar if ar >= ai else ai

    with localcontext() as ctx:
        ctx.prec = max(2 * int(dps) + 32, 64)
        D0, D1 = Decimal(0), Decimal(1)
        cs_d = [
            (Decimal(cr.numerator) / Decimal(cr.denominator),
             Decimal(ci.numerator) / Decimal(ci.denominator))
            for cr, ci in cs_sc
        ]
        z = [(Decimal(float(x.real)), Decimal(float(x.imag))) for x in z0]
        stop = Decimal(10) ** (-(int(dps) + 10))
        tiny = Decimal(10) ** (-(ctx.prec - 6))
        one_c = (D1, D0)
        for _ in range(200 + 25 * deg):
            worst = D0
            for k in range(deg):
                zk = z[k]
                p = cs_d[0]
                dp = (D0, D0)
                for c in cs_d[1:]:
                    dp = _cadd(_cmul_d(dp, zk), p)
                    p = _cadd(_cmul_d(p, zk), c)
                if _cabs_inf(p) == D0:
                    continue
                s = (D0, D0)
                for j in range(deg):
                    if j != k:
                        diff = _csub(zk, z[j])
                        if _cabs_inf(diff) == D0:
                            pt = tiny * (D1 + _cabs_inf(zk))
                            diff = (pt, pt)
                        s = _cadd(s, _cdiv_d(one_c, diff))
                if _cabs_inf(dp) == D0:
                    pt = tiny * (D1 + _cabs_inf(zk))
                    w = (pt, pt)
                else:
                    ratio = _cdiv_d(p, dp)
                    den = _csub(one_c, _cmul_d(ratio, s))
                    w = _cdiv_d(ratio, den) if _cabs_inf(den) != D0 else ratio
                z[k] = _csub(zk, w)
                zmag = _cabs_inf(z[k])
                rel = _cabs_inf(w) / (zmag if zmag >= tiny else tiny)
                if rel > worst:
                    worst = rel
            if worst <= stop:
                break
        scale_fr = Fr(1 << e, 1) if e >= 0 else Fr(1, 1 << (-e))
        return [(Fr(zr) * scale_fr, Fr(zi) * scale_fr) for zr, zi in z]


def _mp_approx(q_high, dps):
    """All roots of a square-free factor at ``dps`` digits (mpmath; pure-Python Decimal Aberth fallback)."""
    try:
        import mpmath as mp
    except ImportError:
        mp = None
    if mp is None:
        return _decimal_approx(q_high, dps)
    from ._solve_v5 import _aberth, _mp_coeffs, _no_convergence
    deg = len(q_high) - 1
    old = mp.mp.dps
    try:
        mp.mp.dps = dps
        cs = _mp_coeffs(mp, q_high)
        # root-finding is scale dependent (absolute stopping rules): rescale x = 2^e·y so the
        # Fujiwara bound max_k |c_k/c_0|^(1/k) of the roots is O(1); powers of two are exact
        e = 0
        lead = abs(cs[0])
        mags = [(abs(c) / lead) ** (mp.mpf(1) / k) for k, c in enumerate(cs) if k and c != 0]
        if mags and lead != 0:
            e = int(mp.ceil(mp.log(max(mags), 2)))
        sc = mp.ldexp(mp.mpf(1), e)
        cs = [c / sc ** k for k, c in enumerate(cs)]
        try:
            z = mp.polyroots(cs[::-1], maxsteps=max(200, 6 * deg), extraprec=2 * dps, asc=True)
        except (_no_convergence(mp), TypeError):
            with np.errstate(all="ignore"):
                z0 = np.roots(np.array([complex(c) for c in cs]))
            k = np.arange(deg)
            z0 = z0 + 1e-10 * (1 + np.abs(z0)) * np.exp(1j * (2.39996 * k + 0.3))
            z = _aberth(mp, cs, [mp.mpc(complex(x)) for x in z0], 200 + 20 * deg, dps)
        out = []
        for x in z:
            x = mp.mpc(x) * sc
            out.append((_mpf_to_fr(mp, x.real), _mpf_to_fr(mp, x.imag)))
        return out
    finally:
        mp.mp.dps = old


def _mpf_to_fr(mp, x):
    sign, man, exp, _ = mp.mpf(x)._mpf_
    man = -int(man) if sign else int(man)
    return Fr(man) * (Fr(2) ** exp) if exp >= 0 else Fr(man, 1 << -exp)


# ------------------------------------------------------------------ clustering (Mirkin, π = 0) + Pellet
def mirkin_partition(S, pi=0.0):
    """Sequential additive (ADDI-S) clustering of a similarity matrix at threshold ``pi``.

    Each round seeds with the pair of largest S_ij − π among the free items and
    grows / shrinks the cluster by the rule a(k, C) > λ(C)/2 (a: mean link of k
    to C, λ: mean within-C link).  Returns index lists (singletons included).
    """
    n = S.shape[0]
    A = S - pi
    np.fill_diagonal(A, np.nan)
    free = set(range(n))
    clusters = []
    while len(free) >= 2:
        idx = sorted(free)
        sub = A[np.ix_(idx, idx)]
        if not np.any(np.nan_to_num(sub, nan=-np.inf) > 0):
            break
        i, j = np.unravel_index(np.nanargmax(sub), sub.shape)
        C = {idx[i], idx[j]}
        for _ in range(4 * n):
            Cl = sorted(C)
            lam = float(np.nanmean(A[np.ix_(Cl, Cl)])) if len(Cl) >= 2 else 0.0
            changed = False
            for k in idx:
                links = [A[k, c] for c in Cl if c != k]
                if not links:
                    continue
                a = float(np.mean(links))
                if k not in C and a > lam / 2 and a > 0:
                    C.add(k)
                    changed = True
                elif k in C and len(C) > 2 and a <= lam / 2:
                    C.discard(k)
                    changed = True
            if not changed:
                break
        clusters.append(sorted(C))
        free -= C
    clusters += [[k] for k in sorted(free)]
    return clusters


def _naive_roots_scaled(p_asc):
    """(z_unit, k, sc): float64 roots of p_asc rescaled by x = 2^k * y so |y| = O(1)."""
    cs = [_gauss(c) for c in p_asc]
    n = len(cs) - 1
    if n <= 0:
        return np.zeros(0, dtype=float), 0, cs
    if n == 1:
        r = _cdiv((-cs[0][0], -cs[0][1]), cs[1])
        m2 = r[0] * r[0] + r[1] * r[1]
        k = int(math.floor(0.5 * (math.log2(m2.numerator) - math.log2(m2.denominator)))) if m2 else 0
        s = Fr(2) ** k if k >= 0 else Fr(1, 1 << -k)
        ru = (r[0] / s, r[1] / s)
        z_u = np.array([complex(float(ru[0]), float(ru[1])) if ru[1] else float(ru[0])])
        sc = [cs[0], (cs[1][0] * s, cs[1][1] * s)]
        return z_u, k, sc
    lead = cs[-1]
    lead2 = lead[0] * lead[0] + lead[1] * lead[1]
    # Fujiwara-type scale 2^k ≈ max |c_i/c_n|^(1/(n−i))
    best = -math.inf
    for i, c in enumerate(cs[:-1]):
        m2 = (c[0] * c[0] + c[1] * c[1]) / lead2
        if m2:
            l2 = (math.log2(m2.numerator) - math.log2(m2.denominator)) / 2
            best = max(best, l2 / (n - i))
    k = int(math.floor(best)) if math.isfinite(best) else 0
    s = Fr(2) ** k if k >= 0 else Fr(1, 1 << -k)
    sc = [(c[0] * s ** i, c[1] * s ** i) for i, c in enumerate(cs)]
    big = max(max(abs(c[0]), abs(c[1])) for c in sc)
    with np.errstate(all="ignore"):
        coeff = np.array([complex(float(c[0] / big), float(c[1] / big)) for c in reversed(sc)])
        if not np.any(coeff.imag):
            coeff = coeff.real
        z_u = np.roots(coeff)
    return z_u, k, sc


def _naive_roots(p_asc):
    """float64 roots of p, solved on a power-of-two rescaled copy (no overflow, exact scaling)."""
    z_u, k, _ = _naive_roots_scaled(p_asc)
    if z_u.size == 0 or k == 0:
        return z_u
    try:
        scale_f = math.ldexp(1.0, k)
    except OverflowError:
        scale_f = math.inf
    with np.errstate(all="ignore"):
        return z_u * scale_f


def _inclusion_radii(p_asc, z):
    cs = [_gauss(c) for c in p_asc]
    dcs = [(i * c[0], i * c[1]) for i, c in enumerate(cs)][1:]
    n = len(cs) - 1
    rho = []
    for zi in z:
        zz = (Fr(float(np.real(zi))), Fr(float(np.imag(zi))))
        p = _cev(cs, zz)
        dp = _cev(dcs, zz)
        np2 = p[0] * p[0] + p[1] * p[1]
        nd2 = dp[0] * dp[0] + dp[1] * dp[1]
        if nd2 == 0:
            rho.append(math.inf)
        else:
            rho.append(n * math.sqrt(float(np2 / nd2)) if np2 else 0.0)
    return np.asarray(rho)


def _shifted_log_mags(p_asc, center):
    """log|a_i| of p(c + t) = Σ a_i t^i (exact Gaussian-rational Taylor shift)."""
    c = [_gauss(x) for x in p_asc]
    n = len(c)
    for i in range(n):
        for j in range(n - 2, i - 1, -1):
            t = _cmul(center, c[j + 1])
            c[j] = (c[j][0] + t[0], c[j][1] + t[1])
    out = []
    for a in c:
        m2 = a[0] * a[0] + a[1] * a[1]
        out.append(0.5 * _flog(m2) if m2 else -math.inf)
    return out


def _pellet(lmag, R):
    """Pellet's test on |x − c| < R from the log-magnitudes of the shifted coefficients:
    |a_q| R^q > Σ_{i≠q} |a_i| R^i proves exactly q roots in the disc.  The root count, or None."""
    n = len(lmag)
    lR = _flog(Fr(R))
    logs = [v + i * lR if v > -math.inf else -math.inf for i, v in enumerate(lmag)]
    top = max(logs)
    for qq in range(n):
        if logs[qq] == -math.inf:
            continue
        rest = [v for i, v in enumerate(logs) if i != qq and v > -math.inf]
        if not rest:
            return qq
        mx = max(rest)
        lrest = mx + math.log(sum(math.exp(v - mx) for v in rest))
        if logs[qq] > lrest + 1e-9 * max(1.0, abs(top)):     # margin far above float rounding
            return qq
    return None


def _flog(x):
    """Natural log of a positive Fraction (no float overflow)."""
    return math.log(x.numerator) - math.log(x.denominator)


def cluster_order(p_asc, cluster_tol):
    """(q, threshold): the cluster order of the float64 roots and the threshold used."""
    if len(p_asc) <= 2:
        return 1, (0.0 if cluster_tol == "auto" else float(cluster_tol))
    z_u, k_exp, sc_poly = _naive_roots_scaled(p_asc)
    if len(z_u) <= 1:
        return 1, (0.0 if cluster_tol == "auto" else float(cluster_tol))
    use_unit = abs(k_exp) > 950
    if not use_unit:
        z = z_u * math.ldexp(1.0, k_exp)
        work_poly = p_asc
    else:
        from ._solve_v5 import _GaussQ
        z = z_u
        work_poly = [
            _GaussQ(c[0], c[1]) if c[1] else c[0]
            for c in sc_poly
        ]
    if cluster_tol != "auto":
        tol = float(cluster_tol)
        if use_unit:
            try:
                tol_u = math.ldexp(tol, -k_exp)
            except OverflowError:
                tol_u = math.inf
            return max(int(np.sum(np.abs(z - r) < tol_u)) for r in z), tol
        return max(int(np.sum(np.abs(z - r) < tol)) for r in z), tol
    rho = _inclusion_radii(work_poly, z)
    D = np.abs(z[:, None] - z[None, :])
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        S = np.log((rho[:, None] + rho[None, :]) / np.maximum(D, 1e-320))
    S = np.where(np.isnan(S), 745.0, np.clip(S, -745.0, 745.0))     # 0/0: coincident float roots
    cl = mirkin_partition(S, 0.0)
    big = max(cl, key=len)
    q = len(big)
    thr = max((float(D[i, j]) for i, j in itertools.combinations(big, 2)), default=0.0)
    if q > 1:
        zc = z[big]
        med = complex(float(np.median(zc.real)), float(np.median(zc.imag)))
        cen = (_round_rel(Fr(med.real), 40), _round_rel(Fr(med.imag), 40))
        spread = float(np.max(np.abs(zc - med)))
        others = np.delete(z, big)
        far = float(np.min(np.abs(others - med))) if len(others) else 10.0 * (spread + 1.0)
        lo, hi = max(spread * 1.01, far * 1e-12, 1e-300), far * 0.99
        if len(others) and lo < hi:
            lmag = _shifted_log_mags(work_poly, cen)
            for R in np.geomspace(lo, hi, 24):
                k = _pellet(lmag, Fr(float(R)))
                if k is not None:
                    break
            else:
                k = None
        else:
            k = None
        # only a Pellet-certified cluster raises the order; an uncertified merge (e.g. the
        # ill-conditioned but well separated roots of Wilkinson's polynomial) does not
        q = k if (k is not None and k >= 2) else 1
        if q == 1:
            thr = 0.0
    if use_unit and thr > 0.0:
        try:
            thr = math.ldexp(thr, k_exp)
        except OverflowError:
            thr = math.inf
    return q, thr


# ------------------------------------------------------------------ driver
def _all_regions_disjoint(real_recs, disc_recs):
    """Verify strict pairwise disjointness among all complex discs, real intervals, and real axis."""
    nd = len(disc_recs)
    for i in range(nd):
        ci, r2i = disc_recs[i][0], disc_recs[i][1]
        # Every certified disc represents a strictly non-real root (Im(z) != 0)
        if ci[1] * ci[1] <= r2i:
            return False
        for j in range(i + 1, nd):
            if not _two_discs_disjoint(ci, r2i, disc_recs[j][0], disc_recs[j][1]):
                return False
        for rr in real_recs:
            if not _disc_real_disjoint(ci, r2i, rr[0], rr[1]):
                return False
    return True


def certify_polynomial(exact_high, factors, target_digits, cluster_tol):
    """Certified distinct roots of the polynomial with exact highest-first coefficients.

    ``factors`` = Yun output [(m, Q_m highest-first integral)].  Returns a dict
    with roots (list of complex / Fraction midpoints), multiplicity, intervals
    (('real', lo, hi) Fractions or ('disc', centre (re, im), r²·(n−1)²)),
    q, dps, threshold, sturm_bits.
    """
    p_asc = list(reversed(exact_high))
    while p_asc and p_asc[-1] == 0:
        p_asc.pop()
    maxmult = max(m for m, _ in factors)
    q, thr = cluster_order(p_asc, cluster_tol)
    q = max(q, maxmult)
    dps = q * int(target_digits) + 15
    bits = int(math.ceil(dps * math.log2(10))) + 8
    real_recs = []                                 # [lo, hi, mult, qa_or_None, factor_idx]
    fixed_discs = []                               # (centre, r2n, mult) for exact point complex roots
    cplx_jobs = []                                 # (factor_idx, Q_high, qa_gauss, is_real_poly, mult)
    sturm_bits = 0
    from ._solve_v5 import _GaussQ, _p_divexact, _p_gcd, _p_integral, _p_strip

    # Split every complex-coefficient factor Q(z) = Q_re(z) + i Q_im(z) by g_R = gcd_{Q[x]}(Q_re, Q_im)
    # so all real roots of Q(z) are isolated via the exact real Sturm+Krawczyk pipeline (R40),
    # while Q / g_R has strictly non-real roots only.
    work_factors = []
    for m, Qh in factors:
        cplx = any(hasattr(c, "im") and not isinstance(c, (int, Fr)) and Fr(c.im) != 0 for c in Qh)
        if not cplx:
            Qh_re = [Fr(c.re) if hasattr(c, "re") and not isinstance(c, (int, Fr)) else Fr(c) for c in Qh]
            work_factors.append((m, _p_integral(Qh_re), False))
            continue
        p_re = _p_strip([Fr(c.re) if hasattr(c, "re") and not isinstance(c, (int, Fr)) else Fr(c) for c in Qh])
        p_im = _p_strip([Fr(c.im) if hasattr(c, "im") and not isinstance(c, (int, Fr)) else Fr(0) for c in Qh])
        g_real = _p_gcd(p_re, p_im)
        if len(g_real) > 1:
            work_factors.append((m, _p_integral(g_real), False))
            q_rem = _p_divexact(Qh, g_real)
        else:
            q_rem = Qh
        if len(q_rem) > 1:
            q_rem = _p_integral(q_rem)
            rem_cplx = any(hasattr(c, "im") and not isinstance(c, (int, Fr)) and Fr(c.im) != 0 for c in q_rem)
            if rem_cplx:
                work_factors.append((m, q_rem, True))
            else:
                q_rem_re = [Fr(c.re) if hasattr(c, "re") and not isinstance(c, (int, Fr)) else Fr(c) for c in q_rem]
                work_factors.append((m, _p_integral(q_rem_re), False))

    for fidx, (m, Qh, cplx) in enumerate(work_factors):
        if cplx:
            qa = [_gauss(c) for c in reversed(Qh)]
            while len(qa) > 1 and qa[0] == (0, 0):
                real_recs.append([Fr(0), Fr(0), m, None, -1])
                qa = qa[1:]
            if len(qa) <= 1:
                continue
            if len(qa) == 2:
                r = _cdiv((-qa[0][0], -qa[0][1]), qa[1])
                if r[1] == 0:
                    real_recs.append([r[0], r[0], m, None, -1])
                else:
                    fixed_discs.append((r, Fr(0), m))
                continue
            Qh_trim = [_GaussQ(c[0], c[1]) if c[1] else c[0] for c in reversed(qa)]
            cplx_jobs.append((fidx, Qh_trim, qa, False, m))
            continue
        qa = [int(Fr(c)) for c in reversed(Qh)]
        while len(qa) > 1 and qa[0] == 0:          # exact root 0 (stripped out of deflated qa)
            real_recs.append([Fr(0), Fr(0), m, None, -1])
            qa = qa[1:]
        if len(qa) <= 1:
            continue
        if len(qa) == 2:                           # linear: exact rational root
            r = Fr(-qa[0], qa[1])
            real_recs.append([r, r, m, None, -1])
            continue
        ivs, sb = _isolate_real(qa)
        sturm_bits = max(sturm_bits, sb)
        n_real = 0
        for X in ivs:
            ok, Y = _krawczyk(qa, X, bits)
            if not ok:
                raise PrecisionLoss("polynomial_roots_exact: Krawczyk test failed on an isolated real root")
            # Collapse exact integer roots inside narrow isolated intervals to zero-width rational points
            if Y[1] - Y[0] <= 2:
                c0 = int(Y[0].numerator // Y[0].denominator)
                for cand in (c0 - 1, c0, c0 + 1, c0 + 2):
                    fc = Fr(cand)
                    if Y[0] <= fc <= Y[1] and _ev(qa, fc) == 0:
                        Y = (fc, fc)
                        break
            real_recs.append([Y[0], Y[1], m, None if Y[0] == Y[1] else qa, fidx])
            n_real += 1
        n_cplx = len(qa) - 1 - n_real
        if n_cplx:
            Qr = list(reversed(qa))
            cplx_jobs.append((fidx, Qr, [(Fr(c), Fr(0)) for c in qa], True, m))

    # Enforce strict pairwise disjointness across ALL real intervals from ALL subfactors
    if len(work_factors) > 1 and len(real_recs) > 1:
        max_refine_steps = 16000
        steps = 0
        while True:
            real_recs.sort(key=lambda r: (r[0], r[1]))
            overlap_idx = None
            for i in range(len(real_recs) - 1):
                if real_recs[i][1] >= real_recs[i + 1][0]:
                    overlap_idx = i
                    break
            if overlap_idx is None:
                break
            r1 = real_recs[overlap_idx]
            r2 = real_recs[overlap_idx + 1]
            if r1[0] == r1[1] and r2[0] == r2[1]:
                raise PrecisionLoss("polynomial_roots_exact: distinct square-free factors share an identical root")
            while max(r1[0], r2[0]) <= min(r1[1], r2[1]):
                steps += 1
                if steps > max_refine_steps:
                    raise PrecisionLoss("polynomial_roots_exact: distinct real roots closer than precision cap")
                if r1[0] < r1[1] and (r2[0] == r2[1] or (r1[1] - r1[0]) >= (r2[1] - r2[0])):
                    r1[0], r1[1] = _refine_real_step(r1[3], r1[0], r1[1])
                else:
                    r2[0], r2[1] = _refine_real_step(r2[3], r2[0], r2[1])
            for _ in range(4):
                if r1[0] < r1[1]:
                    r1[0], r1[1] = _refine_real_step(r1[3], r1[0], r1[1])
                if r2[0] < r2[1]:
                    r2[0], r2[1] = _refine_real_step(r2[3], r2[0], r2[1])
            if r1[0] == r1[1]:
                r1[3] = None
            if r2[0] == r2[1]:
                r2[3] = None

    # Certify complex roots and enforce strict cross-factor disjointness against all discs and real intervals
    wp_cross = dps
    max_wp = max(4096, 16 * dps)
    while True:
        disc_recs = list(fixed_discs)
        for fidx, Qh_job, qa_job, is_real_poly, m_job in cplx_jobs:
            reals_for_f = sorted(
                [(rr[0], rr[1]) for rr in real_recs if rr[4] == fidx],
                key=lambda t: t[0],
            ) if is_real_poly else []
            tmp_out = []
            _complex_roots(Qh_job, qa_job, reals_for_f, m_job, wp_cross, tmp_out)
            for _, c, mult_c, (_, r2n) in tmp_out:
                disc_recs.append((c, r2n, mult_c))
        if not disc_recs or _all_regions_disjoint(real_recs, disc_recs):
            break
        wp_cross *= 2
        if wp_cross > max_wp:
            raise PrecisionLoss("polynomial_roots_exact: distinct roots across factors closer than precision cap")
        target_bits = int(math.ceil(wp_cross * math.log2(10))) + 8
        tol_r = Fr(1, 1 << target_bits)
        for rr in real_recs:
            if rr[0] < rr[1] and rr[3] is not None:
                while (rr[1] - rr[0]) > tol_r * max(abs(rr[0]), abs(rr[1]), Fr(1)):
                    rr[0], rr[1] = _refine_real_step(rr[3], rr[0], rr[1])
                    if rr[0] == rr[1]:
                        rr[3] = None
                        break

    out = []
    for lo, hi, m, _, _ in real_recs:
        out.append(("real", (lo + hi) / 2, m, (lo, hi)))
    for c, r2n, m in disc_recs:
        out.append(("disc", c, m, (c, r2n)))
    return dict(roots=out, q=q, dps=max(dps, wp_cross), threshold=thr, sturm_bits=sturm_bits)


def _complex_roots(Q_high, qa, reals, m, dps, out):
    """Certify the non-real roots of a square-free factor by exact Weierstrass discs."""
    n = len(qa) - 1
    wp = dps
    max_wp = max(4096, 16 * dps)
    while wp <= max_wp:
        z = _mp_approx(Q_high, wp)
        bits = int(math.ceil(wp * math.log2(10))) + 8
        z = [(_round_rel(a, bits), _round_rel(b, bits)) for a, b in z]
        if reals is not None and all(c[1] == 0 for c in qa):
            # conjugation-symmetric approximations: real midpoints + exact conjugate pairs
            z.sort(key=lambda t: abs(t[1]))
            nr = len(reals)
            rest = z[nr:]
            upper = sorted([t for t in rest if t[1] > 0], key=lambda t: (t[0], t[1]))
            if 2 * len(upper) != len(rest):
                wp *= 2
                continue
            z = [((a + b) / 2, Fr(0)) for a, b in reals] + upper + [(t[0], -t[1]) for t in upper]
        W = _weierstrass(qa, z)
        if W is not None and _discs_disjoint(W[0], W[1], W[2]) and _discs_tight(W, dps):
            cen, r2, n1 = W
            for i, (c, rr) in enumerate(zip(cen, r2)):
                if reals and i < len(reals) and all(cc[1] == 0 for cc in qa):
                    continue                       # real roots keep their Krawczyk intervals
                out.append(("disc", c, m, (c, rr * n1 * n1)))
            return
        wp *= 2
    raise PrecisionLoss(f"polynomial_roots_exact: could not certify the non-real roots of a degree-{n} factor")
