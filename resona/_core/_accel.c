/* resona._core._accel — optional ISO C99 kernels (pure-numpy fallbacks exist for every one).
 *
 *   golub_welsch(alpha, beta, lens, theta_out, w_out)
 *       Gauss nodes θ and first-component weights w = (S[0, :])² of a batch of Jacobi
 *       matrices, by implicit-shift QL with Wilkinson shifts that rotates only the first
 *       row of the eigenvector matrix (Golub–Welsch 1969): O(k²) per matrix, no k×k storage.
 *   free_cumulants(m, kappa_out) / moments_from_cumulants(kappa, m_out)
 *       the non-crossing moment ↔ free-cumulant recursion M(z) = 1 + Σ κ_n zⁿ M(z)ⁿ.
 *   beta_ppf(p, a, b, out)
 *       Beta(a, b) quantile: Lentz continued fraction for I_x(a, b) + Halley steps.
 *   hessenberg_logabsdet(H, zs, out)
 *       log|det(H − z I)| for an upper-Hessenberg complex H and many z: Gaussian
 *       elimination with partial pivoting between adjacent rows, O(N²) per z.
 *
 * Buffers are passed as C-contiguous float64 / complex128 objects (numpy arrays);
 * the Python wrappers in resona/_accel_py.py validate shapes and dtypes.
 */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static int get_buf(PyObject *o, Py_buffer *b, int writable) {
    return PyObject_GetBuffer(o, b, PyBUF_C_CONTIGUOUS | PyBUF_FORMAT | (writable ? PyBUF_WRITABLE : 0));
}

/* ── Golub–Welsch: symmetric tridiagonal QL with first-row eigenvector tracking ── */
static void gw_one(double *d, double *e, double *z, int n) {
    /* d[0..n-1] diagonal (overwritten by eigenvalues), e[0..n-2] off-diagonal,
       z[0..n-1] first row of the eigenvector matrix (start e_0). */
    int l, m, iter, i;
    double s, r, p, g, f, dd, c, b;
    if (n <= 0) return;
    if (n == 1) { z[0] = 1.0; return; }
    for (i = 0; i < n; i++) z[i] = (i == 0) ? 1.0 : 0.0;
    e[n - 1] = 0.0;
    for (l = 0; l < n; l++) {
        iter = 0;
        do {
            for (m = l; m < n - 1; m++) {
                dd = fabs(d[m]) + fabs(d[m + 1]);
                if (fabs(e[m]) <= 1e-16 * dd) break;
            }
            if (m != l) {
                if (iter++ == 60) break;
                g = (d[l + 1] - d[l]) / (2.0 * e[l]);
                r = hypot(g, 1.0);
                g = d[m] - d[l] + e[l] / (g + (g >= 0 ? fabs(r) : -fabs(r)));
                s = c = 1.0; p = 0.0;
                for (i = m - 1; i >= l; i--) {
                    f = s * e[i]; b = c * e[i];
                    e[i + 1] = (r = hypot(f, g));
                    if (r == 0.0) { d[i + 1] -= p; e[m] = 0.0; break; }
                    s = f / r; c = g / r;
                    g = d[i + 1] - p;
                    r = (d[i] - g) * s + 2.0 * c * b;
                    d[i + 1] = g + (p = s * r);
                    g = c * r - b;
                    f = z[i + 1];                       /* rotate only the first row */
                    z[i + 1] = s * z[i] + c * f;
                    z[i] = c * z[i] - s * f;
                }
                if (r == 0.0 && i >= l) continue;
                d[l] -= p; e[l] = g; e[m] = 0.0;
            }
        } while (m != l);
    }
}

static PyObject *py_golub_welsch(PyObject *self, PyObject *args) {
    PyObject *oa, *ob, *ol, *ot, *ow, *ret = NULL;
    Py_buffer A = {0}, B = {0}, L = {0}, T = {0}, W = {0};
    double *e = NULL, *z = NULL;
    if (!PyArg_ParseTuple(args, "OOOOO", &oa, &ob, &ol, &ot, &ow)) return NULL;
    if (get_buf(oa, &A, 0) || get_buf(ob, &B, 0) || get_buf(ol, &L, 0) ||
        get_buf(ot, &T, 1) || get_buf(ow, &W, 1)) goto done;
    Py_ssize_t p = L.len / (Py_ssize_t)sizeof(long long);
    Py_ssize_t k = p ? A.len / (Py_ssize_t)sizeof(double) / p : 0;
    const double *al = (const double *)A.buf, *be = (const double *)B.buf;
    const long long *lens = (const long long *)L.buf;
    double *th = (double *)T.buf, *w = (double *)W.buf;
    e = (double *)malloc(sizeof(double) * (size_t)(k + 1));
    z = (double *)malloc(sizeof(double) * (size_t)(k + 1));
    if (!e || !z) { PyErr_NoMemory(); goto done; }
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t r = 0; r < p; r++) {
        int n = (int)lens[r];
        if (n <= 0 || n > k) continue;
        double *d = th + r * k;
        for (int i = 0; i < n; i++) d[i] = al[r * k + i];
        for (int i = 0; i < n - 1; i++) e[i] = be[r * (k - 1) + i];
        gw_one(d, e, z, n);
        for (int i = 0; i < n; i++) w[r * k + i] = z[i] * z[i];
        for (int i = 1; i < n; i++) {                /* sort ascending (insertion) */
            double dv = d[i], wv = w[r * k + i]; int j = i - 1;
            while (j >= 0 && d[j] > dv) { d[j + 1] = d[j]; w[r * k + j + 1] = w[r * k + j]; j--; }
            d[j + 1] = dv; w[r * k + j + 1] = wv;
        }
    }
    Py_END_ALLOW_THREADS
    ret = Py_None; Py_INCREF(ret);
done:
    free(e); free(z);
    if (A.buf) PyBuffer_Release(&A);
    if (B.buf) PyBuffer_Release(&B);
    if (L.buf) PyBuffer_Release(&L);
    if (T.buf) PyBuffer_Release(&T);
    if (W.buf) PyBuffer_Release(&W);
    return ret;
}

/* ── free cumulants ↔ moments: P[n][d] = [z^d] M(z)^n, O(N³) flops, no allocation per order ── */
static PyObject *py_free_cumulants(PyObject *self, PyObject *args) {
    PyObject *om, *ok, *ret = NULL; int inverse = 0;
    Py_buffer Mb = {0}, Kb = {0};
    double *m = NULL, *kap = NULL, *P = NULL;
    if (!PyArg_ParseTuple(args, "OO|p", &om, &ok, &inverse)) return NULL;
    if (get_buf(om, &Mb, 0) || get_buf(ok, &Kb, 1)) goto done;
    int N = (int)(Mb.len / (Py_ssize_t)sizeof(double));
    const double *in = (const double *)Mb.buf; double *out = (double *)Kb.buf;
    m = (double *)calloc((size_t)(N + 1), sizeof(double));
    kap = (double *)calloc((size_t)(N + 1), sizeof(double));
    P = (double *)calloc((size_t)(N + 1) * (size_t)(N + 1), sizeof(double));
    if (!m || !kap || !P) { PyErr_NoMemory(); goto done; }
    #define PP(n, d) P[(size_t)(n) * (N + 1) + (d)]
    m[0] = 1.0; PP(0, 0) = 1.0;
    if (!inverse) {                                      /* moments → cumulants */
        for (int j = 1; j <= N; j++) m[j] = in[j - 1];
        for (int n = 1; n <= N; n++)                     /* P[n] = P[n−1] * m  (mod z^{N+1}) */
            for (int d = 0; d <= N; d++) {
                double s = 0.0;
                for (int t = 0; t <= d; t++) s += PP(n - 1, t) * m[d - t];
                PP(n, d) = s;
            }
        for (int j = 1; j <= N; j++) {
            double s = 0.0;
            for (int n = 1; n < j; n++) s += kap[n] * PP(n, j - n);
            kap[j] = m[j] - s;
        }
        for (int j = 1; j <= N; j++) out[j - 1] = kap[j];
    } else {                                             /* cumulants → moments */
        for (int j = 1; j <= N; j++) kap[j] = in[j - 1];
        for (int j = 1; j <= N; j++) {
            for (int n = 1; n <= j; n++) {
                int d = j - n; double s = 0.0;
                for (int t = 0; t <= d; t++) s += PP(n - 1, t) * m[d - t];
                PP(n, d) = s;
            }
            double s = 0.0;
            for (int n = 1; n <= j; n++) s += kap[n] * PP(n, j - n);
            m[j] = s;
        }
        for (int j = 1; j <= N; j++) out[j - 1] = m[j];
    }
    #undef PP
    ret = Py_None; Py_INCREF(ret);
done:
    free(m); free(kap); free(P);
    if (Mb.buf) PyBuffer_Release(&Mb);
    if (Kb.buf) PyBuffer_Release(&Kb);
    return ret;
}

/* ── log|det(H − z I)| for upper-Hessenberg H, many z ── */
/* complex numbers as (re, im) double pairs — the memory layout of numpy complex128;
   no <complex.h>, so the file builds with MSVC as well as GCC/Clang */
static PyObject *py_hess_logdet(PyObject *self, PyObject *args) {
    PyObject *oh, *oz, *oo, *ret = NULL;
    Py_buffer Hb = {0}, Zb = {0}, Ob = {0};
    double *r = NULL, *nx = NULL;
    if (!PyArg_ParseTuple(args, "OOO", &oh, &oz, &oo)) return NULL;
    if (get_buf(oh, &Hb, 0) || get_buf(oz, &Zb, 0) || get_buf(oo, &Ob, 1)) goto done;
    const double *H = (const double *)Hb.buf, *zs = (const double *)Zb.buf;
    double *out = (double *)Ob.buf;
    Py_ssize_t M = Zb.len / (Py_ssize_t)(2 * sizeof(double));
    int n = (int)llround(sqrt((double)(Hb.len / (Py_ssize_t)(2 * sizeof(double)))));
    if (n <= 0) { for (Py_ssize_t q = 0; q < M; q++) out[q] = 0.0; ret = Py_None; Py_INCREF(ret); goto done; }
    r = (double *)malloc(sizeof(double) * 2 * (size_t)n);
    nx = (double *)malloc(sizeof(double) * 2 * (size_t)n);
    if (!r || !nx) { PyErr_NoMemory(); goto done; }
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t q = 0; q < M; q++) {
        double zr = zs[2 * q], zi = zs[2 * q + 1], acc = 0.0;
        memcpy(r, H, sizeof(double) * 2 * (size_t)n);  /* current reduced row j = row 0 */
        r[0] -= zr; r[1] -= zi;
        for (int j = 0; j < n - 1; j++) {
            memcpy(nx + 2 * j, H + 2 * ((size_t)(j + 1) * n + j), sizeof(double) * 2 * (size_t)(n - j));
            nx[2 * (j + 1)] -= zr; nx[2 * (j + 1) + 1] -= zi;
            double *piv = r, *oth = nx;
            if (hypot(nx[2 * j], nx[2 * j + 1]) > hypot(r[2 * j], r[2 * j + 1])) { piv = nx; oth = r; }
            double pr = piv[2 * j], pi = piv[2 * j + 1], pm = hypot(pr, pi);
            acc += log(pm);
            double fr = 0.0, fi = 0.0;                  /* f = oth[j] / piv[j], scale-free */
            if (pm != 0.0 && isfinite(pm)) {
                int ep = 0;
                (void)frexp(fabs(pr) >= fabs(pi) ? fabs(pr) : fabs(pi), &ep);
                double prs = ldexp(pr, -ep), pis = ldexp(pi, -ep);
                double ors = ldexp(oth[2 * j], -ep), ois = ldexp(oth[2 * j + 1], -ep);
                double dn = prs * prs + pis * pis;
                fr = (ors * prs + ois * pis) / dn;
                fi = (ois * prs - ors * pis) / dn;
            }
            for (int c = j + 1; c < n; c++) {          /* oth[c] -= f * piv[c] */
                double ar = piv[2 * c], ai = piv[2 * c + 1];
                oth[2 * c] -= fr * ar - fi * ai; oth[2 * c + 1] -= fr * ai + fi * ar;
            }
            if (oth != r) memcpy(r + 2 * (j + 1), oth + 2 * (j + 1), sizeof(double) * 2 * (size_t)(n - j - 1));
        }
        acc += log(hypot(r[2 * (n - 1)], r[2 * (n - 1) + 1]));
        out[q] = acc;
    }
    Py_END_ALLOW_THREADS
    ret = Py_None; Py_INCREF(ret);
done:
    free(r); free(nx);
    if (Hb.buf) PyBuffer_Release(&Hb);
    if (Zb.buf) PyBuffer_Release(&Zb);
    if (Ob.buf) PyBuffer_Release(&Ob);
    return ret;
}

/* ── Beta quantile: x with I_x(a, b) = p (cancellation-free Stirling-Binet + GL16/Lentz + Halley) ── */
#ifndef M_PI
#define M_PI 3.14159265358979323846264338327950288
#endif

static double binet_delta(double z) {
    double inv = 1.0 / z, inv2 = inv * inv;
    return inv * (1.0 / 12.0 + inv2 * (-1.0 / 360.0 + inv2 * (1.0 / 1260.0 +
           inv2 * (-1.0 / 1680.0 + inv2 * (1.0 / 1188.0 - 691.0 / 360360.0 * inv2)))));
}

static double log1p_minus_x(double t) {
    if (fabs(t) < 1e-2) {
        return t * t * (-0.5 + t * (1.0 / 3.0 + t * (-0.25 + t * (0.2 +
               t * (-1.0 / 6.0 + t * (1.0 / 7.0 - 0.125 * t))))));
    }
    return log1p(t) - t;
}

static double delta_lgamma_sum_c(double a, double b) {
    double s = a + b;
    if (s < 1e-3) {
        return -a * b * (1.6449340668482264 - 1.2020569031595942 * s
               + 0.27058080842778455 * (2.0 * (a * a + b * b) + 3.0 * a * b));
    }
    return lgamma(1.0 + a) + lgamma(1.0 + b) - lgamma(1.0 + s);
}

static double log_beta_c(double a, double b) {
    if (a < 50.0 && b < 50.0) {
        if (a < 1.0 || b < 1.0) {
            return log(a + b) - log(a) - log(b) + delta_lgamma_sum_c(a, b);
        }
        return lgamma(a) + lgamma(b) - lgamma(a + b);
    }
    if (a > b) { double t = a; a = b; b = t; }
    if (a < 50.0) {
        double s = a + b;
        double lga = (a < 1.0) ? (lgamma(1.0 + a) - log(a)) : lgamma(a);
        return lga - (b - 0.5) * log1p(a / b) - a * log(s) + a + binet_delta(b) - binet_delta(s);
    }
    double s = a + b, x0 = a / s, q0 = b / s;
    return a * log(x0) + b * log(q0) - 0.5 * log((s * x0 * q0) / (2.0 * M_PI))
         + binet_delta(a) + binet_delta(b) - binet_delta(s);
}

static double log1p_minus_x(double t);

static double lgamma1p_c(double a) {
    if (a < 1e-3) {
        return a * (-0.5772156649015329 + a * (0.8224670334241132 - 0.40068563438653143 * a));
    }
    return lgamma(1.0 + a);
}

static double binet_diff_c(double b, double a) {
    double s = b + a;
    if (a < 1e-2 * b) {
        double bs = b * s, bs3 = bs * bs * bs;
        return a * (1.0 / (12.0 * bs) - (3.0 * b * s + a * a) / (360.0 * bs3) + 1.0 / (252.0 * bs3 * bs * b));
    }
    return binet_delta(b) - binet_delta(s);
}

static double log_a_beta_c(double a, double b) {
    if (a < 50.0 && b < 50.0) {
        return log1p(a / b) + delta_lgamma_sum_c(a, b);
    }
    if (a < 50.0 && b >= 50.0) {
        double u = a / b;
        double stirling_rem = -(b - 0.5) * log1p_minus_x(u) + 0.5 * u - a * (log(b) + log1p(u));
        return lgamma1p_c(a) + stirling_rem + binet_diff_c(b, a);
    }
    return log(a) + log_beta_c(a, b);
}

/* a*log(x) + b*log(1-x) - lbeta(a, b), free of lgamma cancellation for large a, b */
static double beta_log_bt(double x, double a, double b, double lbeta) {
    if (a >= 10.0 && b >= 10.0) {
        double s = a + b;
        double s_err = (a >= b) ? ((a - s) + b) : ((b - s) + a);
        double p = s * x;
        double D = (p - a) + (fma(s, x, -p) + s_err * x);
        double u = D / a, v = -D / b;
        if (u > -1.0 && v > -1.0) {
            return 0.5 * (log(a / (2.0 * M_PI)) + log(b / s))
                 + a * log1p_minus_x(u) + b * log1p_minus_x(v)
                 + (binet_delta(s) - binet_delta(a) - binet_delta(b));
        }
    }
    return a * log(x) + b * log1p(-x) - lbeta;
}

static double beta_log_pdf(double x, double a, double b, double lbeta) {
    if (a >= 10.0 && b >= 10.0) {
        return beta_log_bt(x, a, b, lbeta) - log(x) - log1p(-x);
    }
    return (a - 1.0) * log(x) + (b - 1.0) * log1p(-x) - lbeta;
}

/* 16-point Gauss-Legendre nodes/weights on [-1, 1] (positive half, symmetric) */
static const double GL16_X[8] = {
    0.095012509837637440185, 0.281603550779258913230,
    0.458016777657227386342, 0.617876244402643748447,
    0.755404408355003033895, 0.865631202387831743880,
    0.944575023073232576078, 0.989400934991649932596
};
static const double GL16_W[8] = {
    0.189450610455068496285, 0.182603415044923588867,
    0.169156519395002538189, 0.149595988816576732081,
    0.124628971255533872052, 0.095158511682492784810,
    0.062253523938647892863, 0.027152459411754094852
};

static double beta_integrate_pdf(double x_lo, double x_hi, int panels, double a, double b, double lbeta) {
    if (x_hi <= x_lo) return 0.0;
    double h = (x_hi - x_lo) / (double)panels, total = 0.0;
    for (int p = 0; p < panels; p++) {
        double pa = x_lo + p * h, pb = pa + h;
        double mid = 0.5 * (pa + pb), half = 0.5 * (pb - pa), s = 0.0;
        for (int k = 0; k < 8; k++) {
            double dx = half * GL16_X[k];
            double t1 = mid - dx, t2 = mid + dx;
            double f1 = (t1 > 0.0 && t1 < 1.0) ? exp(beta_log_pdf(t1, a, b, lbeta)) : 0.0;
            double f2 = (t2 > 0.0 && t2 < 1.0) ? exp(beta_log_pdf(t2, a, b, lbeta)) : 0.0;
            s += GL16_W[k] * (f1 + f2);
        }
        total += half * s;
    }
    return total;
}

static double betacf(double x, double a, double b) {
    const double tiny = 1e-300, eps = 4 * 2.220446049250313e-16;
    double qab = a + b, qap = a + 1.0, qam = a - 1.0, c = 1.0, d = 1.0 - qab * x / qap, h, de, aa;
    if (fabs(d) < tiny) d = tiny;
    d = 1.0 / d; h = d;
    for (int m = 1; m <= 4000; m++) {
        int m2 = 2 * m;
        aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d; if (fabs(d) < tiny) d = tiny;
        c = 1.0 + aa / c; if (fabs(c) < tiny) c = tiny;
        d = 1.0 / d; h *= d * c;
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d; if (fabs(d) < tiny) d = tiny;
        c = 1.0 + aa / c; if (fabs(c) < tiny) c = tiny;
        d = 1.0 / d; de = d * c; h *= de;
        if (fabs(de - 1.0) < eps) break;
    }
    return h;
}

static double betainc_c(double x, double a, double b, double lbeta, double log_ab, double log_ba) {
    if (x <= 0.0) return 0.0;
    if (x >= 1.0) return 1.0;
    if (a == b && x == 0.5) return 0.5;
    if (a >= 150.0 && b >= 150.0) {
        double s = a + b, x0 = a / s, q0 = b / s;
        double sigma = sqrt(x0 * q0 / s);
        if (a == b && x >= 0.5 - 0.5 * sigma && x <= 0.5 + 0.5 * sigma) {
            if (x < 0.5) return 0.5 - beta_integrate_pdf(x, 0.5, 1, a, b, lbeta);
            return 0.5 + beta_integrate_pdf(0.5, x, 1, a, b, lbeta);
        }
        if (fabs(x - x0) <= 16.0 * sigma) {
            if (x <= x0) {
                double lo = x - 12.0 * sigma;
                if (lo < 0.0) lo = 0.0;
                return beta_integrate_pdf(lo, x, 6, a, b, lbeta);
            } else {
                double hi = x + 12.0 * sigma;
                if (hi > 1.0) hi = 1.0;
                return 1.0 - beta_integrate_pdf(x, hi, 6, a, b, lbeta);
            }
        }
    }
    if (a >= 10.0 && b >= 10.0) {
        double bt = exp(beta_log_bt(x, a, b, lbeta));
        if (x < (a + 1.0) / (a + b + 2.0)) return bt * betacf(x, a, b) / a;
        return 1.0 - bt * betacf(1.0 - x, b, a) / b;
    }
    double lx = log(x), l1x = log1p(-x);
    if (x < (a + 1.0) / (a + b + 2.0)) return exp(a * lx + b * l1x - log_ab) * betacf(x, a, b);
    return 1.0 - exp(a * lx + b * l1x - log_ba) * betacf(1.0 - x, b, a);
}

static double beta_hyp_delta_c(double x, double a, double b) {
    double s_tail = 0.0, term = 1.0;
    for (int k = 1; k < 128; k++) {
        term *= ((k - b) / (double)k) * x;
        double add = term / (a + (double)k);
        s_tail += add;
        if (add <= 1e-16 * (s_tail > 1e-300 ? s_tail : 1e-300)) break;
    }
    return a * s_tail;
}

static double beta_ppf_small_left(double q, double one_minus_q, double a, double b, double log_ab, double log_ba) {
    /* Solves ln I_{e^u}(a, b) = ln q for u = ln x <= ln(0.5) without x-space underflow or log_ab cancellation */
    const double u_sub = -744.4400719213812;          /* ln(nextafter(0.0, 1.0)) */
    const double ln_half = -0.693147180559945309417;
    const double eps = 2.220446049250313e-16;
    double log_q = (q <= 0.5) ? log(q) : log1p(-one_minus_q);
    double rhs;
    if (a < 50.0 && b < 50.0) {
        double dlg = delta_lgamma_sum_c(a, b);
        if (q >= 0.5 * (b / (a + b))) rhs = log1p((a * q - b * one_minus_q) / b) + dlg;
        else rhs = log_q + log1p(a / b) + dlg;
    } else {
        rhs = log_q + log_ab;
    }
    if (rhs <= a * (u_sub - 0.693147180559945309417)) return 0.0;
    double lo = -745.2, hi = ln_half + 1e-15;
    double u = rhs / a;
    if (u < -744.4) u = -744.4;
    if (u > ln_half) u = ln_half;
    int use_hyp = (b <= 1.0);
    double thresh = (a + 1.0) / (a + b + 2.0);
    for (int it = 0; it < 48; it++) {
        double xv = exp(u), err, dl;
        if (use_hyp) {
            double dser = beta_hyp_delta_c(xv, a, b);
            err = (a * u + log1p(dser)) - rhs;
            dl = a * exp((b - 1.0) * log1p(-xv)) / (1.0 + dser);
        } else if (xv < thresh) {
            double cf = betacf(xv, a, b);
            err = (a * u + b * log1p(-xv) + log(cf)) - rhs;
            dl = a / ((1.0 - xv) * cf);
        } else {
            double cf = betacf(1.0 - xv, b, a);
            double comp = exp(a * u + b * log1p(-xv) - log_ba) * cf;
            if (comp >= 1.0) comp = 1.0 - 1e-16;
            if (comp < 0.0) comp = 0.0;
            err = (log1p(-comp) + log_ab) - rhs;
            double denom = (1.0 - comp) > 1e-300 ? (1.0 - comp) : 1e-300;
            dl = a * exp(a * u + (b - 1.0) * log1p(-xv) - log_ab) / denom;
        }
        if (err == 0.0) break;
        if (err < 0.0 && u > lo) lo = u;
        else if (err > 0.0 && u < hi) hi = u;
        double scale = fabs(u) > 1.0 ? fabs(u) : 1.0;
        if ((hi - lo) <= 2.0 * eps * scale) {
            u = 0.5 * (lo + hi);
            break;
        }
        double un;
        if (dl > 0.0 && isfinite(dl)) {
            double step_u = err / dl;
            double cand = u - step_u;
            if (isfinite(cand) && (cand == u || fabs(step_u) <= 2.0 * eps * scale)) {
                if (cand > lo && cand < hi) u = cand;
                break;
            }
            un = (isfinite(cand) && cand > lo && cand < hi) ? cand : 0.5 * (lo + hi);
        } else {
            un = 0.5 * (lo + hi);
        }
        double du = fabs(un - u);
        u = un;
        if (du <= 2.0 * eps * scale) break;
    }
    double out = exp(u);
    return out > 0.5 ? 0.5 : (out < 0.0 ? 0.0 : out);
}

static double beta_mid(double lo, double hi, double x) {
    if (lo <= 0.0) return 0.5 * x;
    if (hi > 16.0 * lo) {
        double g = sqrt(lo * hi);
        if (g > lo && g < hi) return g;
    }
    return 0.5 * (lo + hi);
}

static double beta_ppf_core(double p, double a, double b, double lbeta, double log_ab, double log_ba, double hi_init) {
    /* Solves I_x(a, b) = p on (0, hi_init] for a >= 1, b >= 1 */
    double x, a1 = a - 1.0, b1 = b - 1.0;
    double lo = 0.0, hi = hi_init;
    if (a >= 150.0 && b >= 150.0 && p >= 1e-25 && p <= 1.0 - 1e-25) {
        double s = a + b, x0 = a / s, sigma = sqrt(x0 * (b / s) / s);
        double lo_cand = x0 - 15.0 * sigma;
        if (lo_cand > 0.0 && lo_cand < hi && betainc_c(lo_cand, a, b, lbeta, log_ab, log_ba) < p) lo = lo_cand;
        double hi_cand = x0 + 15.0 * sigma;
        if (hi_cand > lo && hi_cand < hi && betainc_c(hi_cand, a, b, lbeta, log_ab, log_ba) > p) hi = hi_cand;
    }
    {                                                    /* Numerical Recipes invbetai start */
        double pp = (p < 0.5) ? p : 1.0 - p, t = sqrt(-2.0 * log(pp));
        double xg = (2.30753 + t * 0.27061) / (1.0 + t * (0.99229 + t * 0.04481)) - t;
        if (p < 0.5) xg = -xg;
        double al = (xg * xg - 3.0) / 6.0, h = 2.0 / (1.0 / (2.0 * a - 1.0) + 1.0 / (2.0 * b - 1.0));
        double w = xg * sqrt(al + h) / h - (1.0 / (2.0 * b - 1.0) - 1.0 / (2.0 * a - 1.0)) * (al + 5.0 / 6.0 - 2.0 / (3.0 * h));
        x = a / (a + b * exp(2.0 * w));
    }
    if (x < 1e-300) x = 1e-300;
    if (lo > 0.0 && x <= lo) x = 0.5 * (lo + hi);
    if (x >= hi) x = (lo > 0.0) ? 0.5 * (lo + hi) : ((hi <= 0.5) ? (0.5 - 1e-16) : (1.0 - 1e-16));
    for (int it = 0; it < 64; it++) {
        double cdf = betainc_c(x, a, b, lbeta, log_ab, log_ba);
        double err = cdf - p;
        if (err == 0.0) break;
        if (err < 0.0 && x > lo) lo = x;
        else if (err > 0.0 && x < hi) hi = x;
        double scale = x > 1e-300 ? x : 1e-300;
        if ((hi - lo) <= 1e-15 * scale) {
            x = 0.5 * (lo + hi);
            break;
        }
        double tt = exp(beta_log_pdf(x, a, b, lbeta));
        double xn;
        if (tt > 0.0 && isfinite(tt)) {
            double u = err / tt, g = u * (a1 / x - b1 / (1.0 - x));
            double step = u / (1.0 - 0.5 * (g < 1.0 ? g : 1.0));
            if (isfinite(step)) {
                if (fabs(step) <= 5e-16 * scale) {
                    xn = x - step;
                    if (xn >= lo && xn <= hi) x = xn;
                    break;
                }
                xn = x - step;
                if (!(xn > lo && xn < hi)) xn = beta_mid(lo, hi, x);
            } else {
                xn = beta_mid(lo, hi, x);
            }
        } else {
            xn = beta_mid(lo, hi, x);
        }
        double dx = fabs(xn - x);
        x = xn;
        if (dx <= 5e-16 * scale) break;
    }
    return x;
}

static double beta_ppf_one(double p, double a, double b, double lbeta, double log_ab, double log_ba, double p_mid) {
    if (p <= 0.0) return 0.0;
    if (p >= 1.0) return 1.0;
    if (p == p_mid) return 0.5;
    if (a < 1.0 || b < 1.0) {
        if (p > p_mid) return 1.0 - beta_ppf_small_left(1.0 - p, p, b, a, log_ba, log_ab);
        return beta_ppf_small_left(p, 1.0 - p, a, b, log_ab, log_ba);
    }
    if (p > p_mid) return 1.0 - beta_ppf_core(1.0 - p, b, a, lbeta, log_ba, log_ab, 0.5);
    return beta_ppf_core(p, a, b, lbeta, log_ab, log_ba, 0.5);
}

static PyObject *py_beta_ppf(PyObject *self, PyObject *args) {
    PyObject *op, *oo, *ret = NULL; double a, b;
    Py_buffer Pb = {0}, Ob = {0};
    if (!PyArg_ParseTuple(args, "OddO", &op, &a, &b, &oo)) return NULL;
    if (get_buf(op, &Pb, 0) || get_buf(oo, &Ob, 1)) goto done;
    Py_ssize_t n = Pb.len / (Py_ssize_t)sizeof(double);
    const double *pv = (const double *)Pb.buf; double *out = (double *)Ob.buf;
    double lbeta = log_beta_c(a, b);
    double log_ab = log_a_beta_c(a, b);
    double log_ba = (a == b) ? log_ab : log_a_beta_c(b, a);
    double p_mid = (a == b) ? 0.5 : betainc_c(0.5, a, b, lbeta, log_ab, log_ba);
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t i = 0; i < n; i++) out[i] = beta_ppf_one(pv[i], a, b, lbeta, log_ab, log_ba, p_mid);
    Py_END_ALLOW_THREADS
    ret = Py_None; Py_INCREF(ret);
done:
    if (Pb.buf) PyBuffer_Release(&Pb);
    if (Ob.buf) PyBuffer_Release(&Ob);
    return ret;
}

static PyMethodDef Methods[] = {
    {"golub_welsch", py_golub_welsch, METH_VARARGS, "batched Gauss nodes and first-row weights"},
    {"free_cumulants", py_free_cumulants, METH_VARARGS, "moments <-> free cumulants (inverse=True)"},
    {"hessenberg_logabsdet", py_hess_logdet, METH_VARARGS, "log|det(H - z I)| for upper-Hessenberg H"},
    {"beta_ppf", py_beta_ppf, METH_VARARGS, "Beta(a, b) quantile for an array of probabilities"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef Mod = {PyModuleDef_HEAD_INIT, "_accel", "optional C99 kernels for resona", -1, Methods};

PyMODINIT_FUNC PyInit__accel(void) { return PyModule_Create(&Mod); }
