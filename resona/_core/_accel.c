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
            double fr = 0.0, fi = 0.0;                  /* f = oth[j] / piv[j] */
            if (pm != 0.0) {
                double d = pr * pr + pi * pi, orr = oth[2 * j], oi = oth[2 * j + 1];
                fr = (orr * pr + oi * pi) / d; fi = (oi * pr - orr * pi) / d;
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

/* ── Beta quantile: x with I_x(a, b) = p (Lentz continued fraction + Halley) ── */
static double betacf(double x, double a, double b) {
    const double tiny = 1e-300, eps = 4 * 2.220446049250313e-16;
    double qab = a + b, qap = a + 1.0, qam = a - 1.0, c = 1.0, d = 1.0 - qab * x / qap, h, de, aa;
    if (fabs(d) < tiny) d = tiny;
    d = 1.0 / d; h = d;
    for (int m = 1; m <= 300; m++) {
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

static double betainc_c(double x, double a, double b, double lbeta) {
    if (x <= 0.0) return 0.0;
    if (x >= 1.0) return 1.0;
    double bt = exp(a * log(x) + b * log1p(-x) - lbeta);
    if (x < (a + 1.0) / (a + b + 2.0)) return bt * betacf(x, a, b) / a;
    return 1.0 - bt * betacf(1.0 - x, b, a) / b;
}

static double beta_ppf_one(double p, double a, double b, double lbeta) {
    if (p <= 0.0) return 0.0;
    if (p >= 1.0) return 1.0;
    double x, a1 = a - 1.0, b1 = b - 1.0;
    if (a >= 1.0 && b >= 1.0) {                          /* Numerical Recipes invbetai start */
        double pp = (p < 0.5) ? p : 1.0 - p, t = sqrt(-2.0 * log(pp));
        double xg = (2.30753 + t * 0.27061) / (1.0 + t * (0.99229 + t * 0.04481)) - t;
        if (p < 0.5) xg = -xg;
        double al = (xg * xg - 3.0) / 6.0, h = 2.0 / (1.0 / (2.0 * a - 1.0) + 1.0 / (2.0 * b - 1.0));
        double w = xg * sqrt(al + h) / h - (1.0 / (2.0 * b - 1.0) - 1.0 / (2.0 * a - 1.0)) * (al + 5.0 / 6.0 - 2.0 / (3.0 * h));
        x = a / (a + b * exp(2.0 * w));
    } else {
        double lna = log(a / (a + b)), lnb = log(b / (a + b));
        double t = exp(a * lna) / a, u = exp(b * lnb) / b, w = t + u;
        x = (p < t / w) ? pow(a * w * p, 1.0 / a) : 1.0 - pow(b * w * (1.0 - p), 1.0 / b);
    }
    if (x < 1e-300) x = 1e-300;
    if (x > 1.0 - 1e-16) x = 1.0 - 1e-16;
    for (int it = 0; it < 60; it++) {
        double err = betainc_c(x, a, b, lbeta) - p;
        double tt = exp(a1 * log(x) + b1 * log1p(-x) - lbeta);
        double u = err / tt, g = u * (a1 / x - b1 / (1.0 - x));
        double step = u / (1.0 - 0.5 * (g < 1.0 ? g : 1.0));
        if (!isfinite(step)) step = 0.0;
        double xn = x - step;
        if (xn <= 0.0) xn = 0.5 * x;
        if (xn >= 1.0) xn = 0.5 * (x + 1.0);
        double dx = fabs(xn - x); x = xn;
        if (dx <= 1e-15 * (x > 1e-300 ? x : 1e-300)) break;
    }
    return x;
}

static PyObject *py_beta_ppf(PyObject *self, PyObject *args) {
    PyObject *op, *oo, *ret = NULL; double a, b;
    Py_buffer Pb = {0}, Ob = {0};
    if (!PyArg_ParseTuple(args, "OddO", &op, &a, &b, &oo)) return NULL;
    if (get_buf(op, &Pb, 0) || get_buf(oo, &Ob, 1)) goto done;
    Py_ssize_t n = Pb.len / (Py_ssize_t)sizeof(double);
    const double *pv = (const double *)Pb.buf; double *out = (double *)Ob.buf;
    double lbeta = lgamma(a) + lgamma(b) - lgamma(a + b);
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t i = 0; i < n; i++) out[i] = beta_ppf_one(pv[i], a, b, lbeta);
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
