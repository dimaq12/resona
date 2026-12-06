"""
resona showcase: thirteen head-to-heads across the seven subsystems.

Each act runs one resona routine and the standard first tool on the same
data, and prints both errors against a known answer.  Nothing is asserted by
hand; every number below is computed in this run.

   act  subsystem  resona routine                     baseline / control        data
    1   dynamics   reduced_order_model                POD (SVD)                 travelling soliton, rank 2
    2   dynamics   koopman (affine, Schur–Cohn)       plain DMD                 gradient descent toward w* ≠ 0
    3   operator   NonHermitianSpectrum.certify       raw Arnoldi Ritz values   Grcar(200) + 5 planted modes
    4   rmt        weyl_exponent (cross-ratio)        log-ratio                 levels seen through a shifted resolvent
    5   free       caustic_time                       shock_time (grid read)    unequal-weight band merger
    6   algebra    cross_similarity                   none                      Thue–Morse vs ABAB Trotter schedules
    7   defect     dispersion_phase                   none                      advection–diffusion read from BE error
    8   operator   from_measure(ref_measure)          unshifted tail            inverse Sturm–Liouville, 12 of 40 modes
    9   rmt        mp_rank, clean_covariance          naive PR, loo=False       sketch rank; spiked covariance
   10   dynamics   spectral_hessian; local_density    first-order kernel W      avoided crossing; 3D Anderson model
   11   rmt        beta_levels(ref=(λ_D1, λ_D2))      Beta closure / one ref    transfer to D = 1024
   12   defect     hard_points(E=None / 'auto')       E fixed                   transitions with unknown energy
   13   solve      nonsmooth_ravine(verify_quasidiff) plain r-algorithm         a Clarke point that is not a minimum

Limits.  The baselines are the standard first tools, not the best possible
alternatives, and each act uses the regime its routine was designed for.  For
example, reduced_order_model is meant for transport; on a diffusing field it
ties with POD.

Run:  python3 examples/showcase.py        (about a minute on a laptop)
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import scipy.sparse as sp
from scipy.linalg import expm, eigh_tridiagonal
from resona import operator, free, rmt, algebra, dynamics, defect, solve

board = []
rel = lambda a, b: float(np.linalg.norm(a - b) / np.linalg.norm(b))


def act(title):
    print(f"\n── {title} " + "─" * max(0, 70 - len(title)))


T0 = time.perf_counter()

# 1. reduced_order_model vs POD
act("1  dynamics.reduced_order_model vs POD: a travelling sech² soliton, rank 2")
nx, nt = 256, 120
x = np.linspace(0, 2 * np.pi, nx, endpoint=False)
sol = lambda t: 1 / np.cosh(np.angle(np.exp(1j * (x - 0.04 * t - 1))) / 0.2) ** 2
U = np.column_stack([sol(t) for t in range(nt)])
rec, predict_at = dynamics.reduced_order_model(U, rank=2)
a, s_, b = np.linalg.svd(U, full_matrices=False)
pod = (a[:, :2] * s_[:2]) @ b[:2]
e_sh, e_pod, e_fc = rel(rec, U), rel(pod, U), rel(predict_at(nt + 30), sol(nt + 30))
print(f"  rank-2 reconstruction: reduced_order_model {e_sh:.1e}   POD {e_pod:.1%}")
print(f"  forecast t = {nt}+30 (out of sample): reduced_order_model {e_fc:.1e}")
board.append(("reduced_order_model (r=2)", f"{e_sh:.1e}", f"POD {e_pod:.0%}"))

# 2. affine Koopman vs plain DMD
act("2  dynamics.koopman (affine) vs plain DMD: gradient descent toward w* ≠ 0")
rng = np.random.default_rng(2)
d = 40
Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
H = Q @ np.diag(np.geomspace(0.05, 1.0, d)) @ Q.T
w_star = 3 * rng.standard_normal(d)
w = np.zeros(d); traj = [w]
for _ in range(50):
    w = w - 0.9 * H @ (w - w_star); traj.append(w)
X = np.column_stack(traj)
true_rho = 1 - 0.9 * 0.05
plain = dynamics.koopman(X, affine=False)
aff = dynamics.koopman(X)                                 # affine=True is the default
print(f"  true spectral radius {true_rho:.4f} (the iteration converges)")
print(f"  plain DMD:  radius {plain.spectral_radius:.4f}, Schur–Cohn stable = {plain.schur_stable}"
      f"   (the offset w* appears as a spurious mode)")
print(f"  affine fit: radius {aff.spectral_radius:.4f}, Schur–Cohn stable = {aff.schur_stable}"
      f" (exact = {aff.certificate.schur_exact}), certificate accept = {aff.certificate.accept}")
e_rho = abs(aff.spectral_radius - true_rho)
board.append(("koopman(affine) radius", f"{e_rho:.1e}", f"DMD radius {plain.spectral_radius:.3f}"))

# 3. certified non-Hermitian Ritz values
act("3  operator.NonHermitianSpectrum.certify: Arnoldi ghosts dropped, 0 extra matvecs")
n = 200
G = (np.diag(-np.ones(n - 1), -1) + np.eye(n) + np.diag(np.ones(n - 1), 1)
     + np.diag(np.ones(n - 2), 2) + np.diag(np.ones(n - 3), 3))
planted = np.array([6.0, 7.0, 8.0, -4.0, -5.0])
A3 = np.zeros((n + 5, n + 5)); A3[:n, :n] = G; A3[n:, n:] = np.diag(planted)
c = operator.probe(A3, hermitian=False, krylov_dim=48, probes=2)
cc = c.certify(0.02)
miss = max(np.min(np.abs(cc.nodes - p)) for p in planted)
print(f"  raw Ritz cloud {len(c.nodes)} values, certified {len(cc.nodes)}; "
      f"all 5 planted modes recovered to {miss:.1e}")
print("  (certified: small residual, isolated error disk, stable across probes;")
print("   the rest are numerical-range ghosts of the non-normal Grcar block)")
board.append(("certify (Grcar + 5)", f"{miss:.1e}", f"{len(c.nodes)}→{len(cc.nodes)} nodes"))

# 4. weyl_exponent
act("4  rmt.weyl_exponent: Weyl law seen through a shift and a resolvent")
lev = np.arange(1, 4097.0) ** 1.5
seen = 1.0 / (-5.0 - (lev + 1000.0))                     # unknown E₀ and a resolvent
a_proj, _ = rmt.weyl_exponent(seen)
try:
    a_log, _ = rmt.weyl_exponent(seen, projective=False)
except ValueError:
    a_log = float("nan")                                   # negative levels: undefined
a_shift, _ = rmt.weyl_exponent(lev + 1000.0, projective=False)
print(f"  true α = 1.5   cross-ratio: {a_proj:.9f}   log-ratio on the resolvent: {a_log:+.4f}"
      f"   log-ratio on the shift alone: {a_shift:.4f}")
board.append(("weyl_exponent (Möbius)", f"{abs(a_proj - 1.5):.1e}",
              f"log-ratio {a_log:+.2f} (resolvent) / {a_shift:.3f} (shift)"))

# 5. caustic time
act("5  free.caustic_time vs free.shock_time: unequal-weight band merger")
s5 = operator.HermitianSpectrum(np.array([-1.0, 1.0]), np.array([0.2, 0.8]))
exact5 = 2.0 ** 2 / (0.2 ** (1 / 3) + 0.8 ** (1 / 3)) ** 3
t0 = time.perf_counter(); tc = free.caustic_time(s5).t_c; dt = time.perf_counter() - t0
t0 = time.perf_counter(); tf = free.shock_time(s5); dtf = time.perf_counter() - t0
fill = "None (the midpoint probe misses the off-centre gap)" if tf is None else f"{tf:.4f}"
print(f"  exact (Δλ)²/(w₁^⅓+w₂^⅓)³ = {exact5!r}")
print(f"  caustic_time {tc!r} in {dt * 1e3:.2f} ms   |   shock_time (2% fill) {fill} in {dtf * 1e3:.0f} ms")
board.append(("caustic_time", f"{abs(tc - exact5) / exact5:.1e}",
              "shock_time " + ("None" if tf is None else f"{abs(tf - exact5) / exact5:.0%}")))

# 6. order matrix and Trotter error
act("6  algebra.cross_similarity: the commutator term of a Trotter schedule")
L = 4096
abab = np.arange(L) % 2
tm = np.array([bin(i).count("1") % 2 for i in range(L)])
Kab = algebra.cross_similarity(abab, whiten=False)[0][0, 1]
Zab = algebra.cross_similarity(abab)[0][0, 1]
Ktm = algebra.cross_similarity(tm, whiten=False)[0]
Xp, Zp = np.array([[0, 1], [1, 0]], complex), np.diag([1.0 + 0j, -1.0])
ops = [1j * Xp, 1j * Zp]
h = 2.0 / L                                                  # total time 1 per letter
exact6 = expm(h * (L / 2) * (ops[0] + ops[1]))
steps = [expm(h * o) for o in ops]
def trotter(seq):
    P = np.eye(2, dtype=complex)
    for s in seq:
        P = steps[s] @ P
    return np.linalg.norm(P - exact6, 2)
e_ab, e_tm = trotter(abab), trotter(tm)
print(f"  ABAB:       K_01 = {int(Kab):+d} ≠ 0, so Ω₂ = (h²/2)·K·[A,B] survives   Trotter error {e_ab:.2e}")
print(f"              (whitened Z_01 = {Zab:+.2f} is shuffle-typical: Z tests order, K sizes the commutator)")
print(f"  Thue–Morse: K ≡ {int(np.abs(Ktm).max())}  (order-balanced)       Trotter error {e_tm:.2e}"
      f"   ({e_ab / e_tm:.0f}× smaller, same {L} gates)")
board.append(("cross_similarity, Thue–Morse", f"{e_tm:.1e}", f"ABAB {e_ab:.1e}"))

# 7. dispersion phase
act("7  defect.dispersion_phase: damping and signed dispersion from backward-Euler error")
nx7, nu, cvel, tt = 128, 0.05, 0.8, 1.0
k7 = np.fft.fftfreq(nx7, 1.0 / nx7)
u0 = np.exp(-((np.linspace(0, 2 * np.pi, nx7, endpoint=False) - np.pi) ** 2) / 0.3)
def be(nsteps):                     # black-box BE solver (FFT inside), u_t = ν u_xx − c u_x
    dt_ = tt / nsteps; u = np.fft.fft(u0)
    for _ in range(nsteps):
        u = u / (1 + dt_ * (nu * k7 ** 2 + 1j * cvel * k7))
    return u
n7 = 2048
P1, P2, P4 = be(n7), be(2 * n7), be(4 * n7)
lam_hat = defect.dispersion_phase(P1, P2, tt, n7, P_4n=P4)
lam_true = nu * k7 ** 2 + 1j * cvel * k7
sel = (np.abs(k7) >= 1) & (np.abs(k7) <= 8)
e7 = float(np.max(np.abs(lam_hat[sel] - lam_true[sel]) / np.abs(lam_true[sel])))
print(f"  modes |k| = 1..8: rel. error {e7:.1e}; e.g. k=+3: {lam_hat[3]:.6f}"
      f" (true {lam_true[3]:.6f}),  k=−3: {lam_hat[-3]:.6f}")
board.append(("dispersion_phase (adv-diff)", f"{e7:.1e}", "|D_n| is blind to the sign"))

# 8. inverse Sturm–Liouville
act("8  operator.from_measure(ref_measure): inverse Sturm–Liouville from 12 of 40 modes")
N8, M8 = 40, 12
hh = np.pi / (N8 + 1); xs8 = np.arange(1, N8 + 1) * hh
H0 = (2 * np.eye(N8) - np.eye(N8, k=1) - np.eye(N8, k=-1)) / hh ** 2
q = 2.5 + np.cos(2 * xs8)
l0, V0 = np.linalg.eigh(H0); w0 = V0[0] ** 2
l1, V1 = np.linalg.eigh(H0 + np.diag(q)); w1 = V1[0] ** 2
a0, _ = operator.from_measure(l0, w0)
qerr = lambda al: rel(al - a0, q)
e_naive = qerr(operator.from_measure(np.r_[l1[:M8], l0[M8:]], np.r_[w1[:M8], w0[M8:]])[0])
e_omega = qerr(operator.from_measure(l1[:M8], w1[:M8], ref_measure=(l0, w0))[0])
print(f"  potential q error: unshifted free tail {e_naive:.1%}   Weyl-shifted completion {e_omega:.1%}"
      f"   ({e_naive / e_omega:.0f}×)")
board.append(("from_measure(ref_measure)", f"{e_omega:.1%}", f"naive tail {e_naive:.0%}"))

# 9. mp_rank and clean_covariance
act("9  rmt.mp_rank / rmt.clean_covariance: rank and spikes under Marchenko–Pastur noise")
rng = np.random.default_rng(1)
N9, r9, p9 = 1000, 60, 32
Ua, _ = np.linalg.qr(rng.standard_normal((N9, r9))); Va, _ = np.linalg.qr(rng.standard_normal((N9, r9)))
sv9 = 1 + 0.5 * np.cos(2 * np.pi * np.arange(r9) / r9)
A9 = (Ua * sv9) @ Va.T
pr_true = (sv9 ** 2).sum() ** 2 / (sv9 ** 4).sum()
_, eff = rmt.mp_rank(A9, probes=p9)
Y = A9 @ np.random.default_rng(0).standard_normal((N9, p9))
naive = np.linalg.norm(Y) ** 4 / np.linalg.norm(Y.T @ Y) ** 2
print(f"  effective rank (truth {pr_true:.1f}) from {p9} matvecs: mp_rank {eff:.1f}"
      f" ({abs(eff - pr_true) / pr_true:.1%})   naive sketch PR {naive:.1f} ({abs(naive - pr_true) / pr_true:.0%})")
Nc, Tc = 400, 800
dc = np.ones(Nc); dc[:3] = [60, 25, 10]
Xc = np.random.default_rng(0).standard_normal((Tc, Nc)) * np.sqrt(dc)
lc, Uc = np.linalg.eigh(Xc.T @ Xc / Tc)
oracle = np.einsum("ni,n,ni->i", Uc, dc, Uc)
xi0 = rmt.clean_covariance(lc, Nc / Tc, loo=False).eigenvalues
xi1 = rmt.clean_covariance(lc, Nc / Tc).eigenvalues        # leave-one-out (default)
top = lambda xi: abs(xi[-1] - oracle[-1]) / oracle[-1]
bulk = lambda xi: np.linalg.norm(xi[:-3] - oracle[:-3])
print(f"  top spike (oracle {oracle[-1]:.1f}): loo=False {xi0[-1]:.1f} ({top(xi0):.0%} off)"
      f"   loo=True (default) {xi1[-1]:.1f} ({top(xi1):.1%} off)")
print(f"  bulk Frobenius distance to the oracle: loo=False {bulk(xi0):.3f}   default {bulk(xi1):.3f}")
_, eff128 = rmt.mp_rank(A9, probes=128)
print(f"  with 128 matvecs: mp_rank {eff128:.1f} ({abs(eff128 - pr_true) / pr_true:.1%});"
      " a ratio of unbiased U-statistics, its scatter shrinks with the number of probes")
board.append(("mp_rank (p=32 / 128)", f"{abs(eff - pr_true) / pr_true:.0%} / {abs(eff128 - pr_true) / pr_true:.1%}",
              f"naive PR {abs(naive - pr_true) / pr_true:.0%} (p=32)"))
board.append(("clean_covariance top spike", f"{top(xi1):.1%}", f"loo=False {top(xi0):.0%}"))

# 10. spectral Hessian at W = 0, typical LDOS
act("10 dynamics.spectral_hessian at W = 0; operator.local_density(typical) on 3D Anderson")
gap = 0.05
A10 = np.array([[0.0, gap], [gap, 0.0]]); B10 = np.diag([1.0, -1.0])
l10, V10 = np.linalg.eigh(A10)
W10 = dynamics.response_kernel_from_eigenbasis(V10, [B10]).ravel()
H10 = dynamics.spectral_hessian(l10, V10, [B10]).ravel()
print(f"  avoided-crossing apex: W = {W10} (first order is blind)   H = {H10}   (exact ∓1/Δ = ∓{1 / gap:g})")
Lz = 8; Nz = Lz ** 3
T1 = sp.diags([1.0, 1.0], [-1, 1], shape=(Lz, Lz)).tolil(); T1[0, Lz - 1] = T1[Lz - 1, 0] = 1
T1 = T1.tocsr(); I1 = sp.eye(Lz)
lap = -(sp.kron(sp.kron(T1, I1), I1) + sp.kron(sp.kron(I1, T1), I1) + sp.kron(sp.kron(I1, I1), T1))
sites = np.eye(Nz)[:, np.random.default_rng(1).choice(Nz, 32, replace=False)]
xs10 = np.linspace(-1, 1, 21)
ratios = []
for Wd in (0.5, 8.0, 16.5, 30.0):
    Hd = (lap + sp.diags(Wd * np.random.default_rng(0).uniform(-0.5, 0.5, Nz))).tocsr()
    m = operator.local_density(Hd, sites, xs10, k=150, eta=0.01)
    ty = operator.local_density(Hd, sites, xs10, k=150, eta=0.01, typical=True)
    ratios.append(ty.sum() / m.sum())
print("  ρ_typ/ρ_mean at W = 0.5, 8, 16.5 (≈W_c), 30:  " + "  ".join(f"{v:.2f}" for v in ratios))
board.append(("spectral_hessian at W=0", f"{np.abs(np.abs(H10) - 1 / gap).max():.1e}", "W = 0 (blind)"))
board.append(("typ/mean LDOS, W 0.5→30", f"{ratios[0]:.2f}→{ratios[-1]:.2f}", "the mean alone shows no transition"))

# 11. cross-size transfer
act("11 rmt.beta_levels(ref=(λ_D1, λ_D2)): two small sizes inform D = 1024")

def tfim_levels(L):
    st = np.arange(2 ** L); zz = 1 - 2 * ((st[:, None] >> np.arange(L)[None, :]) & 1)
    Hm = np.diag(-(zz[:, :-1] * zz[:, 1:]).sum(1).astype(float))
    for i in range(L):
        Hm[st, st ^ (1 << i)] -= 1.0
    return np.linalg.eigvalsh(Hm)

def tb2d_levels(Lx):
    r = np.random.default_rng(Lx); n_ = Lx * Lx; Hm = np.zeros((n_, n_))
    ix = lambda i, j: (i % Lx) * Lx + (j % Lx)
    for i in range(Lx):
        for j in range(Lx):
            for di, dj, t in ((1, 0, 1.0), (0, 1, 1.0), (1, 1, 0.3), (1, -1, 0.3)):
                Hm[ix(i, j), ix(i + di, j + dj)] = Hm[ix(i + di, j + dj), ix(i, j)] = -t
    return np.linalg.eigvalsh(Hm + np.diag(r.uniform(-0.5, 0.5, n_)))

def ho_levels(D, beta):
    dx = 1.0 / (D + 1); xg = np.arange(1, D + 1) * dx - 0.5
    return eigh_tridiagonal(2 / dx ** 2 + beta * xg ** 2, -np.ones(D - 1) / dx ** 2, eigvals_only=True)

print(f"  {'system (D1, D2 → 1024)':30s} {'Beta':>8s} {'+ref=λ_D2':>10s} {'+ref=pair':>10s}")
for name, l1, l2, lt in (("TFIM L=6,8 → 10", tfim_levels(6), tfim_levels(8), tfim_levels(10)),
                         ("2D tight-binding 8²,16² → 32²", tb2d_levels(8), tb2d_levels(16), tb2d_levels(32)),
                         ("oscillator β=1e4", ho_levels(128, 1e4), ho_levels(256, 1e4), ho_levels(1024, 1e4)),
                         ("oscillator β=1e5", ho_levels(128, 1e5), ho_levels(256, 1e5), ho_levels(1024, 1e5))):
    span = lt[-1] - lt[0]
    mom = (lt[0], lt[-1], lt.mean(), (lt ** 2).mean(), len(lt))
    err = lambda x: np.abs(x - lt).mean() / span
    e_one, e_single, e_pair = err(rmt.beta_levels(*mom)), err(rmt.beta_levels(*mom, ref=l2)), \
        err(rmt.beta_levels(*mom, ref=(l1, l2)))
    print(f"  {name:30s} {e_one:8.3%} {e_single:10.3%} {e_pair:10.3%}   ({e_one / e_pair:.1f}×)")
    short = {"TFIM": "TFIM", "2D": "2D tight-binding"}.get(name.split()[0], name)
    board.append((f"ref pair: {short}", f"{e_pair:.3%}", f"Beta {e_one:.3%}, one ref {e_single:.3%}"))
print("  A single reference carries the oscillator's grid artifact (worse than no reference);")
print("  the pair measures how fast the residual decays from D1 to D2 and attenuates it.")
print("  On TFIM and 2D tight-binding a single reference is slightly better than the pair.")

# 12. transition detectors
act("12 defect.hard_points(E=None / 'auto'): transitions without being told the energy")
def tfim_parts(L, hz=0.0):
    D = 2 ** L; st = np.arange(D); zz = 1 - 2 * ((st[:, None] >> np.arange(L)[None, :]) & 1)
    dg = -(zz * np.roll(zz, -1, 1)).sum(1).astype(float) - hz * zz.sum(1)     # periodic ring
    rows = np.concatenate([st] * L); cols = np.concatenate([st ^ (1 << i) for i in range(L)])
    return sp.diags(dg).tocsr(), sp.csr_matrix((-np.ones(D * L), (rows, cols)), shape=(D, D))
gs = np.round(np.arange(0.10, 3.0001, 0.04), 4)
H0, Xf = tfim_parts(10)
g_lin, prof = defect.hard_points(lambda g: H0 + g * Xf, gs, None, E=None, probes=20, seed=1)
s_log, prof_l = defect.hard_points(lambda s: H0 + np.exp(s) * Xf, np.log(gs), None,
                                   E=None, probes=20, seed=1)
H0c, Xc = tfim_parts(10, hz=1.5)
_, prof_c = defect.hard_points(lambda g: H0c + g * Xc, gs, None, E=None, probes=20, seed=1)
print(f"  periodic TFIM L=10 (g_c = 1), no CG, no energy given: scan in g gives g* = {g_lin:.2f};"
      f" scan in ln g gives g* = {np.exp(s_log):.2f}")
print(f"  no-transition control (h_z = 1.5): peak curvature {prof.max() / prof_c.max():.1f}× lower")
Ns, mu = 120, 3.7
def ssh(k):
    t = np.where(np.arange(Ns - 1) % 2 == 0, 1 + k, 1 - k)
    return np.diag(t, 1) + np.diag(t, -1) + mu * np.eye(Ns)
Bs = np.diag(np.where(np.arange(Ns - 1) % 2 == 0, 1.0, -1.0), 1); Bs = Bs + Bs.T
kss = np.round(np.linspace(-0.6, 0.6, 61), 4)
print("  SSH chain shifted by an unknown μ = 3.7 (the bulk gap closes at k = 0):")
rows12 = {}
for E, lab in ((0.0, "E = 0 (wrong energy)"), ("auto", "E = 'auto' (barycentre)"),
               (None, "E = None (blind Ω₂)")):
    kk, pr = defect.hard_points(ssh, kss, Bs, E=E, probes=8, eta=0.05)
    rows12[str(E)] = (kk, pr.max() / np.median(pr))
    print(f"    {lab:26s} k* = {kk:+.2f}   peak/median = {pr.max() / np.median(pr):.1f}")
print("  E='auto' finds the band-centre closing unaided; the blind Ω₂ read is meant for")
print("  many-body reshaping and does not locate this single-particle closing.")
board.append(("hard_points(E=None) TFIM", f"g*={np.exp(s_log):.2f} (ln g)", f"control {prof.max() / prof_c.max():.1f}× lower"))
board.append(("hard_points(E='auto') SSH", f"k*={rows12['auto'][0]:+.2f}", f"E=0: k*={rows12['0.0'][0]:+.2f}"))

# 13. leaving a Clarke point
act("13 solve.nonsmooth_ravine(verify_quasidiff=True): a Clarke point that is not a minimum")
class DCAbs:
    """f(x) = |u1ᵀx| − |u2ᵀx| + ½‖x‖² with its exact DC structure; min f = −½ at ±u2."""
    def __init__(self, u1, u2):
        self.u1, self.u2 = u1, u2
    def __call__(self, x):
        a_, b_ = self.u1 @ x, self.u2 @ x
        return float(abs(a_) - abs(b_) + 0.5 * x @ x), np.sign(a_) * self.u1 - np.sign(b_) * self.u2 + x
    def quasidiff(self, x, kink_tol):
        a_, b_ = self.u1 @ x, self.u2 @ x
        tol = kink_tol * max(1.0, float(np.linalg.norm(x)))
        cl = x + (np.sign(a_) * self.u1 if abs(a_) > tol else 0.0)
        Gl = self.u1[:, None] if abs(a_) <= tol else np.zeros((len(x), 0))
        cu = -np.sign(b_) * self.u2 if abs(b_) > tol else np.zeros(len(x))
        Gu = self.u2[:, None] if abs(b_) <= tol else np.zeros((len(x), 0))
        return cl, Gl, cu, Gu
Qs, _ = np.linalg.qr(np.random.default_rng(0).standard_normal((30, 2)))
f13 = DCAbs(Qs[:, 0], Qs[:, 1])
plain13 = solve.nonsmooth_ravine(f13, np.zeros(30))
dr13 = solve.nonsmooth_ravine(f13, np.zeros(30), verify_quasidiff=True)
print(f"  start at x = 0, where 0 is a Clarke subgradient; the minimum is f* = −0.5")
print(f"  plain r-algorithm:      f = {plain13.f:+.6f}, stop = {plain13.stop_reason}")
print(f"  verify_quasidiff=True:  f = {dr13.f:+.10f}, certificate level = "
      f"{dr13.quasidiff['cert_level']}, refuted = {dr13.quasidiff['refuted']}")
board.append(("nonsmooth_ravine + DR check", f"{abs(dr13.f + 0.5):.1e}", f"plain stops at f={plain13.f:+.1f}"))

# scoreboard
print("\n" + "═" * 78)
print(f"  {'resona routine':28s} {'error vs truth':>16s}   baseline")
print("─" * 78)
for name, err, base in board:
    print(f"  {name:28s} {err:>16s}   {base}")
print("═" * 78)
print(f"  total {time.perf_counter() - T0:.1f} s")
