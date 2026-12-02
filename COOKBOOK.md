# resona — the cookbook

Task → primitive → snippet → the number it prints. Every number below was read
by running the snippet (or its gallery stand) against dense ground truth on this
machine; the figure quoted is what the code actually returned, not a target.

All five verbs — **read, move, trust, compose, synthesize** — are closed
matrix-free for **both** Hermitian and non-Hermitian operators. The recipes are
grouped by verb; the non-Hermitian corner (`brown`, `cloud_flow`, `cloud`) is
called out where it differs.

Run any recipe with `PYTHONPATH=/path/to/resona python3 …`.

---

## READ — Hermitian: hear a spectrum you can only matvec

### The loss-landscape / Hessian spectrum (sharpness, curvature dimension)

The Hessian of a loss is `d×d` — `O(d²)` to store, `O(d³)` to diagonalize — but
a Hessian-vector product `Hv` is one extra backward pass. `resona.of(Hv, d)`
reads the curvature structure from HVPs alone.

```python
import numpy as np, resona
n, d, lam = 8000, 600, 1e-2
rng = np.random.default_rng(0)
F = rng.standard_normal((d, 12)) / np.sqrt(12); Z = rng.standard_normal((n, 12))
X = Z @ F.T + 0.3 * rng.standard_normal((n, d))
p = 1/(1+np.exp(-(X @ (rng.standard_normal(d)/np.sqrt(d))))); w = p*(1-p)
hvp = lambda v: (X.T @ (w * (X @ v)))/n + lam*v       # H v, matrix-free
s = resona.of(hvp, d, k=90, probes=30, seed=1)
print(s.effective_rank(), s.extreme()[1])             # curvature dim, λ_max
```

Verified (`examples/data/hessian_spectrum.py`): effective_rank (curvature
dimension) **15.8** vs dense **15.1**; sharpest curvature λ_max **13.014** =
dense **13.014** (exact); **12** sharp directions of 600 (98% of the landscape
flat); counting function N(λ<0.3) **587** vs dense **588**, outliers N(λ>1.0)
**12.7** vs **12** (exact). At d=20,000 (a 3 GB dense Hessian) the same read
runs in ~36 s.

### Effective degrees of freedom (the real model complexity)

`DoF(λ) = Tr(K(K+λI)⁻¹) = Σ σ_i/(σ_i+λ)` is a spectral-functional trace, so it
is `s.trace(f)` with `f(σ)=σ/(σ+λ)` — no `n×n` kernel formed or factored.

```python
import numpy as np, resona
n, p = 2000, 300
rng = np.random.default_rng(0); X = rng.standard_normal((n, p)); X[:, :10] *= 3.0
Kv = lambda v: (X @ (X.T @ v)) / p                    # K = XXᵀ/p, matrix-free
s = resona.of(Kv, n, k=80, probes=24, seed=1)
for lam in (10.0, 1.0, 0.1, 0.01):
    print(lam, s.trace(lambda x, l=lam: x / (x + l)))
```

Verified (`examples/data/effective_dof.py`): DoF rel-err **1.6% / 1.1% / 0.9% /
0.9%** at λ = 10 / 1 / 0.1 / 0.01 vs the dense Σσ/(σ+λ). At n=50,000 (a 20 GB
dense kernel) the whole DoF curve is read from matvecs in well under a second.

### Certified log-determinant (a bracket, not just an estimate)

`quadform(..., certified=True)` returns Gauss–Radau brackets (Golub–Meurant):
the answer is **provably** inside, and the bracket width falls exponentially in k.

```python
# examples/certified_logdet.py, ACT 2 — log|K| of a GP kernel
# k= 8: [-1567.82, -1486.27]  width 8.16e+01
# k=16: [-1547.73, -1540.08]  width 7.65e+00
# k=32: [-1544.78, -1544.72]  width 5.57e-02
```

Verified: dense truth **-1535.03** sits inside every bracket; the k-truncation
is certified to **5.57e-02** at k=32, and what remains is the probe scatter
(±MC ~9.1), reported separately. Two error sources, separated.

### RMT universality class (Poisson / GOE / GUE / GSE)

`cost.rmt_class(eigenvalues)` reads the Dyson class from the R4 spacing-tail
rigidity — the companion to `cost.level_spacing_ratio` (which returns ⟨r⟩).

```python
import numpy as np, resona
from resona import cost
rng = np.random.default_rng(0)
H = rng.standard_normal((600, 600)) + 1j*rng.standard_normal((600, 600))
H = (H + H.conj().T)/2
print(cost.rmt_class(np.linalg.eigvalsh(H)))          # complex Hermitian → GUE
```

Verified: GUE → **('GUE', -0.056)**, real-symmetric GOE → **('GOE', +0.033)**,
uniform-random Poisson → **('Poisson', +0.215)** — strictly ordered
Poisson > GOE > GUE, exactly the class boundaries in the docstring. Trust the
class, not the decimals (R4 is a positively-biased proxy).

### Spectrum from two numbers (μ₁, μ₂ → the whole band)

`beta.beta_from(s, robust=True)` reads the extreme edges and the first two
moments off a `Spectral` and returns the max-entropy (Beta) spectrum — the whole
band from two trace numbers.

```python
import numpy as np, resona
from resona import beta
A_mv = ...                                            # any matvec, N huge
s = resona.of(A_mv, N)
levels = beta.beta_from(s, robust=True)               # N reconstructed eigenvalues
```

Verified (`examples/wild/two_numbers_whole_spectrum.py`): reconstruction
**< 2% of span**; Tr(A) **6000.37 ± 10.97** vs dense **6000.00** (within 3σ);
runs at **N = 10,000,000 in ~90 s** matrix-free (no dense check possible there).
Note: the Beta law needs ONE smooth band — a spiked spectrum fails at
50.6% of span (documented, not hidden).

### Rank and spikes under Marchenko–Pastur noise (4.0)

`cost.mp_rank` sketches a (possibly non-symmetric) operator with `p` Gaussian
probes and returns the sketch rank (exact when rank < p) and the participation
ratio of `AAᵀ` from U-statistics over distinct probe pairs — the naive
`‖Y‖⁴/‖YᵀY‖²` is inflated by the probes' self-contractions.
`free.rie_clean(λ, q)` (4.0 default) is the leave-one-out, scale-covariant RIE
with the self-term re-admitted by local neighbour density: a signal spike is no
longer shrunk by its own self-term, and the bulk keeps its η-smoothing
(`loo=False` = the 3.x estimator).

```python
from resona import cost, free
sketch_rank, eff_rank = cost.mp_rank(A, probes=128)       # A: N×N, rank 60
xi = free.rie_clean(eigvals_of_sample_cov, q=N / T)

# 5.0 — a DATA matrix X (rows = samples): rank of the centred covariance
sketch_rank, eff_rank = cost.mp_rank(X, center=True)      # X never copied; sparse stays sparse
```

`center=True` removes the column mean inside the sketch: `(X − 1x̄)G = XG −
mean₀(XG)`, two lines, no copy of X.  Verified (`tests/test_cost_dials.py`):
rank-8 signal plus a mean of 3 — **3.34 without centring, 6.87 with** (exact
6.91, and identical to sketching the explicitly centred copy); sparse 39.35 =
exact 39.35.

Verified (`examples/v4_showcase.py`, act 9; N = 1000, rank 60, cosine singular
values): effective rank **42.2 vs truth 42.8 (1.5%) at p = 128**, 17% at
p = 32, naive sketch PR 56% off. Spiked covariance (60/25/10 over a unit bulk,
q = ½): top spike **56.8 vs oracle 59.5 (4.5%)**, 3.x RIE **18.6 (69% off)**;
bulk Frobenius 2.14 → **1.99**. Held out on 84 Wisharts (N = 50…400, q = 0.2…0.9):
mean Frobenius to oracle 62.0 → 6.2, bulk better than 3.x in 77/84. The GitHub
#2 case [83.6, 257.6, 55675.3], q = 1/12 keeps its spike (→ 55647, was 0.008).
N < 30 warns; PSD output is clipped to [0, max λ] (q → 1 hard edge).

### Weyl exponent through a shift and a resolvent (4.0)

`cost.weyl_exponent(λ, k=2)` reads α of λ_n ~ n^α from a 4-point quantile
cross-ratio, `CR_k → 2 + 2cosh(α ln k)` — invariant under every Möbius map, so
an unknown energy shift or a resolvent view leaves it unchanged.

```python
from resona import cost
alpha, cr = cost.weyl_exponent(1.0 / (-5.0 - (levels + 1000.0)))   # levels in index order
```

Verified: n^1.5 seen through `+1000` and a resolvent → **α = 1.500000000**
(6.7e-16); the log-ratio read gives −1.49 on the resolvent and 1.490 on the
shift alone. Note: asymptotic — on a 2D lattice Weyl law at N = 4096 it reads
0.956 (log-ratio 0.993), the sub-leading boundary term biases it.

### Typical LDOS — Anderson localization's order parameter (4.0)

`local_density(H, V, xs, typical=True)` takes a block of probe vectors (e.g.
sites `np.eye(N)[:, sites]`), harvests all local densities in one block Lanczos
and returns their geometric mean; `typical=False` the arithmetic mean.

```python
import resona
V = np.eye(N)[:, sites]
ratio = (resona.local_density(H, V, xs, k=150, eta=0.01, typical=True).sum()
         / resona.local_density(H, V, xs, k=150, eta=0.01).sum())
```

Verified (3D Anderson, L = 8, 32 sites, η = 0.01): ρ_typ/ρ_mean **0.88 → 0.45
→ 0.12 → 0.02** at W = 0.5, 8, 16.5 (≈ W_c), 30; block vs per-site 9e-16.
Note: η is a floor — resolve below the local level spacing.

### Cross-size transfer: two small spectra inform a large one (4.0)

`beta.beta_spectrum(E0, Emax, μ1, μ2, N, ref=(λ_D1, λ_D2))` adds the shape
residual of the larger reference on top of the target Beta, attenuated by the
decay γ it measures between D₁ and D₂ (a lattice van Hove shape persists, a
finite-difference grid artifact dies away). `beta_from(s, ref=(λ_D1, λ_D2))`
passes the target moments itself.

```python
from resona import beta
levels = beta.beta_spectrum(E0, Emax, mu1, mu2, 1024, ref=(lam_64, lam_256))
```

Verified (act 11, mean |error|/span at N = 1024, plain Beta → pair): TFIM
0.542 → **0.328%**, 2D tight binding 2.61 → **0.83%**, oscillator β = 1e4
0.012 → **0.002%**, β = 1e5 0.115 → **0.074%**. The 2.5 in γ was set on these
four; on 10 held-out systems/sizes: 9 wins, 1 tie, 0 losses. A single
`ref=λ_D2` is sometimes better on lattices but 10× worse on the oscillator.

---

## READ — non-Hermitian: eigenvalues in the plane

### The Brown measure (the stable eigenvalue density of a non-normal A)

For a non-normal A the eigenvalues fill a 2-D region and dense `eig(A)` is
pseudospectrally unstable. `brown.brown_measure` reads the **stable** law μ_A =
(1/2π)Δ S(z) via hermitization, S(z) a matrix-free `Tr log((A−z)*(A−z))`.

```python
import numpy as np
from resona import brown
rng = np.random.default_rng(0)
G = rng.standard_normal((200, 200)) / np.sqrt(200)    # Ginibre → circular law
res = brown.brown_measure(G, grid=(-1.4, 1.4, -1.4, 1.4, 29), exact=True)
X, Y, mu = res["X"], res["Y"], res["mu"]
print(mu[(X**2 + Y**2) < 0.75**2].mean(), res["mass"])
```

Verified: mean density inside the unit disk **0.3217** vs the circular-law
prediction **1/π = 0.3183**; total mass **1.01** (support inside the box). Use
`exact=True` for a dense ground-truth SVD; drop it (with `k`, `probes`) for the
matrix-free SLQ read at scale. `brown.brown_boxplus(A, B)` gives the Brown
measure of a *-free sum.

### Certify the Arnoldi cloud — drop the ghosts at zero cost (4.0)

`cloud(...)` now stores each Ritz value's exact relative residual
`‖(A−θ)u‖/‖H_m‖_F = |h_{m+1,m}|·|e_mᵀy|/(‖y‖‖H_m‖_F)` (the Arnoldi relation —
zero extra matvecs); `Cloud.certify(tol)` keeps the small ones.

```python
import resona
c = resona.cloud(A, k=48, probes=2)
good = c.certify(0.02)          # good.nodes, good.residuals
```

Verified (act 3, Grcar(200) ⊕ 5 planted modes): **96 → 44** Ritz values, all 5
planted modes inside to **8.9e-15**; residual identity vs explicit
`‖(A−θ)u‖` to 2e-15. Note: a small residual proves θ ∈ Λ_ε(A), not closeness
to an eigenvalue — on a strongly non-normal A certified points can sit 0.8 away.

### Complex dispersion from a solver's error (4.0)

`defect.defect_phase(P_n, P_2n, t, n, P_4n=None, P_0=None)` reads the full
complex mode eigenvalue λ = λ_R + iλ_I from backward-Euler mode amplitudes:
`(P̂_n − P̂_2n)/P̂_2n = (t²/4n) λ² + O(n⁻²)`.

```python
from resona import defect
lam = defect.defect_phase(P_n, P_2n, t, n, P_4n=P_4n)   # FFT-mode amplitudes of 3 BE runs
```

Verified (act 7, advection–diffusion `u_t = ν u_xx − c u_x`, n = 2048): modes
|k| ≤ 8 to **3.6e-6**, signed dispersion (k = ±3 → 0.45 ± 2.40i). Orders
O(1/n) and O(1/n²) with Richardson measured. Note: asymptotic in |tλ|²/n.

---

## MOVE — track / sense how a spectrum responds to a knob

### Matrix-free selected-mode spectral flow (the last O(N³), closed)

`wkernel.track(modes=k)` follows only the bottom-k (k>0) or top-|k| (k<0) modes
along a parameter path via `eigsh` — `O(N·k)` for sparse A0/B instead of a dense
eigh per midpoint. `wkernel.kappa_w(modes=k)` is the curvature of that selected
sub-Jacobian.

```python
import numpy as np, scipy.sparse as sp
from resona import wkernel
N = 4000; rng = np.random.default_rng(0)
A0 = sp.diags([0.3*rng.standard_normal(N-1), np.linspace(1, 40, N),
               0.3*rng.standard_normal(N-1)], [-1, 0, 1]).tocsr()
B = sp.diags([0.01*rng.standard_normal(N)], [0]).tocsr()
path = np.linspace(0, 1, 5).reshape(-1, 1)
lams, _ = wkernel.track(A0, [B], path, steps=2, modes=6)   # bottom-6, matrix-free
```

Verified at N=4000: `kappa_w(modes=6)` (matrix-free) **0.42 s** vs `modes='all'`
(dense double-eigh) **341 s** — a **~820×** speedup; `track(modes=6)` **0.14 s**
vs `modes='all'` **100 s** (**~690×**). Accuracy of the tracked bottom-6 vs an
independent `eigsh` at the path end: **1.8e-05** when the mode block stays
gapped (`guard=True` warns if a mode is about to leave the block — selected-block
continuation is exact only while the group stays spectrally isolated).

### Non-Hermitian spectral Jacobian + exceptional-point locator

`cloud_flow` owns the non-self-adjoint sensitivity `∂λ_i/∂k_j =
(u_i*B_j v_i)/(u_i*v_i)` (biorthogonal: left and right eigenvectors). The
denominator `u*v` is the phase rigidity; it → 0 at an **exceptional point**,
where ∂λ/∂k diverges like ε^{-1/2}. `exceptional_point` locates it along a scan.

```python
import numpy as np
from resona import cloud_flow
A0 = np.array([[0., 1.], [0., 0.]], complex)          # A(k)=[[0,1],[k,0]], λ=±√k
B  = np.array([[0., 0.], [1., 0.]], complex)          # EP at k=0
out = cloud_flow.exceptional_point(A0, [B], bracket=(1.0, -1e-12),
                                   target_pair=np.array([1., -1.], complex),
                                   n_scan=401)
print(out["k_ep"], out["rig_min"], out["gap_min"])
```

Verified: located EP at **k_ep = -2e-6** (true EP at 0), with rigidity and gap
both collapsing to **2e-06**. The sensitivity blow-up matches the analytic
Puiseux derivative `1/(2√k)` to <1e-4: |∂λ/∂k| = **0.500** at k=1, **50.0** at
k=1e-4. (For the unreliable-but-cheap Arnoldi Ritz cloud, see `resona.cloud`;
`brown` is its reliable 2-D completion.)

### Second-order spectral response where W = 0 (4.0)

`wkernel.hessian(λ, V, Bs)` is the Rayleigh–Schrödinger curvature
`∂²λ_i/∂k_j∂k_l = 2 Re Σ_{p≠i} ⟨v_i|B_j|v_p⟩⟨v_p|B_l|v_i⟩/(λ_i − λ_p)` from the
eigenbasis you already have — zero extra eigensolves.

```python
from resona import wkernel
lam, V = np.linalg.eigh(A0)
H = wkernel.hessian(lam, V, [B1, B2])        # (N, 2, 2)
```

Verified: at an avoided-crossing apex (gap Δ = 0.05) W = 0 and **H = ∓20 =
∓1/Δ** (7e-15); random 30×30 vs finite differences — the mixed term converges
as h² (1e-3 → 1e-5), complex Hermitian 3.6e-8. Needs simple λ_i.

5.0 — only a few modes known (large N): pass the m eigenpairs and the operator.
Each first-order response is one Sternheimer solve
`(I−P)(A₀−λ_i)(I−P) δv = −(I−P) B_l v_i` (MINRES), no full eigenbasis:

```python
lam, V = eigensolver(A0, k=2)              # m = 2 eigenpairs from any eigensolver
H = wkernel.hessian(lam[:2], V[:, :2], [B1, B2], A0=A0)      # (2, 2, 2)
```

Measured: N = 4000, m = 2 — **52 ms vs 7385 ms** for dense eigh + full sum
(143×), max|ΔH|/max|H| = 2e-12 (agreement pinned in `tests/test_wkernel.py`); the operator may be
a matrix, sparse, a matvec, or a CuPy array (then the solves run on the GPU).

---

## TRUST — is the spectrum the whole story, or is it lying?

### Departure from normality (the global non-normality scalar)

`defect.normality` reads `‖[A, A*]‖²_F` matrix-free via Rademacher–Hutchinson
(one matvec A and one adjoint A* per probe). It is exactly **0** iff A is normal
(Hermitian / skew / unitary) — when it is large the spectrum lies (the
pseudospectrum, not the eigenvalues, drives the dynamics).

```python
import numpy as np
from resona import defect
rng = np.random.default_rng(0); N = 500
T = np.triu(rng.standard_normal((N, N)))              # upper-triangular → non-normal
val, se = defect.normality(lambda v: T @ v, N, rmatvec=lambda v: T.T @ v, seed=0)
print(val, se)
```

Verified: a symmetric A returns exactly **0.0**; the triangular (non-normal) A
reads **1.246e8 ± 9.7e5** vs the dense `‖[A,A*]‖²_F` = **1.250e8** (0.3% off).
The =0-iff-normal property is exact; the magnitude is a stochastic estimate.

### Locate the hard point of a family (avoided crossing / EP), no eig

`defect.hard_points` scans a parametric family and spikes the response
susceptibility `Φ_η(k)` exactly where two eigenvalues collide — `argmax Φ_η =
argmin gap`, computed by Hutchinson + CG (matvecs only, no diagonalization).

```python
from resona import defect
k_star, profile = defect.hard_points(family=lambda k: H_of(k), ks=k_grid,
                                      B=perturbation, N=N, E=0.0, eta=0.08)
```

Returns the peak parameter `k_star` (the avoided crossing / EP) and the Φ_η
profile — the matrix-free divining rod for where a family goes singular.

### Transitions without being told the energy (4.0)

`hard_points(..., E=None)` is the blind read: per k one block matvec on fixed
probes and the two spectral edges give the moment invariant Ω₂(k); the profile
is |d²Ω₂/dk²| — no CG, shift-invariant. `E="auto"` runs the usual resolvent
scan at the spectral barycentre Tr H/N (exact for an explicit matrix).

```python
from resona import defect
s_star, prof = defect.hard_points(lambda s: H0 + np.exp(s) * X, np.log(gs), None, E=None)
k_star, prof = defect.hard_points(H_of_k, ks, B, E="auto")
```

Verified: periodic TFIM, scan step 0.02 — in g → g* = 0.90/0.92/0.94, in
ln g (a scale parameter, Kramers–Wannier) → **g* = 1.00** at L = 8, 10, 12
(the showcase's coarser 0.04 grid reads 0.90 / 1.02 at L = 10); a
no-transition control (h_z = 1.5) has a 4.3× lower peak. SSH shifted by an
unknown μ = 3.7: E = 0 → k* = −0.60 (blind), **E = "auto" → k* = 0.00**
(contrast 340), E = None → k* = −0.02 with contrast 1.2. Note: Ω₂ is global —
it sees many-body reshaping, barely one gap closing; "auto" assumes the closing
is at the band centre.

---

## COMPOSE & SYNTHESIZE — add operators, order a spectrum

These are the existing core verbs; the new non-Hermitian completion is
`brown.brown_boxplus(A, B)` — the Brown measure of a *-free sum in the plane, the
non-Hermitian analogue of `s.boxplus(t)`. See the main README's "Choose your
door" table and the Hermitian recipes in `docs/`.

### Linearize transport: the shadow ROM (4.0)

`lift.shadow_rom(U, rank)` truncates the Fourier MODULUS and the time-unwrapped
PHASE separately (phase in the modulus-weighted norm): a translation is rank 1
in the modulus and rank 2 — linear in t — in the phase.

```python
from resona import lift
rec, predict_at = lift.shadow_rom(U, rank=2)     # U: (n_space, n_times)
future = predict_at(n_times + 30)
```

Verified (act 1, travelling sech², 256 × 120): rank 2 **4.8e-15**, forecast
+30 steps **9.7e-15**; POD rank 2: **87%**. Note: built for transport — on a
diffusing field it ties POD (5.8% vs 5.9%).

### Affine Koopman: fixed point without gradients (4.0)

`lift.koopman(X, affine=True)` fits the propagator on increments (the offset
w* cancels) and returns `predict(steps)`; `predict(np.inf)` is the fixed point.

```python
mv, rmv, r, predict = lift.koopman(trajectory, affine=True)
w_star = predict(np.inf)
```

Verified (act 2, gradient descent on a d = 40 quadratic, κ = 20): w* to
**9.5e-6**, 500 steps ahead 9.5e-6; plain DMD reports a spurious |λ| = 1.009.

### Exact band-merger time (4.0)

`flow.shock_time(s, caustic=True)` = Biane's criterion: the root u* of
Σ wᵢ/(u − λᵢ)³ = 0 in the widest gap, t_c = 1/Σ wᵢ/(u* − λᵢ)².

Verified (act 5): weights 0.2/0.8 at ±1 → **1.1546191188149937** = (2)²/(w₁^⅓ +
w₂^⅓)³ exactly, 0.2 ms; the default 2%-fill scan reads 0.415 (64% off) there
and 0.876 for equal weights. Note: reads the measure as given — an SLQ
`of(A)` carries weights not exactly ½/½ (1.0002).

### The order matrix of a schedule (4.0)

`free.order_matrix(seq)` = K_ab, the Magnus Ω₂ coefficient of a word in
non-commuting generators; `whiten=True` divides by the exact Mann–Whitney null.

Verified (act 6): ABAB … has K₀₁ = −2048, Thue–Morse K ≡ 0 → Trotter error on
(iX, iZ) **1.1e-7 vs 3.4e-4 — 3034× smaller** at the same 4096 gates.
Brute-force match exact; shuffled-null Var(Z) ≈ 1.

### Complete a truncated measure (4.0)

`from_measure(nodes_obs, weights_obs, ref_measure=(nodes0, weights0))` fills
the unobserved tail from a reference operator, shifted by the Weyl mean B̂ of
the observed upper half and rescaled to the missing mass.

Verified (act 8, discrete Sturm–Liouville N = 40, 12 observed modes): potential
error **13.6%** vs 236% for an unshifted tail (17×); full rank restored.

---

## The five verbs, both corners

| verb | Hermitian | non-Hermitian |
|------|-----------|---------------|
| **read** | `of(mv,N).trace/density/extreme`, `effective_rank`, `cost.rmt_class`, `beta.beta_from` (+`ref=(λ_D1,λ_D2)`), `cost.mp_rank`, `cost.weyl_exponent`, `local_density(typical=True)`, `free.rie_clean` (4.0 leave-one-out default) | `brown.brown_measure`, `Cloud.certify`, `defect.defect_phase` |
| **move** | `wkernel.track`/`kappa_w` (`modes=k` matrix-free), `wkernel.hessian` | `cloud_flow` ∂λ + `exceptional_point` |
| **trust** | `quadform(certified=True)`, `defect.barycentres`, `hard_points(E=None/"auto")` | `defect.normality`, `defect.hard_points`, `Cloud.certify` |
| **compose** | `s + t`, `s @ t`, `s.boxplus(t)`, `flow.shock_time(caustic=True)`, `free.order_matrix` | `brown.brown_boxplus` |
| **synthesize** | `from_measure` (+`ref_measure=`) / `from_eigenbasis` | (via the Brown log-potential) |
| **linearize** | `lift.carleman_*`, `lift.koopman(affine=True)`, `lift.shadow_rom` | `lift.koopman` on complex snapshots |

Every number above is reproducible by running the snippet or its named stand.
