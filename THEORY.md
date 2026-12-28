# Mathematical Foundations of `resona`

This monograph sets out the mathematical structure implemented by the seven subsystems of `resona 6.0.0`: `operator`, `free`, `rmt`, `algebra`, `dynamics`, `defect`, and `solve`. In code, these seven packages form a star around a minimal numerical kernel (`resona._core`), and no subsystem imports another. Mathematically, they form a single progression: reading spectral measures through matrix-free resolvent contractions, composing spectra of non-commuting operators via free probability, correcting finite-sample spectral distortion via random matrix theory, certifying matrix factorizations and non-commutative operator products, linearizing nonlinear or parameter-dependent dynamics, diagnosing non-normality and discretization error, and solving ill-conditioned algebraic or nonsmooth problems with rigorous certificates.

Throughout the exposition, three classes of statements are kept strictly separate:

1. **Classical theorems and identities**, attributed to the foundational literature listed in the References.
2. **Reproducible numerical measurements**, generated either by the standalone scripts in [`theory/`](theory/) (catalogued in Section 8), by the head-to-head benchmarks in [`examples/showcase.py`](examples/showcase.py), or by the regression test suite. Asymptotic computational and memory costs are tabulated separately in [`COMPLEXITY.md`](COMPLEXITY.md).
3. **Organizing working hypotheses**, which connect phenomena across subsystems (such as singularity-governed solver scaling and lift-rank saturation) without claiming unproved theorems. Their empirical boundaries, counterexamples, and open mathematical questions are examined in [`FRONTIER.md`](FRONTIER.md).

**Notation.** Unless stated otherwise, $A \in \mathbb{C}^{N \times N}$ denotes a linear operator, Hermitian when spectral measures on $\mathbb{R}$ are discussed, with eigenvalues $\lambda_1 \le \dots \le \lambda_N$ and orthonormal eigenvectors $v_1, \dots, v_N$. The normalized trace is $\tau(X) = N^{-1} \operatorname{Tr}(X)$, the conjugate transpose is $X^*$, the spectral norm is $\|X\|_2$, the Frobenius norm is $\|X\|_F$, and $u$ denotes the unit roundoff of the working floating-point precision ($u = 2^{-53} \approx 1.11 \times 10^{-16}$ in binary64 arithmetic).

---

## 1. Spectral Measures and Matrix-Free Quadrature (`resona.operator`)

### 1.1 Resolvents and empirical spectral measures

Every spectral functional of a Hermitian operator $A$ is encoded by two measures on the real line: the global empirical spectral distribution and the local density of states seen from a unit vector $v \in \mathbb{C}^N$,

$$
\mu_A = \frac{1}{N} \sum_{i=1}^N \delta_{\lambda_i}, \qquad \mu_{A,v} = \sum_{i=1}^N |\langle v_i, v \rangle|^2 \, \delta_{\lambda_i}.
$$

Their Cauchy (or Stieltjes) transforms in the upper half-plane $z = x + i\eta$ ($\eta > 0$) coincide with trace and quadratic-form contractions of the resolvent $(zI - A)^{-1}$:

$$
G_A(z) = \int_{\mathbb{R}} \frac{d\mu_A(\lambda)}{z - \lambda} = \tau\bigl((zI - A)^{-1}\bigr) = \sum_{p=0}^\infty \frac{\tau(A^p)}{z^{p+1}}, \qquad G_{A,v}(z) = \langle v, (zI - A)^{-1} v \rangle.
$$

On the real axis, smoothed spectral densities are recovered by Sokhotski–Plemelj–Stieltjes inversion, $\rho_\eta(x) = -\pi^{-1} \operatorname{Im} G_A(x + i\eta)$, which converges weakly to $\mu_A$ as $\eta \to 0^+$. In `resona.operator`, `operator.probe` constructs a discrete quadrature approximation (`HermitianSpectrum`) to $\mu_A$ using only matrix-vector products $v \mapsto Av$, while `operator.local_spectrum` and `operator.local_density` evaluate $\mu_{A,v}$. Conversely, `operator.from_measure` solves the inverse Jacobi problem via Lanczos three-term orthogonalization on a discrete measure, returning a real symmetric tridiagonal realization whose spectral measure matches the prescribed weights and nodes (`operator.from_eigenbasis` wraps known dense eigenpairs directly).

### 1.2 Moments versus eigenbasis sensitivity and Fourier resolution

Consider an affine operator family $A(k) = A_0 + \sum_{j=1}^m k_j B_j$ with Hermitian perturbations $B_j$. The first-order response of the spectrum to the parameters $k_j$ admits two dual representations.

| Representation | Mathematical object | Extraction cost | Additive composition | Eigenvalue resolution |
|---|---|---|---|---|
| Eigenbasis sensitivity $W$ | $W_{ij} = \frac{\partial \lambda_i}{\partial k_j} = \langle v_i, B_j v_i \rangle$ | $O(N^3)$ dense; $O(Nk)$ for $k$ extreme modes | Does not compose | Resolves individual simple $\lambda_i$ |
| Moment response $\Phi$ | $\Phi_{p,j} = \operatorname{Tr}(A_0^p B_j)$ | $O(Np)$ matrix-vector products | Composes under freeness (Section 2) | Coarse scale $\Delta \lambda \gtrsim \|A_0\|_2 / p$ |

When $\lambda_i$ is simple, the Hellmann–Feynman theorem gives $\partial \lambda_i / \partial k_j = \langle v_i, B_j v_i \rangle$ (at a degenerate level, first-order directional derivatives are the eigenvalues of the projected block $V_{\mathcal{D}}^* B_j V_{\mathcal{D}}$). Summing weighted powers of $\lambda_i$ connects the two readings through an exact algebraic bridge:

$$
\sum_{i=1}^N \lambda_i^p W_{ij} = \sum_{i=1}^N \lambda_i^p \langle v_i, B_j v_i \rangle = \operatorname{Tr}(A_0^p B_j).
$$

For smooth functions $f$, `operator.grad_trace` evaluates $\partial_{k_j} \operatorname{Tr} f(A(k)) = \operatorname{Tr}(f'(A) B_j)$ matrix-free on a shared block Krylov basis without forming eigenvectors. However, moments up to degree $p$ are proportional to the first $p$ Taylor coefficients at $t = 0$ of the characteristic response $\varphi_j(t) = \operatorname{Tr}(e^{-itA_0} B_j) = \sum_i W_{ij} e^{-it\lambda_i}$. By classical Fourier uncertainty on a bounded spectral interval of width $S = \lambda_{\max} - \lambda_{\min}$, polynomials or moments of degree $p$ cannot separate two eigenvalues closer than $\Delta \lambda \asymp S / p$.

Full $O(N^3)$ diagonalization is required only if all $N$ sensitivities are sought simultaneously. When tracking a selected subspace of $k \ll N$ extreme branches, `dynamics.kernel_condition` and `dynamics.track_branches` run thick-restart Lanczos iterations in $O(Nk)$ work per parameter step (achieving a $294\times$ speedup over dense `eigh` at $N = 4000$ with relative error $10^{-10}$). Where first-order sensitivities vanish, such as at a band extremum or the apex of an avoided crossing, response is governed by the second-order Rayleigh–Schrödinger Hessian:

$$
\frac{\partial^2 \lambda_i}{\partial k_j \partial k_\ell} = 2 \operatorname{Re} \sum_{p \ne i} \frac{\langle v_i, B_j v_p \rangle \langle v_p, B_\ell v_i \rangle}{\lambda_i - \lambda_p},
$$

computed either from a dense eigenbasis or for $m \ll N$ target modes via Sternheimer linear solves $(A_0 - \lambda_i I)_\perp w = (I - v_i v_i^*) B_\ell v_i$ in `dynamics.spectral_hessian`. Near a two-level avoided crossing of minimum gap $\Delta$, the curvature peaks at $\mp 1/\Delta$ (matching $\mp 20$ at $\Delta = 0.05$ to $7.1 \times 10^{-15}$).

### 1.3 Stochastic Lanczos quadrature

To approximate $\operatorname{Tr} f(A)$ and $\mu_A$ in $O(m k N)$ operations, `operator.probe` combines Girard–Hutchinson trace estimation with Gauss–Lanczos quadrature (Golub & Meurant 2009; Ubaru, Chen & Saad 2017). Let $z^{(1)}, \dots, z^{(m)} \in \mathbb{R}^N$ (or $\mathbb{C}^N$) be independent isotropic random probes satisfying $\mathbb{E}[z z^*] = I_N$, so that $\mathbb{E}[z^* f(A) z] = \operatorname{Tr} f(A)$. Starting from $q_1 = z / \|z\|_2$, $k$ steps of the symmetric Lanczos iteration generate an orthonormal Krylov basis $V_k = [q_1, \dots, q_k]$ for $\mathcal{K}_k(A, q_1)$ and a symmetric tridiagonal Jacobi matrix $T_k = V_k^* A V_k$. Diagonalizing $T_k = S_k \operatorname{diag}(\theta_1, \dots, \theta_k) S_k^T$ in $O(k^2)$ operations yields a $k$-node Gauss quadrature rule for the local measure $\mu_{A, q_1}$:

$$
z^* f(A) z \approx \|z\|_2^2 \, e_1^T f(T_k) e_1 = \|z\|_2^2 \sum_{j=1}^k |S_{k, 1j}|^2 f(\theta_j),
$$

which integrates every polynomial of degree at most $2k - 1$ exactly. Pooling the nodes and weights across all $m$ probes produces a discrete probability measure (`HermitianSpectrum`), while `operator.apply(A, f, v)` uses the unpooled projection $\|v\|_2 V_k f(T_k) e_1$ to approximate $f(A)v$ directly.

Two distinct error mechanisms govern stochastic Lanczos quadrature:

1. **Deterministic Krylov quadrature error.** If $f$ extends analytically to a Bernstein ellipse $\mathcal{E}_\rho$ surrounding $[\lambda_{\min}, \lambda_{\max}]$ with semi-axis sum $\rho > 1$, the $k$-step Gauss error decays geometrically as $O(\rho^{-2k})$ (for $f(x) = x^{-1}$ or $\log x$ on $[a, b]$ with condition number $\kappa = b/a$, $\rho = (\sqrt{\kappa} + 1)/(\sqrt{\kappa} - 1)$, giving decay $\exp(-4k/\sqrt{\kappa})$).
2. **Stochastic probe variance.** For real standard normal probes, $\operatorname{Var}(z^T f(A) z) = 2 \|f(A)\|_F^2$ (halved for complex circularly symmetric normal probes and reduced to $2 \sum_{i \ne j} |f(A)_{ij}|^2$ for real Rademacher probes). Averaging over $m$ probes reduces standard error only algebraically at rate $O(m^{-1/2})$.

All breakdown and convergence tolerances in `_core` are normalized by the operator scale, ensuring exact covariance $\mu_{cA}(c\,\cdot) = \mu_A(\cdot)$ (verified to $3.5 \times 10^{-14}$ across $c \in [10^{-15}, 10^{13}]$). When memory forbids storing $V_k$ (`reorth=False`), the bare three-term recurrence runs in $O(N)$ memory; ghost Ritz copies produced after loss of orthogonality (Paige 1980) are coalesced by summing quadrature weights, preserving trace accuracy while forfeiting formal certification. Conversely, setting `deflate=K` extracts the $K$ extreme eigenpairs explicitly via thick-restart Lanczos before probing the orthogonal complement.

### 1.4 Rigorous Gauss–Radau bounds for quadratic forms

For a fixed deterministic vector $v$, stochastic probe variance is absent, and quadrature truncation error can be converted into a deterministic two-sided enclosure (Golub & Meurant 2009). Suppose $f$ is smooth on $[a, b] \supseteq [\lambda_{\min}, \lambda_{\max}]$ and its even derivatives $f^{(2k)}$ and $f^{(2k+1)}$ maintain strict constant signs throughout $[a, b]$. By the Peano kernel remainder formula for orthogonal polynomials:

- The $k$-node Gauss rule $\mathcal{G}_k$ has remainder $\frac{f^{(2k)}(\xi)}{(2k)!} \int_a^b \pi_k(\lambda)^2 \, d\mu_{A,v}(\lambda)$.
- The $(k+1)$-node Gauss–Radau rule $\mathcal{R}_{k+1}^{(a)}$ with one node prescribed at the lower bound $a \le \lambda_{\min}$ is obtained by modifying the final diagonal entry $\tilde{\alpha}_{k+1} = a + \beta_k^2 / (\alpha_k - \dots)$ of $T_{k+1}$, and carries remainder $\frac{f^{(2k+1)}(\eta)}{(2k+1)!} \int_a^b (\lambda - a)\pi_k(\lambda)^2 \, d\mu_{A,v}(\lambda)$.

For operator-monotone or Stieltjes-type functions such as $f(x) = x^{-1}$ ($f^{(n)}(x) = (-1)^n n! x^{-n-1}$), $f(x) = \log x$, and $f(x) = \sqrt{x}$ on $[a, \infty)$ with $a > 0$, $f^{(2k)} > 0$ and $f^{(2k+1)} < 0$ (or vice versa), so $\mathcal{G}_k$ and $\mathcal{R}_{k+1}^{(a)}$ lie strictly on opposite sides of $v^* f(A) v$; for $f(x) = e^x$, prescribing an upper bound $b \ge \lambda_{\max}$ reverses the Radau anchor to $\mathcal{R}_{k+1}^{(b)}$. `operator.quadform(..., certified=True)` returns this guaranteed interval $[lo, hi]$. The bound is a rigorous mathematical proof conditional on the user-supplied spectral endpoint $a \le \lambda_{\min}$ (for instance, $a = \sigma^2$ in a regularized kernel solve $(K + \sigma^2 I)^{-1}$).

### 1.5 A posteriori Krylov certificates and non-Hermitian Ritz filtering

Calling `operator.probe(..., certify=True)` runs a dedicated Lanczos trajectory with two-pass classical Gram–Schmidt reorthogonalization (`_core.cgs2`) and returns a `KrylovCert` auditing two distinct failure modes:

1. **Linearity and floating-point Lanczos relation.** Exact arithmetic satisfies $A V_m = V_m T_m + \beta_m v_{m+1} e_m^T$. In finite precision, Paige's backward-error analysis bounds the residual $F_m = A V_m - V_m T_m - \beta_m v_{m+1} e_m^T$ by $\|F_m\|_F = O(m u \|A\|_2)$. Rather than trusting an a priori assumption that the user's callable is a stationary Hermitian linear map, `KrylovCert` measures the actual Frobenius–Paige residual $\|F_m\|_F / \|T_m\|_2$ alongside the basis orthogonality defect $\|V_m^* V_m - I_m\|_F$. Nonlinearity, hidden mutable state inside a matvec closure, or missing symmetry immediately inflates $\|F_m\|_F$.
2. **Kaniel–Paige–Saad bound on missed outlier spikes.** Even with exact arithmetic, $m$ Lanczos steps from $p$ random probes can miss an isolated eigenvalue $\lambda_{\text{out}}$ lying a distance $\delta > 0$ outside the observed Ritz hull of width $S$ if every probe happens to have minuscule overlap $w = |\langle v_{\text{out}}, q_1 \rangle|^2$ with its eigenvector. By the Kaniel–Paige–Saad Chebyshev bound (Saad 2011), an outlier at relative gap $\gamma = \delta / S$ shifts the extreme Ritz value into the observed hull unless

$$
w \le \frac{1 + \gamma}{\gamma \, T_{m-1}(1 + 2\gamma)^2},
$$

where $T_{m-1}(x) = \cosh\bigl((m-1)\operatorname{arcosh} x\bigr)$ is the Chebyshev polynomial of the first kind. Under independent Gaussian probes, $N w$ follows a $\chi^2_1$ (real) or $\frac{1}{2}\chi^2_2$ (complex) law, so `KrylovCert` evaluates the exact joint probability across all $p$ probes that an outlier at $\delta = 0.01 S$ escaped detection and raises an alert whenever that miss probability exceeds $10^{-3}$.

For non-Hermitian operators, `operator.probe(A, N, hermitian=False)` runs $p$ restarted or unrestarted Arnoldi processes $A Q_m = Q_m H_m + h_{m+1,m} q_{m+1} e_m^T$ (`NonHermitianSpectrum`). Each Hessenberg eigenpair $H_m y_j = \theta_j y_j$ ($\|y_j\|_2 = 1$) yields a Ritz vector $u_j = Q_m y_j$ whose exact residual norm requires zero additional operator evaluations:

$$
\rho_j = \|(A - \theta_j I) u_j\|_2 = |h_{m+1,m}| \, |e_m^T y_j|.
$$

Crucially, $\rho_j \le \varepsilon$ proves only that $\theta_j$ lies in the $\varepsilon$-pseudospectrum $\Lambda_\varepsilon(A)$ (Section 6.2); near a defective Jordan block of size $q$, Ritz values with tiny residuals can still sit at distance $O(\varepsilon^{1/q})$ from the true eigenvalue. To suppress non-normal phantom Ritz values without extra matvecs, `NonHermitianSpectrum.certify(tol)` combines $\rho_j / \|H_m\|_2 \le \text{tol}$ with two checks computed purely on the $m \times m$ Hessenberg matrices: a first-order eigenvalue perturbation bound $\kappa_j (\rho_j + u \|H_m\|_2)$ tested against both `tol` and half the nearest Ritz gap (where $\kappa_j = 1/|w_j^* y_j|$ is the Hessenberg eigenvalue condition number), and cross-probe cluster invariance across independent starting vectors. On a $16 \times 16$ Jordan block, a Hatano–Nelson non-reciprocal chain, and a $70 \times 70$ non-normal triangular matrix, these Hessenberg filters reduce spurious far-from-spectrum nodes from $60$, $155$, and $171$ down to $0$, while retaining $30/30$ true eigenvalues on a normal control.

### 1.6 Quantum thermal typicality

In quantum statistical mechanics on a Hilbert space of dimension $N = d^L$, dense diagonalization of a Hamiltonian $H$ becomes intractable well before $L = 20$. Canonical thermal expectation values $\langle O \rangle_\beta = \operatorname{Tr}(O e^{-\beta H}) / \operatorname{Tr}(e^{-\beta H})$ at inverse temperature $\beta > 0$ can nevertheless be read matrix-free by canonical quantum typicality. Drawing an isotropic random state $|r\rangle$ with $\mathbb{E}[|r\rangle\langle r|] = I_N$ and evolving it in imaginary time via `operator.apply` gives the unnormalized thermal vector $|\tilde{\psi}_\beta\rangle = e^{-\beta H / 2} |r\rangle$ (`operator.thermal_state`). Its squared norm estimates the partition share $Z / N = \mathbb{E}[\|\tilde{\psi}_\beta\|_2^2]$, and self-normalized averaging over a handful of probes (`operator.thermal_expectation`) estimates $\langle O \rangle_\beta$, while `dynamics.thermal_correlator` propagates $|\psi_\beta\rangle$ and $O|\psi_\beta\rangle$ in real time to obtain dynamical correlators $C(t) = \langle e^{iHt} O e^{-iHt} O \rangle_\beta$.

By concentration of measure on the unit sphere, the single-probe typicality variance scales inversely with the effective thermal dimension $D_{\text{eff}}(\beta) = (\operatorname{Tr} e^{-\beta H})^2 / \operatorname{Tr} e^{-2\beta H}$:

$$
\operatorname{Var}_r \left( \frac{\langle \tilde{\psi}_\beta | O | \tilde{\psi}_\beta \rangle}{\langle \tilde{\psi}_\beta | \tilde{\psi}_\beta \rangle} \right) = O\bigl(\|O\|_2^2 \, D_{\text{eff}}(\beta)^{-1}\bigr).
$$

At moderate to high temperatures where $D_{\text{eff}}(\beta) \gg 1$ grows exponentially with system size, even a single random vector yields sharp thermodynamic expectations. At very low temperatures ($\beta \Delta E \gg 1$), $D_{\text{eff}}(\beta) \to g_0$ collapses toward the ground-state degeneracy, degrading typicality back to ordinary $O(p^{-1/2})$ Monte Carlo sampling, a regime directly reflected by the probe standard error returned alongside the expectation value.

### 1.7 Chebyshev propagation, Balakrishnan fractional powers, and time-stepper resolvents

Three specialized matrix-function engines in `resona.operator` bypass Krylov inner-product synchronization, polynomial branch-cut stalling at zero, and explicit generator assembly:

1. **Inner-product-free Chebyshev propagation (`operator.apply(..., ('exp', s), v, engine='chebyshev')`).** Given a Hermitian operator $A$ with $\sigma(A) \subseteq [a, b]$, affine rescaling $X = (A - cI)/r$ ($c = \frac{1}{2}(a+b)$, $r = \frac{1}{2}(b-a)$) maps $\sigma(X)$ into $[-1, 1]$, where the Jacobi-Anger identity (Tal-Ezer & Kosloff 1984) expands $e^{sA} v$ in Chebyshev polynomials $T_{k+1}(X)v = 2 X T_k(X)v - T_{k-1}(X)v$:

$$
e^{sA} v = e^{sc} \sum_{k=0}^\infty \varepsilon_k I_k(sr) \, T_k(X) v \qquad (\varepsilon_0 = 1, \;\; \varepsilon_k = 2 \text{ for } k \ge 1),
$$

with $I_k(-i\tau) = (-i)^k J_k(\tau)$ covering unitary propagation $s = -it$. Scaled modified Bessel coefficients $g_k = e^{-|w'|} I_k(w')$ ($w = sr$) are generated by Miller's backward recurrence and truncated at the first $K$ (`K ~ |w|` plus the Debye-Airy transition layer $\propto |w|^{1/3}(\ln(1/\mathrm{rtol}))^{2/3}$) whose computed remainder plus rigorous factorial tail $\sum_{k > K_{\max}} 2(|w|/2)^k / k!$ falls below `rtol`. Inside the $K$-step loop, four vectors are held and zero inner products or reductions occur, eliminating host-device synchronization on accelerators. Because $|T_K(x)| \le 1$ on $[-1, 1]$ and grows exponentially outside it, `certify=True` checks $\|T_K(X)v\|_2 \le (1 + \sqrt{u})\|v\|_2$ after the loop (`ChebyshevCert`) and raises `DomainError` whenever eigenvalues escape `[a, b]`.

2. **Balakrishnan sinc quadrature for fractional powers (`operator.fractional_power`).** Approximating $A^\beta v$ ($0 < \beta < 1$) on an accretive operator ($\operatorname{Re} \sigma(A) \ge 0$ off $(-\infty, 0)$, singular modes at $0$ admissible) by polynomials stalls whenever $\sigma(A)$ approaches the branch point at $0$. Substituting $t = e^y$ into Balakrishnan's (1960) resolvent integral gives

$$
A^\beta v = \frac{\sin(\pi\beta)}{\pi} \int_{-\infty}^\infty e^{\beta y} A (e^y I + A)^{-1} v \, dy.
$$

On each eigenvalue $\lambda > 0$, the integrand $\lambda^\beta e^{\beta u} / (1 + e^u)$ ($u = y - \ln\lambda$) is analytic across the horizontal strip $|\operatorname{Im} u| < \pi$, so trapezoidal (sinc) discretization with spacing $h = 2\pi^2 / \ln(4/\mathrm{rtol})$ converges exponentially at rate $O(e^{-2\pi^2/h})$ over shifted `MINRES` (Hermitian) or `GMRES` (non-Hermitian) solves. Because halving $h$ on a fixed interval cannot detect premature tail truncation, `certify=True` evaluates a second rule at $h/2$ on a window widened by $\ln 10^4$ at both ends (`FractionalPowerResult`).

3. **Discrete Laplace / Z-transform resolvents (`operator.z_resolvent`).** When an evolution generator $L$ is accessible only through a black-box time stepper $S(\Delta t) \approx e^{\Delta t L}$, the trapezoidal Laplace series for $\operatorname{Re} z > \omega$ satisfies

$$
R_{\Delta t} = \Delta t \left( \frac{1}{2} b + \sum_{k=1}^\infty e^{-z k \Delta t} S(\Delta t)^k b \right) = \frac{\Delta t}{2} \coth\left(\frac{\Delta t}{2}(zI - L)\right) b = (zI - L)^{-1} b + \frac{\Delta t^2}{12}(zI - L) b + \dots
$$

An exact semigroup contributes even powers $\Delta t^2, \Delta t^4, \dots$, while a $p$-th order asymmetric stepper adds $\Delta t^p, \Delta t^{p+1}, \dots$. Evaluating $R_{\Delta t / 2^j}$ across a dyadic ladder and applying Richardson extrapolation eliminates both error families without forming $L$, accepting (`ZResolventResult.accept`) only when the observed defect order agrees with the leading assumed order.

---

## 2. Free Probability and Spectral Composition (`resona.free`)

### 2.1 Non-commutativity, Voiculescu transforms, and Speicher cumulants

Knowing the eigenvalues of two Hermitian matrices $A$ and $B$ does not determine the eigenvalues of $A + B$: as $U$ varies over the unitary group $\mathrm{U}(N)$, the spectrum of $A + U B U^*$ sweeps out the convex Horn polytope bounded by Weyl's and Horn's inequalities. In moment coordinates, $\tau((A + B)^p)$ expands into $2^p$ trace words, and mixed words such as $\tau(ABAB)$ depend on the relative alignment of the two eigenbases.

Voiculescu (1986, 1987) proved that if $A_N$ and $B_N$ have limiting spectral distributions $\mu_A$ and $\mu_B$ as $N \to \infty$ and their eigenbases are placed in generic position by a Haar-distributed random unitary $U_N \in \mathrm{U}(N)$ (or orthogonal $Q_N \in \mathrm{O}(N)$), then $A_N$ and $U_N B_N U_N^*$ become *asymptotically free*. Under freeness, the spectrum of $A + B$ concentrates deterministically onto the free additive convolution $\mu_A \boxplus \mu_B$, and for positive semidefinite $A$, the spectrum of $A^{1/2} B A^{1/2}$ concentrates onto the free multiplicative convolution $\mu_A \boxtimes \mu_B$.

Just as the Fourier log-characteristic function linearizes classical convolution of independent random variables, Voiculescu's $R$-transform and $S$-transform linearize $\boxplus$ and $\boxtimes$. Given the Cauchy transform $G_\mu(z)$ and the moment generating series $\psi_\mu(z) = \sum_{p=1}^\infty m_p z^p = z^{-1} G_\mu(z^{-1}) - 1$, their functional inverses near zero define

$$
R_\mu(w) = G_\mu^{\langle -1 \rangle}(w) - \frac{1}{w} = \sum_{n=1}^\infty \kappa_n(\mu) w^{n-1}, \qquad S_\mu(w) = \frac{1 + w}{w} \, \psi_\mu^{\langle -1 \rangle}(w),
$$

satisfying the exact linearization identities

$$
R_{\mu \boxplus \nu}(w) = R_\mu(w) + R_\nu(w), \qquad S_{\mu \boxtimes \nu}(w) = S_\mu(w) \, S_\nu(w), \qquad \kappa_n(\mu \boxplus \nu) = \kappa_n(\mu) + \kappa_n(\nu).
$$

Combinatorially, Speicher (1994) showed that the coefficients $\kappa_n(\mu)$, the *free cumulants*, arise from Möbius inversion on the lattice $\mathrm{NC}(n)$ of non-crossing partitions, $m_n = \sum_{\pi \in \mathrm{NC}(n)} \prod_{V \in \pi} \kappa_{|V|}$. Generating functions turn this lattice sum into Lagrange's functional relation between $M(z) = 1 + \sum_{n \ge 1} m_n z^n$ and $C(z) = 1 + \sum_{n \ge 1} \kappa_n z^n$:

$$
M(z) = C\bigl(z M(z)\bigr), \qquad \kappa_n = m_n - \sum_{k=1}^{n-1} \kappa_k \, [z^{n-k}] M(z)^k.
$$

In `resona.free`, `free.cauchy`, `free.r_transform`, `free.s_transform`, `free.r_inverse`, `free.s_inverse`, `free.cumulants`, `free.moments_from_cumulants`, and `free.boxplus` implement these maps directly on probed `HermitianSpectrum` instances or discrete `(nodes, weights)` pairs. [`theory/free_prob_bridge.py`](theory/free_prob_bridge.py) verifies cumulant additivity on Haar-rotated $2500 \times 2500$ matrices (finite-$N$ residual $2.8 \times 10^{-2}$ up to $n = 5$) and contrasts it with collinear $B = A$, where $\kappa_n(2A) = 2^n \kappa_n(A)$ violates additivity for all $n \ge 2$.

### 2.2 Freeness defect and the free central limit theorem

By definition, subalgebras generated by $A$ and $B$ are free with respect to $\tau$ if and only if every alternating product of centered polynomials vanishes:

$$
\tau(\mathring{A}_1 \mathring{B}_1 \mathring{A}_2 \mathring{B}_2 \cdots \mathring{A}_m \mathring{B}_m) = 0, \qquad \mathring{A}_j = p_j(A) - \tau(p_j(A))I, \quad \mathring{B}_j = q_j(B) - \tau(q_j(B))I,
$$

which Speicher proved equivalent to the vanishing of all mixed free cumulants. For finite $N \times N$ matrices in Haar generic position, second-order free probability shows that alternating centered traces fluctuate around zero at scale $O(N^{-1})$ in expectation and $O(N^{-1})$ in variance (hence $O(N^{-1/2})$ or $O(N^{-1})$ depending on normalization), whereas commuting or aligned operators carry $O(1)$ mixed cumulants. `free.freeness_defect` (and `free.cross_moment`) estimates $|\tau(\mathring{A}\mathring{B}\mathring{A}\mathring{B}\cdots)|$ matrix-free via block Hutchinson probes. Because $p$ Gaussian probes introduce a statistical standard error of $O((pN)^{-1/2})$, the default probe count cleanly separates $O(1)$ non-freeness from freeness ([`theory/freeness_criterion.py`](theory/freeness_criterion.py) measures $\approx 10^{-3}$ for a Haar-free pair versus $\approx 28$ for a shared-basis pair), while resolving genuine $O(N^{-1})$ finite-size deviations requires scaling $p$.

Immediate from cumulant additivity and homogeneity $\kappa_n(c X) = c^n \kappa_n(X)$ is Voiculescu's free central limit theorem: for $K$ freely independent, centered, unit-variance copies $X_1, \dots, X_K$, the normalized sum $S_K = K^{-1/2}(X_1 + \dots + X_K)$ has free cumulants $\kappa_1(S_K) = 0$, $\kappa_2(S_K) = 1$, and $\kappa_n(S_K) = K^{1 - n/2} \kappa_n(X_1) \to 0$ for every $n \ge 3$. The unique law with $R_{\text{sc}}(w) = w$ (only $\kappa_2 = 1$ nonzero) satisfies $G_{\text{sc}}(z) - 1/G_{\text{sc}}(z) = z$, yielding Wigner's semicircle density $\rho_{\text{sc}}(x) = (2\pi)^{-1}\sqrt{4 - x^2}$ on $[-2, 2]$. [`theory/free_clt.py`](theory/free_clt.py) tracks $\kappa_4(S_K) \cdot K \approx -1$ across $K = 1, 2, 4, 8, 16$ for Bernoulli variables ($\kappa_4 = -1$), confirming the exact $K^{-1}$ fourth-cumulant decay.

### 2.3 Pastur subordination, edge criticality, and operator-valued disorder

When a deterministic Hermitian operator $A$ is perturbed by a free Wigner matrix $W$ of variance $\sigma^2$ ($R_{\mu_W}(w) = \sigma^2 w$), substituting $w = G_{A \boxplus W}(z)$ into $G_{A \boxplus W}^{\langle -1 \rangle}(w) = G_A^{\langle -1 \rangle}(w) + \sigma^2 w$ yields Pastur's self-consistent subordination equation for $g(z) = G_{A \boxplus W}(z)$:

$$
g(z) = G_A\bigl(z - \sigma^2 g(z)\bigr) = \frac{1}{N} \sum_{i=1}^N \frac{1}{z - \sigma^2 g(z) - a_i}.
$$

In the upper half-plane $\operatorname{Im} z > 0$, the Pick–Nevanlinna map $T_z(g) = G_A(z - \sigma^2 g)$ maps $\mathbb{C}^-$ strictly into itself and possesses a unique fixed point $g_*(z)$ by the Earle–Hamilton / Denjoy–Wolff theorem. `free.pastur_subordination` and `free.pastur_subordination_grid` compute $g_*(z)$ by damped fixed-point iteration with active-set compaction, and `free.averaged_density` extracts the disordered density of states. The local asymptotic contraction factor is the modulus of the complex derivative, computed by `free.subordination_contraction`:

$$
|T_z'(g_*)| = \sigma^2 |G_A'(z - \sigma^2 g_*)| = \sigma^2 \left| \frac{1}{N} \sum_{i=1}^N \frac{1}{(z - \sigma^2 g_* - a_i)^2} \right|.
$$

Deep in the spectral bulk or far outside the support, $|T_z'(g_*)| < 1$ is bounded away from unity and convergence takes a handful of steps. As $z$ approaches a real spectral edge $x_e$, however, $z - \sigma^2 g_*(z)$ hits a branch point where $1 + \sigma^2 G_A'(w) = 0$, driving $|T_z'(g_*)| \to 1$ and causing critical slowing down ([`theory/subordination_chaos.py`](theory/subordination_chaos.py)). As measured in [`theory/critical_window.py`](theory/critical_window.py), the width $d(\varepsilon) \propto (\sigma^2)^\alpha$ of the near-critical zone $|T_z'| > 1 - \varepsilon$ depends non-universally on the singularity profile of the unperturbed measure $\mu_A$.

Scalar subordination requires spatially homogeneous disorder variance. When $H = A + X$ consists of a block-diagonal Hermitian operator $A = \operatorname{diag}(A_1, \dots, A_b)$ (block $k$ of size $n_k$, weight $w_k = n_k / N$) perturbed by a Wigner-type block random matrix $X$ with inhomogeneous variance profile $\operatorname{Var}(X_{ij}) = S_{k\ell} / N$ ($i \in \text{block } k$, $j \in \text{block } \ell$), $A$ and $X$ are asymptotically free only over the $b$-dimensional block-diagonal subalgebra, not over $\mathbb{C}$ (Ajanki, Erdős & Krüger 2017). Replacing $S$ by its scalar average $\bar{\sigma}^2 = \sum_{k,\ell} w_k S_{k\ell} w_\ell$ predicts the wrong spectral bulk and can leak fake density across clean gaps. Instead, the block Stieltjes transforms $g_k(z) = n_k^{-1} \operatorname{Tr}_k (zI - H)^{-1}$ satisfy the coupled *vector Dyson equation*:

$$
g_k(z) = G_k\bigl(z - S[g]_k\bigr), \qquad S[g]_k = \sum_{\ell=1}^b S_{k\ell} w_\ell g_\ell(z).
$$

For $\operatorname{Im} z > 0$, the averaged map $g \mapsto \frac{1}{2}\bigl(g + G(z - S[g])\bigr)$ is a strict Earle-Hamilton contraction of the Kobayashi / hyperbolic metric on $(\mathbb{C}^-)^b$, guaranteeing convergence from any lower-half-plane start to the unique Herglotz solution (`free.block_subordination`, returning `BlockSubordinationResult` with recomputed Dyson residual, observed hyperbolic contraction factor, Herglotz check, and Shiryaev-Roberts stall flag in `BlockCert`; for uniform $S \equiv \sigma^2$, $\sum_k w_k g_k$ reduces identically to scalar `pastur_subordination`). More general site-dependent diagonal disorder $H = A + \operatorname{diag}(V_{11}, \dots, V_{NN})$ with off-diagonal $A$ requires the $N$-component matrix Dyson equation verified in [`theory/operator_valued.py`](theory/operator_valued.py) and discussed in [`FRONTIER.md`](FRONTIER.md).

### 2.4 Complex inviscid Burgers flow and Biane's exact caustics

Replacing discrete variance $\sigma^2$ by continuous time $t \ge 0$ defines the free semicircular heat flow $\mu_t = \mu_0 \boxplus \mathrm{sc}_t$. Differentiating $G_t(z) = G_0(z - t G_t(z))$ implicitly with respect to $t$ and $z$ reveals that the Cauchy transform satisfies the complex inviscid Burgers partial differential equation:

$$
\frac{\partial G_t}{\partial t} + G_t \frac{\partial G_t}{\partial z} = 0, \qquad G_{t=0}(z) = G_0(z).
$$

Along characteristic lines $z(t) = u + t G_0(u)$, $G_t(z(t)) = G_0(u)$ remains constant. In $R$-transform coordinates, the nonlinear Burgers evolution becomes strictly linear: $R_{\mu_t}(w) = R_{\mu_0}(w) + t w$, verified to machine precision in [`theory/shock_is_linear.py`](theory/shock_is_linear.py). On the real axis, spectral edges and band mergers correspond to *caustics* (Burgers shocks) where straight characteristics intersect and $\partial_u z(t) = 1 + t G_0'(u)$ vanishes (`free.burgers_flow`, `free.shock_time`, [`theory/burgers_shock.py`](theory/burgers_shock.py)).

Biane (1997) proved that every connected component of the real support of $\mu_t$ has analytic density with $x^{1/2}$ behavior at simple edges and $x^{1/3}$ cusps at exact band-merging times, and characterized the exact gap-closing time $t_c$ algebraically. For a discrete initial measure $\mu_0 = \sum_{i=1}^m w_i \delta_{\lambda_i}$ with an open spectral gap $(\lambda_r, \lambda_{r+1})$, the map $x_t(u) = u + t G_0(u)$ has second derivative

$$
x_t''(u) = 2t \sum_{i=1}^m \frac{w_i}{(u - \lambda_i)^3},
$$

which decreases strictly and monotonically from $+\infty$ as $u \to \lambda_r^+$ to $-\infty$ as $u \to \lambda_{r+1}^-$. Consequently, $x_t''(u)$ has a unique inflection root $u_* \in (\lambda_r, \lambda_{r+1})$ *independent of $t$*. The gap closes at the exact instant $t_c$ when $x_{t_c}'(u_*) = 0$:

$$
\sum_{i=1}^m \frac{w_i}{(u_* - \lambda_i)^3} = 0, \qquad t_c = \left( \sum_{i=1}^m \frac{w_i}{(u_* - \lambda_i)^2} \right)^{-1}.
$$

For two atoms separated by $D = \lambda_2 - \lambda_1$ with weights $w_1, w_2$, this reduces in closed form to $t_c = D^2 / (w_1^{1/3} + w_2^{1/3})^3$ (giving $t_c = 1$ for $\frac{1}{2}(\delta_{-1} + \delta_{+1})$). `free.caustic_time` brackets and solves the cubic-sum root $u_*$ inside every open gap via safeguarded Newton iteration and evaluates $t_c$ in extended precision, returning `CausticResult` within 1 ulp of exact value ($1.154619118814994$ vs closed form $1.1546191188149937$ in $12.5\text{ ms}$, with exact scaling $t_c(\alpha \mu) = \alpha^2 t_c(\mu)$ and shift invariance $t_c(\mu + c) = t_c(\mu)$) without broadening $\eta$ or grid discretization.

Under inhomogeneous block flow adding $(t / \bar{\sigma}^2) S$ (`free.block_caustic`, where $t$ carries the exact $\text{Op}^2$ variance unit of `free.caustic_time`), gap closing acquires a genuine geometric twist. In subordinated coordinates $u = x\mathbf{1} - \tau W G(u)$ ($W = S \operatorname{diag}(w)$, $\tau = t/\bar{\sigma}^2$), spectral edges trace smooth fold curves defined by

$$
u + \tau W G(u) = x\mathbf{1}, \qquad \bigl(I_b - \tau W D(u)\bigr)\psi = 0, \qquad \|\psi\|_2 = 1, \qquad D(u) = \operatorname{diag}\bigl(-G_k'(u_k)\bigr),
$$

with Perron vector $\psi \ge 0$ where the top eigenvalue $\rho(\tau W D(u))$ reaches $1$. Crucially, off-diagonal block coupling can push an open gap sideways faster than it narrows: **a spectral gap edge under structured block noise need not move monotonically in $t$**, so a fixed energy $x$ inside an initial gap can enter the bulk and exit back into the open gap before the two fold branches finally collide at the top of the curve! Consequently, naive first-entry scans at fixed $x$ underestimate $t_c$. `free.block_caustic` prunes non-competitive gaps via vectorized real-branch lower bounds, continues the fold curve upward by pseudo-arclength continuation, and polishes the peak via Newton's method on the extended Pearcey cusp system adding $\sum_{k=1}^b w_k \psi_k^3 G_k''(u_k) = 0$ (where the edge density exponent switches from Airy fold $1/2$ to Pearcey cusp $1/3$; Ajanki, Erdős & Krüger 2017), while reducing bit-for-bit to Biane's scalar `free.caustic_time` whenever $S$ is uniform.

### 2.5 Hermitization and non-Hermitian Brown measures

For a non-normal operator $A$, eigenvalues can be acutely unstable under infinitesimal perturbations, and trace moments $\tau(A^p)$ are blind to non-analytic structure (a nilpotent Jordan block has $\tau(A^p) = 0$ for all $p \ge 1$, the same moments as the zero matrix). In finite von Neumann algebras, Brown (1986) and Haagerup & Larsen (2000) defined a canonical complex-plane spectral distribution $\mu_A$ from the Fuglede–Kadison determinant via the logarithmic potential:

$$
S_A(z) = \frac{1}{N} \log |\det(A - zI)| = \frac{1}{2N} \operatorname{Tr} \log\bigl((A - zI)^*(A - zI)\bigr), \qquad \mu_A = \frac{1}{2\pi} \Delta_z S_A
$$

in the distributional sense ($\Delta_z = \partial_x^2 + \partial_y^2$). Because $H(z) = (A - zI)^*(A - zI) \succeq 0$ (or equivalently the $2N \times 2N$ Feinberg–Zee Hermitian dilation used in `algebra.hermitian_dilation`) is Hermitian positive semidefinite at every grid point $z \in \mathbb{C}$, `free.log_potential` and `free.brown_measure` can evaluate $S_A(z)$ matrix-free via stochastic Lanczos quadrature given `matvec` and `rmatvec`, alongside a fast $O(N^3 + N^2 |\text{grid}|)$ Householder–Hessenberg exact reference. Furthermore, when $A$ and $B$ are $^*$-free, `free.brown_boxplus` evaluates the Brown measure of $A + B$ pointwise in $z$ by computing the Hermitian free convolution of their Hermitized blocks. Because $S_A(z)$ has logarithmic singularities at discrete eigenvalues, finite-grid discrete Laplacians mingled with stochastic SLQ variance must be interpreted as smoothed macroscopic densities (such as Girko's circular law $\pi^{-1} \mathbf{1}_{|z| \le 1}$ for Ginibre matrices) rather than sharp atomic locators.

---

## 3. Finite-Sample Random Matrix Theory (`resona.rmt`)

### 3.1 Marchenko–Pastur bulk law and the BBP phase transition

Consider an $m \times n$ signal-plus-noise data matrix $X = S + \sigma Z$, where $Z$ has independent zero-mean, unit-variance entries, $d = \min(m, n)$, $D = \max(m, n)$, and the rectangular aspect ratio is $\beta = d / D \in (0, 1]$. When $S = 0$ and $d, D \to \infty$ with $d/D \to \beta$, Marchenko & Pastur (1967) proved that the empirical eigenvalue distribution of the sample Gram matrix $D^{-1} X^* X$ (for $m \ge n$, or $D^{-1} X X^*$ otherwise) converges almost surely to

$$
d\mu_{\text{MP}}(\lambda) = \frac{\sqrt{(\lambda_+ - \lambda)(\lambda - \lambda_-)}}{2\pi \sigma^2 \beta \lambda} \, \mathbf{1}_{[\lambda_-, \lambda_+]}(\lambda) \, d\lambda, \qquad \lambda_\pm = \sigma^2 (1 \pm \sqrt{\beta})^2.
$$

On the singular-value scale of $X$, the noise bulk spans $[\sigma(\sqrt{D} - \sqrt{d}), \, \sigma(\sqrt{D} + \sqrt{d})]$. When $\sigma$ is unknown and $S$ has low rank $r \ll d$, matching the median of all $d$ sample eigenvalues directly to the theoretical Marchenko–Pastur median $\mu_{\text{med}}(\beta)$ overestimates $\sigma^2$ because the $r$ signal spikes shift the empirical quantile upward. `rmt.spikes` and `rmt.marchenko_pastur` eliminate this bias by solving a discrete fixed-point iteration: given current spike count $r_k$, $\hat{\sigma}^2_{k+1}$ is calibrated by matching the median of the bottom $d - r_k$ eigenvalues to the exact Gauss–Legendre Marchenko–Pastur median at aspect ratio $(d - r_k)/(D - r_k)$, and $r_{k+1}$ counts the eigenvalues exceeding $\hat{\sigma}^2_{k+1}(\sqrt{D - r_k} + \sqrt{d - r_k})^2 / D$.

Crucially, not every nonzero singular value of $S$ emerges from the noise bulk. For a unit-norm rank-one signal $D^{-1/2} X = \theta u v^* + D^{-1/2} Z$ ($\sigma = 1$), Baik, Ben Arous & Péché (2005) for sample covariances and Benaych-Georges & Nadakuditi (2012) for rectangular matrices established a sharp phase transition at $\theta_c = \beta^{1/4}$:

- **Subcritical ($\theta \le \beta^{1/4}$):** $\sigma_1(D^{-1/2} X) \to 1 + \sqrt{\beta}$ almost surely, and the sample singular vectors are asymptotically orthogonal to the planted signal ($|\langle \hat{u}_1, u \rangle|^2 \to 0$, $|\langle \hat{v}_1, v \rangle|^2 \to 0$).
- **Supercritical ($\theta > \beta^{1/4}$):** the top singular value detaches to a deterministic location strictly above $1 + \sqrt{\beta}$,

$$
\sigma_1(D^{-1/2} X) \xrightarrow{\text{a.s.}} \sqrt{\frac{(1 + \theta^2)(\beta + \theta^2)}{\theta^2}}, \qquad |\langle \hat{u}_1, u \rangle|^2 \to \frac{\theta^4 - \beta}{\theta^2(\theta^2 + \beta)}, \qquad |\langle \hat{v}_1, v \rangle|^2 \to \frac{\theta^4 - \beta}{\theta^2(\theta^2 + 1)}.
$$

Therefore `rmt.spikes` estimates the *statistically detectable* rank above the BBP horizon rather than the algebraic rank of $S$. When $A$ is accessible only via matrix-vector products, `rmt.mp_rank` estimates the soft effective rank $(\sum \sigma_i^2)^2 / \sum \sigma_i^4$ from a Gaussian sketch $Y = AG \in \mathbb{C}^{m \times p}$. Because the naive plug-in ratio $\|Y\|_F^4 / \|Y^* Y\|_F^2$ inflates its denominator via diagonal probe self-contractions $\mathbb{E}[\|g_r^* A^* A g_r\|^2]$, `rmt.mp_rank` forms unbiased U-statistics over off-diagonal pairs $r \ne s$, reducing relative error on a rank-42.8 benchmark from $56\%$ (naive, $p = 32$) to $16.8\%$ ($p = 32$) and $1.5\%$ ($p = 128$).

### 3.2 Optimal singular-value shrinkage

Because supercritical sample singular vectors $\hat{u}_i, \hat{v}_i$ carry cosine loss $|\langle \hat{u}_i, u_i \rangle| < 1$ while sample singular values $s_i$ are inflated upward, truncating the SVD at the bulk edge without shrinking $s_i$ overshoots $S$ in Frobenius norm. Among singular-vector-preserving estimators $\hat{S} = \sum_i \eta(s_i) \hat{u}_i \hat{v}_i^*$, the oracle weight minimizing $\|\hat{S} - S\|_F^2$ is $\eta_i^* = \hat{u}_i^* S \hat{v}_i$. `rmt.shrink_singular` provides four shrinkage rules (shared via `_core.shrink_weights` with `algebra.polar` and `dynamics.koopman`):

1. **Gavish–Donoho optimal white-noise shrinker (`method='gavish_donoho'`).** Under isotropic white noise of level $\sigma$, Gavish & Donoho (2017) derived the exact asymptotic Frobenius-optimal shrinkage in normalized units $y = s / (\sigma \sqrt{D})$:

$$
\eta_{\text{GD}}(s) = \sigma \sqrt{D} \, \frac{\sqrt{(y^2 - \beta - 1)^2 - 4\beta}}{y} \, \mathbf{1}_{y > 1 + \sqrt{\beta}}.
$$

2. **Nadakuditi data-driven `OptShrink` (`method='optshrink'`, default).** When the noise bulk is bi-unitarily invariant rather than white Marchenko–Pastur, Nadakuditi (2014) showed that $\eta_i^*$ converges almost surely to

$$
\eta_{\text{Opt}}(s_i) = -2 \, \frac{D_\mu(s_i)}{D_\mu'(s_i)},
$$

where $D_\mu(z)$ is the rectangular $D$-transform evaluated directly from the empirical singular values of the $(m - r) \times (n - r)$ noise bulk complement:

$$
D_\mu(z) = \left( \frac{1}{m - r} \sum_{j > r} \frac{z}{z^2 - s_j^2} \right) \left( \frac{m - n}{n - r} \frac{1}{z} + \frac{1}{n - r} \sum_{j > r} \frac{z}{z^2 - s_j^2} \right) \quad (m \ge n).
$$

`OptShrink` adapts automatically to structured or colored noise bulks and relies on $\hat{\sigma}$ solely to split spikes from bulk.
3. **Optimal hard threshold (`method='hard'`).** Retains $s_i$ unchanged iff $s_i > \lambda_*(\beta) \hat{\sigma} \sqrt{D}$, where $\lambda_*(\beta) = \sqrt{2(\beta + 1) + \frac{8\beta}{\beta + 1 + \sqrt{\beta^2 + 14\beta + 1}}}$ is the Gavish–Donoho (2014) Frobenius-optimal hard threshold ($\lambda_*(1) = 4/\sqrt{3} \approx 2.309$, strictly above the soft bulk edge $1 + \sqrt{1} = 2$).
4. **Soft thresholding (`method='soft'`).** Subtracts the bulk edge $\hat{\sigma}(\sqrt{D} + \sqrt{d})$ and clips at zero.

### 3.3 Rotationally invariant covariance and precision cleaning

Let $C = T^{-1} X X^* = \sum_{i=1}^N \lambda_i u_i u_i^*$ be a sample covariance matrix of $N$ variables from $T$ samples at aspect ratio $q = N / T > 0$, drawn from an unknown population covariance $\Sigma \succ 0$. Whenever no prior structure singles out a preferred coordinate basis, the natural equivariant class consists of rotationally invariant estimators $\Xi(C) = \sum_{i=1}^N \xi_i u_i u_i^*$ satisfying $\Xi(Q C Q^*) = Q \Xi(C) Q^*$ for all unitary $Q$. The Frobenius-optimal oracle eigenvalues are the quadratic projections $\xi_i^{\text{orc}} = u_i^* \Sigma u_i$. Remarkably, Ledoit & Péché (2011) and Bun, Bouchaud & Potters (2017) proved via multiplicative free deconvolution that $\xi_i^{\text{orc}}$ is asymptotically observable from the sample spectrum alone:

$$
\xi_i = \frac{\lambda_i}{\bigl|1 - q + q \lambda_i \, g_C(\lambda_i - i\eta)\bigr|^2},
$$

where $g_C(z) = N^{-1} \sum_{j=1}^N (\lambda_j - z)^{-1}$ (with sign convention matching $\operatorname{Im} g_C(\lambda - i\eta) > 0$, or equivalently $|1 - q - q \lambda_i G_C(\lambda_i + i\eta)|^2$ for $G_C(z) = N^{-1}\sum_j (z - \lambda_j)^{-1}$). In `rmt.clean_covariance`, `loo=True` (default) evaluates the Stieltjes sum leave-one-out at bulk-unit smoothing $\eta = N^{-1/2}$, re-admitting the self-term weighted by local bulk density so isolated outlier spikes are not artificially shrunk toward zero, and renormalizes $\sum_i \xi_i = \sum_i \lambda_i$ (`preserve_trace=True`). With `mode='additive'`, additive Wigner noise $C = A + \sigma_{\text{noise}} W$ is deconvolved instead via $\xi_i = \lambda_i - 2 \sigma_{\text{noise}}^2 \operatorname{Re} G_C(\lambda_i + i\eta)$.

To estimate the *precision matrix* $\Sigma^{-1}$ (`inverse=True`, defined for $q = N/T < 1$ and $C \succ 0$), the oracle target is $\zeta_i^{\text{orc}} = u_i^* \Sigma^{-1} u_i$. `rmt.clean_covariance` implements two rotationally invariant precision estimators:

- **Reciprocal of cleaned eigenvalues (`precision='reciprocal'`, default):** $\zeta_i = 1 / \max(\xi_i, \lambda_{\min})$, inverting the trace-preserving leave-one-out covariance estimate.
- **Direct Ledoit–Péché inverse-RIE (`precision='zeta'`):**

$$
\zeta_i = \frac{1 - q + 2 q \lambda_i \operatorname{Re} g_C(\lambda_i - i\eta)}{\lambda_i},
$$

floored at $1/\lambda_{\max}$.

Although both estimators converge to the same deterministic limit as $N, T \to \infty$ and outperform naive inversion $1/\lambda_i$ by $20\times$ to $10^4\times$ in Frobenius mean-squared error, their finite-sample behaviors cross over sharply across $q \in (0, 1)$. At small $q$ (e.g. $q = 1/4$), $\xi_i$ fluctuates weakly around $\xi_i^{\text{orc}}$, and convexity of $x \mapsto 1/x$ introduces a mild Jensen bias in `reciprocal`, leaving `zeta` slightly sharper (MSE $0.0105$ vs $0.0117$, against $0.284$ for $1/\lambda_i$). As $q$ increases toward $1$ and the lower sample edge $(1 - \sqrt{q})^2$ approaches zero, dividing the finite-$\eta$ smoothed Hilbert transform $\operatorname{Re} g_C(\lambda_i - i\eta)$ by tiny eigenvalues $\lambda_i$ amplifies boundary error in `zeta`, whereas `reciprocal` stays regular ($0.020$ vs $0.042$ at $q = 1/2$; $0.025$ vs $0.125$ at $q = 2/3$; $0.058$ vs $3.2$ at $q = 0.91$). Both estimators obey exact scale equivariance $\Xi_{\text{inv}}(\alpha C) = \alpha^{-1} \Xi_{\text{inv}}(C)$.

### 3.4 Second-order conditional spikes and Dyson $\beta$-ensembles

Linear supervised dimension reduction methods based on conditional slice means $\mathbb{E}[x \mid y]$ fail identically whenever a response $y$ depends symmetrically on features $x \in \mathbb{R}^d$ through quadratic or bilinear interactions such as $y = x_1^2$ or $y = x_1 x_2$. `rmt.conditional_covariance_spikes` implements sliced average variance estimation (Cook & Weisberg 1991) combined with permutation null calibration: after whitening $z = \hat{\Sigma}^{-1/2}(x - \bar{x})$, partitioning $y$ into slices $h = 1, \dots, H$ of empirical mass $p_h$, and forming within-slice covariances $\hat{V}_h = \operatorname{Cov}(z \mid y \in S_h)$, it diagonalizes

$$
M = \sum_{h=1}^H p_h (I_d - \hat{V}_h)^2 \succeq 0.
$$

Because finite-sample slice covariances generate a non-trivial Wishart bulk in $M$ even under independence $y \perp x$, the detection threshold is set non-parametrically as the maximum top eigenvalue $\lambda_{\max}(M_\pi)$ across random permutations $\pi$ of $y$, and directions exceeding this threshold are mapped back to original feature coordinates via $\hat{\Sigma}^{-1/2}$.

For short-range eigenvalue correlations and quantum chaos diagnostics, `rmt.level_spacing_ratio` computes the Oganesyan–Huse–Atas consecutive spacing ratio $r_i = \min(s_i, s_{i+1}) / \max(s_i, s_{i+1})$ ($s_i = \lambda_{i+1} - \lambda_i$), whose local division cancels smooth variations in the macroscopic density of states without delicate spectral unfolding. Its ensemble averages distinguish integrable Poisson levels ($\langle r \rangle = 2\ln 2 - 1 \approx 0.3863$) from Wigner–Dyson chaotic symmetry classes ($\langle r \rangle \approx 0.5307$ for GOE at $\beta = 1$, $0.5996$ for GUE at $\beta = 2$, and $0.6744$ for GSE at $\beta = 4$; `rmt.classify_ensemble`). Note that superposing independent symmetry sectors destroys level repulsion between distinct blocks and drives $\langle r \rangle$ back toward the Poisson value, so symmetry reduction must precede spacing analysis. Continuous Dyson $\beta$-ensembles for arbitrary real $\beta > 0$ are generated in $O(n^2)$ work by `rmt.dyson_ensemble` via the Dumitriu–Edelman (2002) symmetric tridiagonal matrix with $\mathcal{N}(0, 2)$ diagonals and $\chi_{\beta(n-j)}$ subdiagonals, normalized to the semicircle $[-2, 2]$. Complementary macroscopic density closures are provided by `rmt.beta_levels`, `rmt.fit_beta_levels`, `rmt.levels` (maximum-entropy Beta quantile reconstruction from spectral support and two moments), and `rmt.weyl_exponent`.

---

## 4. Certified Matrix Factorizations and Non-Commutative Order (`resona.algebra`)

### 4.1 Polar decomposition and the `(V, s)` eigen-witness certificate

Every matrix $X \in \mathbb{C}^{m \times n}$ with thin singular value decomposition $X = U \operatorname{diag}(s_1, \dots, s_r) V^*$ ($r = \min(m, n)$) admits a canonical polar factorization $X = \hat{U} P$ where $\hat{U} = U V^*$ has orthonormal columns ($m \ge n$) or rows ($m \le n$) minimizing $\|\hat{U} - X\|_F$ over partial isometries (Higham 2008), and $P = V \operatorname{diag}(s) V^* \succeq 0$ is Hermitian positive semidefinite. `algebra.polar` computes exact polar factors (`denoise=False`), shrinkage-weighted contractions $\hat{U}_w = U \operatorname{diag}(w) V^*$ with $\|\hat{U}_w\|_2 \le 1$ (`denoise` in `'optshrink'`, `'gavish_donoho'`, or polynomial `'bulk_filter'`), and randomized subspace sketches (`solver='randomized'`), alongside subspace geometry primitives (`algebra.procrustes`, `algebra.subspace_angles`, `algebra.orthogonal_projector`, `algebra.streaming_svd`, `algebra.hermitian_dilation`).

Every `PolarResult` carries a randomized Freivalds (1977) verification certificate (`FreivaldsCertificate`) running in $O(mnk)$ operations ($k = 30$ probes, strictly sub-cubic relative to the $O(mn \min(m, n))$ factorization). A subtle mathematical trap motivates its design. Suppose a numerical defect or memory corruption flips the sign of a tiny singular mode $s_j \ll s_1$, producing $\hat{U}_{\text{flip}} = \hat{U} - 2 u_j v_j^*$. Then $\hat{U}_{\text{flip}}$ remains an exact partial isometry ($\hat{U}_{\text{flip}}^* \hat{U}_{\text{flip}} = I$), and setting $P' = \hat{U}_{\text{flip}}^* X = V \operatorname{diag}(s_1, \dots, -s_j, \dots, s_r) V^*$ satisfies both $\hat{U}_{\text{flip}} P' = X$ and $P'^* = P'$ identically! Worse, checking positive semidefiniteness via random quadratic forms $g^* P' g \ge -\tau \|P'\|_2$ misses the negative eigenvalue $-s_j \approx -10^{-6} s_1$ with probability approaching $1$ unless a random Gaussian vector $g$ happens to align within angle $\sqrt{s_j / s_1}$ of $v_j$.

`algebra.polar` closes this loophole by requiring an explicit *spectral positive-semidefinite witness* $(V, s)$ for $P$ and testing three simultaneous invariants against dtype-derived componentwise rounding bounds ($u_{\text{float32}}$ or $u_{\text{float64}}$):

1. **Direct spectrum non-negativity:** $s_j \ge -\tau_{\text{psd}}$ checked deterministically on every entry $j = 1, \dots, r$.
2. **Witness orthonormality:** $V^* (V g) = g$ probed on $k$ Gaussian vectors $g \in \mathbb{C}^r$.
3. **Factored polar identity:** $\hat{X} (V g) = \hat{U} \bigl(V (s \circ g)\bigr)$, where $\hat{X} = X V \operatorname{diag}(w) V^*$ ($\hat{X} = X$ in the exact full-rank case), probed on $k$ Gaussian vectors.

A sign-flipped factor $\hat{U}_{\text{flip}}$ is now trapped in a three-way contradiction: pairing $\hat{U}_{\text{flip}}$ with the true $(V, s)$ fails check (3) along $v_j$ with residual $2 s_j |g_j|$, which is scaled relative to componentwise evaluation bounds and caught with probability $1$ in exact arithmetic; passing the true eigenvalues of $P'$ fails check (1) deterministically at index $j$; and forging $|s_j|$ fails check (3). Batched inputs `(..., m, n)` are certified slice-by-slice and accepted if and only if every slice passes.

### 4.2 Approximate joint diagonalization

Given a family of $K$ Hermitian matrices $H_1, \dots, H_K \in \mathbb{C}^{n \times n}$, `algebra.joint_diag` seeks a single unitary (or real orthogonal) matrix $U$ minimizing the joint off-diagonal Frobenius energy

$$
\mathcal{E}_{\text{off}}(U) = \left( \sum_{m=1}^K \bigl\| U^* H_m U - \operatorname{diag}(U^* H_m U) \bigr\|_F^2 \right)^{1/2}
$$

via Cardoso & Souloumiac's (1996) sweeps of exact $2 \times 2$ Givens–Jacobi rotations arranged in disjoint parallel rounds. Because unitary conjugation preserves total Frobenius norm $\sum_m \|H_m\|_F^2$, minimizing $\mathcal{E}_{\text{off}}(U)^2$ is equivalent to maximizing diagonal concentration $\sum_{m, i} |(U^* H_m U)_{ii}|^2$, and each elementary rotation strictly decreases the objective. When $[H_\ell, H_m] = 0$ for all pairs, $\mathcal{E}_{\text{off}}(U)$ reaches machine zero and simultaneous diagonalization lifts individual eigenvalue degeneracies cleanly; when the family does not commute, the iteration converges to a stationary compromise basis where the Riemannian gradient on $\mathrm{U}(n)$ vanishes:

$$
S(U) = \sum_{m=1}^K \bigl[ \operatorname{diag}(M_m), \, M_m \bigr] = 0, \qquad M_m = U^* H_m U.
$$

`JointDiagResult` attaches a certificate verifying $U^* U = I_n$, first-order commutator stationarity $\|S(U)\|_F$, a Hutchinson confidence band on $\mathcal{E}_{\text{off}}$, and a Shiryaev–Roberts sequential change-point alarm on per-sweep rotation angles that flags non-commuting rate collapse without raising an exception.

### 4.3 Non-commutative word order and Magnus commutators

Consider a discrete product of exponentials $W = \prod_{t=1}^L \exp(h A_{x_t})$ driven by a schedule $x = (x_1, \dots, x_L)$ over an alphabet of $m$ non-commuting generators $\{A_1, \dots, A_m\}$ with step parameter $h$. By the Baker–Campbell–Hausdorff and discrete Magnus expansion, $W = \exp(\Omega_1 + \Omega_2 + O(L^3 h^3))$ begins

$$
\Omega_1 = h \sum_{a=1}^m n_a A_a, \qquad \Omega_2 = \frac{h^2}{2} \sum_{1 \le a < b \le m} K_{ab} [A_a, A_b],
$$

where $n_a = |\{t : x_t = a\}|$ is the letter count (determined solely by the abelianized histogram of $x$) and $K \in \mathbb{Z}^{m \times m}$ is the antisymmetric *order matrix* counting pairwise precedence inversions:

$$
K_{ab} = \#\{(s, t) : s < t, \, x_s = b, \, x_t = a\} - \#\{(s, t) : s < t, \, x_s = a, \, x_t = b\}$$

(or up to sign convention depending on left-to-right vs right-to-left product ordering). Crucially, $K_{ab}$ captures *all* generator-independent $O(h^2)$ dependence on sequence ordering and can be accumulated in a single streaming pass in $O(Lm)$ operations by `algebra.cross_similarity`. Under the null hypothesis of a uniform random permutation of fixed counts $(n_1, \dots, n_m)$, $\frac{1}{2}(K_{ab} + n_a n_b)$ is the classical Mann–Whitney $U$-statistic with exact mean $\frac{1}{2} n_a n_b$ and exact variance

$$
\operatorname{Var}(K_{ab}) = \frac{n_a n_b (n_a + n_b + 1)}{3},
$$

giving standardized $Z$-scores $Z_{ab} = K_{ab} / \sqrt{\operatorname{Var}(K_{ab})}$ to detect causal lead-lag structure in categorical event streams. Conversely, in operator splitting and quantum gate compilation, choosing a balanced aperiodic schedule with $K = 0$ cancels $\Omega_2$ identically: on $L = 4096$ gates, a Thue–Morse word achieves $K = 0$ and lowers Trotter error from $3.41 \times 10^{-4}$ (periodic `ABAB...`) to $1.12 \times 10^{-7}$, a $3034\times$ reduction at identical gate count.

---

## 5. Linearizing Lifts and Parameter Continuation (`resona.dynamics`)

### 5.1 Koopman operators, affine DMD, and exact Schur–Cohn stability

Koopman's (1931) observation replaces a finite-dimensional nonlinear dynamical system $x_{t+1} = F(x_t)$ on state space $\mathcal{X}$ with an infinite-dimensional *linear* composition operator $(\mathcal{K} g)(x) = g(F(x))$ on observables $g : \mathcal{X} \to \mathbb{C}$. Given a trajectory matrix $S = [x_0, \dots, x_{T-1}] \in \mathbb{C}^{n \times T}$, dynamic mode decomposition (`dynamics.koopman`) approximates $\mathcal{K}$ on linear observables by fitting a reduced propagator $M \in \mathbb{C}^{r \times r}$ between lagged matrices $X_0 = [x_0, \dots, x_{T-2}]$ and $X_1 = [x_1, \dots, x_{T-1}]$ in the rank-$r$ proper orthogonal (POD) basis $X_0 \approx U \operatorname{diag}(s_1, \dots, s_r) V^*$:

$$
M = U^* X_1 V \operatorname{diag}(\eta_1^{-1}, \dots, \eta_r^{-1}),
$$

with plain DMD setting $\eta_i = s_i$ and continuous-time rates given by $\mu_j = (\Delta t)^{-1} \log \lambda_j(M)$. Three structural refinements govern `dynamics.koopman`:

1. **Affine increment reduction (`affine=True`, default).** An autonomous system relaxing toward a non-zero equilibrium, $x_{t+1} = K x_t + c$, is affine rather than homogeneous linear. Fitting $X_1 \approx K X_0$ directly forces DMD to spend one rank dimension representing the constant offset $c$ as a spurious neutral mode near $\lambda = 1$ (for instance, reporting spectral radius $1.0093$ on a contraction of true radius $0.9550$). Differencing consecutive snapshots $\Delta x_t = x_{t+1} - x_t$ cancels $c$ identically, $\Delta x_{t+1} = K \Delta x_t$, rendering the recovered multipliers shift-invariant under $x_t \mapsto x_t + x_*$ and recovering the equilibrium via the resolvent $x_\infty = (I - K)^{-1} c$ ($500$-step forecast error $9.5 \times 10^{-6}$).
2. **Errors-in-variables shrinkage (`denoise='optshrink'` or `'gavish_donoho'`).** Observational noise on $X_0$ biases least-squares DMD multipliers toward the origin (attenuation bias). Replacing $s_i$ by shrunk singular values $\eta_i = w_i s_i$ corrects this bias on well-resolved spikes, while flooring inverse weights at $\max(w_i, 1/2)$ prevents modes near the BBP edge ($w_i \ll 1$) from being amplified into wild instabilities. Even with this floor, short noisy wide records ($n \gg T$) exhibit finite-sample over-selection and over-correction analyzed in [`FRONTIER.md`](FRONTIER.md).
3. **Self-certification and exact rational Schur–Cohn stability.** `KoopmanCertificate` verifies $U^* U = I_r$ and the weighted normal equations $(M \hat{Y}_0 - Y_1) \hat{Y}_0^* = 0$ ($\hat{Y}_0 = \operatorname{diag}(w) U^* X_0$, $Y_1 = U^* X_1$) in $O(knT)$ via Freivalds probes. Moreover, when $M$ is real of dimension $r \le 24$, floating-point eigenvalue rounding near $|\lambda| = 1$ is bypassed completely: entries of $M$ are converted to exact dyadic rationals (`fractions.Fraction`), the characteristic polynomial $p(z) = \det(zI - M)$ is computed over $\mathbb{Q}$ via Faddeev–LeVerrier traces, and the Schur–Cohn reciprocal transform $p_1(z) = p(0) p^*(z) - p_r \cdots$ decides $|\lambda_j(M)| < 1$ with zero rounding ambiguity (`schur_stable`).

### 5.2 Carleman linearization and commutator conserved quantities

Dual to Koopman's pull-back on observables is Carleman's (1932) push-forward on monomial state vectors. For a scalar polynomial ODE $\dot{x} = \sum_{k=0}^d c_k x^k$, differentiating $z_j(t) = x(t)^j$ ($j = 0, 1, \dots, K$) yields an infinite banded linear system $\dot{z}_j = j \sum_{k=0}^d c_k z_{j - 1 + k}$. Truncating at degree $K$ (`dynamics.carleman`) produces a $(K+1) \times (K+1)$ generator $M_K$ (including $z_0 \equiv 1$ so constant drift $c_0$ couples properly into $\dot{z}_1$). Because truncated equations drop modes $z_m$ with $m > K$, $e^{t M_K}$ diverges from the true nonlinear flow at macroscopically large $t$, but stepping $\Delta t$ with `exp(dt * M_K)` and re-lifting $(1, x, \dots, x^K)$ at each step yields an accurate high-order short-step integrator.

Over a prime finite field $\mathrm{GF}(p)$, by contrast, Fermat's little theorem $x^p = x$ closes the monomial hierarchy *without truncation error*: every Boolean or $p$-ary map $f : \mathrm{GF}(p)^n \to \mathrm{GF}(p)$ is an exact linear functional on the $p^n$-dimensional basis of reduced monomials $\prod_{i=1}^n x_i^{e_i}$ with $e_i \in \{0, \dots, p-1\}$ (`dynamics.carleman_generating_function`, corresponding to the algebraic normal form or Reed–Muller transform).

In Hamiltonian dynamics, conserved observables $O$ commute with the generator $H$, $[H, O] = 0$. Given a candidate operator basis $\{O_1, \dots, O_m\}$, `dynamics.conserved_quantities` solves the generalized Hermitian eigenproblem

$$
G c = \mu S c, \qquad G_{ab} = \operatorname{Tr}\bigl([H, O_a]^* [H, O_b]\bigr), \qquad S_{ab} = \operatorname{Tr}(O_a^* O_b),
$$

whose zero (or near-zero) eigenvalues $\mu_j \ge 0$ identify exact (or slow prethermal) conserved charges $\sum_a c_{aj} O_a$ within the span.

### 5.3 Modulus–phase reduced-order models past the Kolmogorov $n$-width barrier

Linear projection methods (POD, Galerkin, plain DMD) fail systematically on advection-dominated PDEs and solitary waves. A sharp profile $u(x, t) = u_0(x - ct)$ translated across a periodic domain has Kolmogorov $n$-width $d_n(\mathcal{M})$ decaying at best algebraically (or exponentially slowly up to the inverse pulse width), because translating a localized wave rotates every spatial Fourier coefficient $\hat{u}(k, t) = \hat{u}_0(k) e^{-ikct}$ at a distinct frequency $kc$.

`dynamics.reduced_order_model` resolves this transport barrier by passing to polar coordinates in spatial Fourier space (an instance of method-of-freezing / shadow-manifold reduction):

$$
A(k, t) = |\hat{u}(k, t)|, \qquad \Phi(k, t) = \operatorname{unwrap}_t \arg \hat{u}(k, t).
$$

For a pure rigid travelling wave $u_0(x - ct)$, $A(k, t) = |\hat{u}_0(k)|$ is stationary (*exact rank 1*) and $\Phi(k, t) = \phi_0(k) - k c t$ is affine in $t$ (*exact rank 2*). Truncating $A$ and $\Phi$ separately via low-rank SVDs (weighting $\Phi$ by $A$ so Fourier modes with negligible amplitude do not corrupt the phase subspace with random branch-cut noise) and reconstructing $\mathcal{F}^{-1}(A_r e^{i\Phi_r})$ compresses a travelling $\operatorname{sech}^2$ KdV soliton at rank $r = 2$ to $4.8 \times 10^{-15}$ in-sample and $9.7 \times 10^{-15}$ out-of-sample, where rank-2 POD incurs an $87\%$ error. Two mathematical conditions bound the method: temporal sampling must satisfy the phase-unwrapping Nyquist bound $|k_{\max} c \Delta t| < \pi$ across energetic wavenumbers, and on purely diffusive or chaotic mixing fields where dynamics already lives in a fixed low-rank Fourier span, linear POD (`dynamics.koopman`) is already optimal.

### 5.4 Biorthogonal perturbation theory and exceptional points

When $A(k) = A_0 + \sum_j k_j B_j$ is non-Hermitian, right eigenvectors $A v_i = \lambda_i v_i$ are non-orthogonal and must be paired with left eigenvectors $u_i^* A = \lambda_i u_i^*$ satisfying biorthogonality $u_i^* v_\ell = 0$ for $\lambda_i \ne \lambda_\ell$ (`dynamics.biorthogonal_eigs`, dense or banded shift-invert Arnoldi). Differentiating $u_i^*(A(k) - \lambda_i(k) I)v_i = 0$ gives the biorthogonal first-order sensitivity (`dynamics.response_kernel`, `dynamics.response_kernel_from_eigenbasis`, and inverse perturbation synthesis `dynamics.design_perturbation`):

$$
\frac{\partial \lambda_i}{\partial k_j} = \frac{u_i^* B_j v_i}{u_i^* v_i}.
$$

With unit normalization $\|u_i\|_2 = \|v_i\|_2 = 1$, the modulus $r_i = |u_i^* v_i| \in [0, 1]$ (`dynamics.phase_rigidity`) is the reciprocal of Wilkinson's eigenvalue condition number $\kappa(\lambda_i) = \|u_i\|_2 \|v_i\|_2 / |u_i^* v_i| = 1/r_i$: $r_i = 1$ for normal operators ($u_i = v_i$), while $r_i < 1$ quantifies eigenvector non-orthogonality.

At a non-Hermitian *exceptional point* (EP) of order $q \ge 2$, $q$ eigenvalues and their corresponding geometric eigenvectors coalesce simultaneously into a single defective Jordan block (unlike a Hermitian diabolic degeneracy, where an orthonormal basis persists). At the coalescence point, $u_i$ becomes orthogonal to $v_i$, driving $r_i = |u_i^* v_i| \to 0$ and causing $\partial \lambda_i / \partial k_j$ to diverge. By Lidskii (1966) and Vishik–Lyusternik Puiseux perturbation theory, for a generic perturbation of size $s = |k - k_{\text{EP}}|$ away from an order-$q$ EP:

$$
\lambda(k) - \lambda_{\text{EP}} = c_1 s^{1/q} + O(s^{2/q}), \qquad r_i(k) \asymp s^{1 - 1/q}, \qquad \kappa(\lambda_i(k)) \asymp s^{-(1 - 1/q)}.
$$

`dynamics.track_branches(..., hermitian=False)` continues complex eigen-branches along parameter paths via Hungarian bijective matching, and `dynamics.exceptional_point` locates EPs along a 1-D parameter scan by tracking the coalescing pair and refining the minimum of $|u_i^* v_i|$ via golden-section search.

### 5.5 Weighted Birkhoff ergodicity and checkpointed Duhamel adjoints

Two trajectory-level primitives in `resona.dynamics` handle Hamiltonian regularity classification and exact reverse-mode sensitivity without assembling Jacobians:

1. **Super-algebraic weighted Birkhoff averages (`dynamics.birkhoff_probe`).** Along a smooth quasi-periodic orbit on a torus with Diophantine frequency vector, the unweighted Cesàro average $T^{-1}\sum_{t=0}^{T-1} f(x_t)$ converges only at rate $O(T^{-1})$ due to endpoint boundary jumps. Weighting samples by the smooth $C^\infty$ bump $w(s) = \exp\bigl(-1/(s(1-s))\bigr)$ on $(0, 1)$ (Das, Saiki, Sander & Yorke 2017),

$$
\mathrm{WB}_T(f) = \frac{\sum_{t=0}^{T-1} w\bigl((t + \tfrac{1}{2})/T\bigr) f(x_t)}{\sum_{t=0}^{T-1} w\bigl((t + \tfrac{1}{2})/T\bigr)},
$$

drives truncation error down faster than *any* power $T^{-m}$ on smooth regular orbits while leaving chaotic trajectories bounded below by central-limit fluctuations $O(T^{-1/2})$. Comparing half-window weighted averages normalized by feature spread (`drift_rel`) separates `'periodic'` and `'quasi_periodic'` KAM tori ($\le \mathrm{rtol}_{\text{eff}}$) from `'chaotic'` orbits ($\ge \sqrt{\mathrm{rtol}_{\text{eff}}}$) in as few as $T \ge 256$ samples, extracting integer periods or bump-windowed golden-section rotation numbers automatically.

2. **Discrete Duhamel reverse-mode gradients with square-root checkpointing (`dynamics.duhamel_grad`).** For a parameterized $n$-step map $u_{k+1} = \Phi(u_k, \Delta t, \theta)$ ($\Delta t = t/n$) and terminal functional $L(\theta) = \operatorname{Re}\langle c, u_n(\theta) \rangle$, differentiating the discrete Duhamel telescoping identity $Z^n - Y^n = \sum_{k=0}^{n-1} Z^{n-1-k}(Z - Y)Y^k$ yields the exact reverse-mode recurrence $w_n = c$, $(w_k, g_k) = \mathrm{vjp}(u_k, \Delta t, \theta, w_{k+1})$, $\nabla_\theta L = \sum_{k=0}^{n-1} g_k$, free of finite-difference cancellation error. With `memory='checkpoint'`, only every $\lceil\sqrt{n}\rceil$-th forward state is retained ($\le 2\lceil\sqrt{n}\rceil + 1$ live vectors vs $n + 1$) and intermediate segments are replayed during the reverse pass; bit-for-bit equality at segment boundaries is enforced (`DemandViolated` if $\Phi$ is stochastic) so the returned gradient is bitwise identical to `memory='full'`. Setting `certify=True` checks $\langle \nabla_\theta L, r \rangle$ against a central difference along one random unit vector $r$, while `richardson_levels >= 1` extrapolates discrete sensitivities across $n, 2n, 4n, \dots$ to the continuous-time adjoint.

---

## 6. Asymptotic Defects and Non-Normality (`resona.defect`)

### 6.1 Discretization defects, Richardson extrapolation, and dispersion spectroscopy

Standard numerical workflows treat the difference between coarse-grid and fine-grid approximations solely as a scalar error gauge to be discarded. Suppose a step-$n$ approximation $P_n$ to a continuum limit $P_*$ admits an asymptotic expansion $P_n = P_* + c_1 n^{-p} + c_2 n^{-p'} + \dots$ ($0 < p < p'$). Forming the dyadic discretization defect $D_n = P_n - P_{2n}$ (`defect.discretization_defect`) isolates the leading asymptotic term:

$$
D_n = c_1 (1 - 2^{-p}) n^{-p} + O(n^{-p'}), \qquad \hat{p} = \log_2 \frac{\|D_n\|}{\|D_{2n}\|} = p + O(n^{-(p' - p)}),
$$

allowing `defect.richardson_extrapolate` to cancel $c_1 n^{-p}$ via $P_n^{\text{Rich}} = (2^p P_{2n} - P_n)/(2^p - 1)$ and `defect.richardson_limit` to execute the full Neville–Romberg extrapolation tableau across a geometric mesh ladder (for linear fixed-point iterations $x_{k+1} = J x_k + b$, `defect.convergence_order_jumps` exploits the exact propagation identity $D_{2n} = J^n(I + J^n) D_n$).

Beyond convergence acceleration, $D_n$ is a direct spectroscopic probe of the underlying differential generator. Consider $n$ steps of backward Euler $(I + \frac{t}{n} A)^{-n} u_0$ approximating the semigroup $e^{-tA} u_0$ of $\partial_t u = -Au$. Expanding $(I + \frac{t}{n} A)^{-n} = \exp\bigl(-n \log(I + \frac{t}{n} A)\bigr) = \exp\bigl(-tA + \frac{t^2}{2n} A^2 + O(n^{-2})\bigr)$ gives

$$
P_n - P_{2n} = \frac{t^2}{4n} A^2 e^{-tA} u_0 + O(n^{-2}).
$$

Rescaling by $4n/t^2$ (`defect.generator_symbol`) extracts $A^2 e^{-tA} u_0$ directly from black-box solver snapshots (`defect.band_barycentres` and `defect.spectral_mismatch` read multi-band centers and operator discrepancies similarly). On translation-invariant PDEs, taking spatial Fourier transforms $\hat{P}_n(k)$ and dividing modewise by the fine-grid state preserves complex phase (`defect.dispersion_phase`):

$$
\frac{\hat{P}_n(k) - \hat{P}_{2n}(k)}{\hat{P}_{2n}(k)} = \frac{t^2}{4n} \lambda(k)^2 + O(n^{-2}),
$$

recovering the full complex dispersion relation $\lambda(k) = \gamma(k) + i\omega(k)$ (both dissipative damping and signed dispersive phase velocity; measured to $3.6 \times 10^{-6}$ relative error across wavenumbers $|k| = 1, \dots, 8$ on advection–diffusion).

When a general one-step propagator $S(\Delta t)$ of nominal order $p$ is run at $n$, $2n$, and $4n$ steps to time $t$, `defect.semigroup_certificate` turns the three-grid defects $d_1 = \|U_n - U_{2n}\|$ and $d_2 = \|U_{2n} - U_{4n}\|$ into an a posteriori Lax-Richtmyer certificate (`SemigroupCertificate`). Self-convergence $|p_{\text{obs}} - p| \le \mathrm{rtol} \cdot p$ ($p_{\text{obs}} = \log_2(d_1 / d_2)$) with $d_1 \le \frac{1}{2}\|U_{4n}\|$ justifies the Richardson error bound $E_{\text{est}} = \max\bigl(\text{safety} \cdot d_2 / (2^p - 1), \, 64 u \sqrt{4n}\|U_{4n}\|\bigr)$ relative to the stepper's own continuum limit, flagging coarse runs as `'pre_asymptotic'` and blow-ups as `'unstable'`. Crucially, self-convergence alone cannot catch a bug that converges smoothly at order $p$ to the *wrong* PDE: when `generator=L` is supplied, `semigroup_certificate` also extrapolates the infinitesimal generator residual $r(h) = (S(h)u_0 - u_0)/h - L u_0$ across $h \in \{t/4n, t/8n, t/16n\}$ to $h \to 0$ via a two-order Neville tableau, reporting `'inconsistent'` whenever $\|r(0)\| / \|L u_0\|$ exceeds both rounding noise and three times its own extrapolation uncertainty.

### 6.2 Pseudospectra, transient growth, and GMRES bounds

When $A$ is far from normal ($A A^* \ne A^* A$), eigenvalues govern only asymptotic $t \to \infty$ decay and fail dramatically to describe finite-time dynamics $\|e^{tA}\|_2$, matrix powers $\|A^k\|_2$, or Krylov solver convergence. Following Trefethen & Embree (2005), for any $\varepsilon > 0$ the $\varepsilon$-pseudospectrum $\Lambda_\varepsilon(A) \subset \mathbb{C}$ is defined by three equivalent conditions:

$$
\Lambda_\varepsilon(A) = \bigl\{ z \in \mathbb{C} : \|(zI - A)^{-1}\|_2 > \varepsilon^{-1} \bigr\} = \bigl\{ z \in \mathbb{C} : \sigma_{\min}(A - zI) < \varepsilon \bigr\} = \bigcup_{\|E\|_2 < \varepsilon} \operatorname{spec}(A + E),
$$

with convention $\|(zI - A)^{-1}\|_2 = \infty$ for $z \in \operatorname{spec}(A)$. When $A$ is normal, $\|(zI - A)^{-1}\|_2 = \operatorname{dist}(z, \operatorname{spec}(A))^{-1}$ and $\Lambda_\varepsilon(A)$ is merely the $\varepsilon$-neighborhood of the eigenvalues. When $A$ is non-normal, $\Lambda_\varepsilon(A)$ can bulge far beyond $\operatorname{spec}(A)$: around a Jordan block of size $q$ at $\lambda_0$, $\|(zI - A)^{-1}\|_2 \sim |z - \lambda_0|^{-q}$, so $\Lambda_\varepsilon(A)$ has radius $\varepsilon^{1/q}$.

Pseudospectral geometry directly controls two central phenomena of numerical analysis:

1. **Transient energy growth (Kreiss Matrix Theorem).** Even if $\operatorname{Re} \lambda_i(A) < 0$ for all $i$ (continuous time) or $\rho(A) < 1$ (discrete time), protrusion of $\Lambda_\varepsilon(A)$ across the stability boundary forces transient amplification. Let $\alpha_\varepsilon(A) = \sup\{\operatorname{Re} z : z \in \Lambda_\varepsilon(A)\}$ be the $\varepsilon$-pseudospectral abscissa and $\mathcal{K}_c(A) = \sup_{\varepsilon > 0} \alpha_\varepsilon(A) / \varepsilon = \sup_{\operatorname{Re} z > 0} (\operatorname{Re} z) \|(zI - A)^{-1}\|_2$ the continuous Kreiss constant (respectively $\mathcal{K}_d(A) = \sup_{|z| > 1} (|z| - 1)\|(zI - A)^{-1}\|_2$ in discrete time). The Kreiss theorem guarantees

$$
\mathcal{K}_c(A) \le \sup_{t \ge 0} \|e^{tA}\|_2 \le e N \mathcal{K}_c(A), \qquad \mathcal{K}_d(A) \le \sup_{k \ge 0} \|A^k\|_2 \le e N \mathcal{K}_d(A).
$$

2. **Superlinear vs stagnant GMRES convergence.** At step $k$, GMRES minimizes $\|p(A) r_0\|_2$ over polynomials $p \in \mathcal{P}_k$ with $p(0) = 1$. Integrating Cauchy's integral formula $p(A) = (2\pi i)^{-1} \int_\Gamma p(z)(zI - A)^{-1} dz$ around the boundary $\Gamma_\varepsilon = \partial \Lambda_\varepsilon(A)$ of arc length $L(\Gamma_\varepsilon)$ yields

$$
\frac{\|r_k\|_2}{\|r_0\|_2} = \min_{\substack{p \in \mathcal{P}_k \\ p(0) = 1}} \|p(A) \hat{r}_0\|_2 \le \frac{L(\Gamma_\varepsilon)}{2\pi \varepsilon} \min_{\substack{p \in \mathcal{P}_k \\ p(0) = 1}} \max_{z \in \Lambda_\varepsilon(A)} |p(z)|,
$$

explaining why GMRES stagnates whenever $\Lambda_\varepsilon(A)$ surrounds or approaches the origin, even when all eigenvalues of $A$ are well-separated from zero.

In `resona.defect`, `defect.smallest_singular_value` computes $\sigma_{\min}(A - zI)$ densely or matrix-free via thick-restart Lanczos on $(A - zI)^*(A - zI)$ (accepting rectangular operators with `rmatvec`); `defect.pseudospectrum` maps $\sigma_{\min}$ across complex grids; `defect.pseudospectral_radius` bisects $\log r$ along rays from $\lambda_0$ to measure local defect order $q \approx \ln \varepsilon / \ln r$; and `defect.normality_defect` estimates Henrici's global departure $\|A A^* - A^* A\|_F^2$ matrix-free via block Hutchinson probes. Finally, for Hermitian parameter families $H(k)$, `defect.hard_points` locates avoided crossings and quantum phase boundaries without diagonalization by maximizing the Lorentzian-smoothed fidelity susceptibility $\Phi_\eta(k) = (\eta/\pi)^2 \operatorname{Tr}[B R_\eta(k) B R_\eta(k)]$, $R_\eta(k) = ((H(k) - EI)^2 + \eta^2 I)^{-1}$, via warm-started conjugate gradients.

---

## 7. Certified Root Isolation and Nonsmooth Space Dilation (`resona.solve`)

### 7.1 Exact Yun factorization with Sturm and Krawczyk root certificates

Floating-point companion-matrix or Aberth–Ehrlich polynomial solvers lose catastrophic precision at multiple or tightly clustered roots: at a root of multiplicity $m$, condition number scales as $u^{-1 + 1/m}$, reducing binary64 accuracy on $(x - 1/3)^{12}$ to roughly one significant digit, while classical Wilkinson polynomials $W_n(x) = \prod_{k=1}^n (x - k)$ overflow fixed-width 64-bit integers and exhibit extreme coefficient sensitivity ($W_{34}$ has coefficients exceeding $2^{127}$).

`solve.polynomial_roots_exact` (together with `solve.exact_polynomial`) converts inputs (Python `int`, `fractions.Fraction`, exact binary64 floating-point values, or Gaussian rationals) into exact arbitrary-precision integers $\mathbb{Z}[x]$ or $\mathbb{Z}[i][x]$ and executes a three-stage certified symbolic-numeric pipeline:

1. **Exact square-free decomposition (Yun 1976).** Using subresultant polynomial remainder sequences to compute $g_0 = \gcd(p, p')$ over $\mathbb{Z}[x]$ (or $\mathbb{Z}[i][x]$) without rational coefficient swell, Yun's iterative division constructs pairwise coprime, *strictly square-free* factors $q_1, \dots, q_M$ such that

$$
p(x) = c \prod_{j=1}^M q_j(x)^j.
$$

Root multiplicities are thus decided *algebraically with zero tolerance* prior to any floating-point approximation; every subsequent numerical step acts exclusively on simple roots ($q_j'(\zeta) \ne 0$).
2. **Real root isolation (Sturm) and interval certification (Krawczyk).** For real polynomials, exact integer Sturm sequences $s_0 = q_j, \, s_1 = q_j', \, s_{k+1} = -\operatorname{rem}(s_{k-1}, s_k)$ count exact sign variations $V(a) - V(b)$ across dyadic bisection intervals until every real root of $q_j$ sits in a strictly disjoint rational isolating interval. To refine to `target_digits` while accounting for tight simple-root clusters (such as Wilkinson roots or perturbed EPs), float64 approximations are grouped by Mirkin additive clustering of overlapping a posteriori discs verified by Pellet's Rouché test to determine maximum cluster size $q_{\text{cl}}$, and working precision is raised to $\text{dps} = q_{\text{cl}} \cdot \text{target\_digits} + 15$ decimal digits. Each candidate interval $I = [a, b]$ with midpoint $m = \frac{1}{2}(a + b)$ and preconditioner $Y \approx q_j'(m)^{-1}$ is certified via Krawczyk's (1969) interval Newton operator using a centered Taylor enclosure of $q_j'(I)$:

$$
K(I) = m - Y q_j(m) + \bigl(1 - Y q_j'(I)\bigr)(I - m).
$$

By Brouwer's fixed-point theorem and mean-value contraction, $K(I) \subset \operatorname{int}(I)$ *proves* both existence and uniqueness of a simple root $\zeta \in K(I) \subset I$, rounded outward to binary64 floats at relative width $\le 10^{-\text{dps}}$.
3. **Complex root certification (Gerschgorin–Weierstrass discs).** For non-real roots (refined via extended-precision Aberth–Ehrlich with power-of-two scale normalization, requiring `mpmath`), given distinct approximations $z_1, \dots, z_d$ of a monic degree-$d$ square-free factor $q_j$, Weierstrass's a posteriori discs $D_i = \{z \in \mathbb{C} : |z - z_i| \le r_i\}$ with exact rational radii $r_i \ge d \, |q_j(z_i)| / \prod_{\ell \ne i} |z_i - z_\ell|$ are evaluated in exact arithmetic: whenever $D_1, \dots, D_d$ are pairwise disjoint, Rouché's theorem guarantees that each $D_i$ contains *exactly one* root of $q_j$.

`RootsResult.certifies(claimed, multiplicity)` audits any externally claimed root list against these disjoint certified enclosures, certifying $44/44$ multiple-root and clustered benchmarks including $(x - 1/3)^{12}$, $(x - 1000)^{12}$, $(x^2 + 1)^6$, $W_{30}$, and $W_{34}$.

### 7.2 Polar-basis limited-memory space dilation and Demyanov–Rubinov quasidifferentials

Minimizing a nonsmooth Lipschitz objective $f : \mathbb{R}^d \to \mathbb{R}$ with sharp creases and high conditioning $\kappa \gg 1$ (such as piecewise-smooth maximum functions $f(x) = \max_{1 \le i \le r} \phi_i(x)$) defeats both smooth quasi-Newton methods (BFGS Hessians blow up across gradient discontinuities) and plain subgradient descent (which zigzags across narrow ravines). Shor's (1985) *space-dilation $r$-algorithm* maintains an invertible linear transformation $B_k \in \mathbb{R}^{d \times d}$ of ambient space: given current subgradient $g_k \in \partial f(x_k)$, it transforms $\tilde{g}_k = B_k^T g_k$, steps $x_{k+1} = x_k - h_k B_k \tilde{g}_k / \|\tilde{g}_k\|_2$, evaluates $g_{k+1}$, and dilates space along the normalized subgradient difference $\xi_k = B_k^T (g_{k+1} - g_k) / \|B_k^T (g_{k+1} - g_k)\|_2$:

$$
B_{k+1} = B_k R_\beta(\xi_k), \qquad R_\beta(\xi) = I_d + (\beta - 1) \xi \xi^T, \qquad \beta = \frac{1}{\alpha} \in (0, 1) \quad (\alpha > 1, \text{ default } 2).
$$

Contracting by $\beta < 1$ along subgradient jumps rapidly flattens cross-ravine walls and aligns steps along the ravine floor, but storing dense $B_k$ requires $O(d^2)$ memory and $O(d^2)$ work per iteration.

`solve.nonsmooth_ravine` reduces memory and per-step cost to $O(m d)$ (`memory_rank` $m = 32$ by default) via a *polar-basis limited-memory representation* (`SpectralAmbientMetric`, or spectral ambient limited-memory Shor). Observe that the trajectory $\{x_k\}$ depends on $B_k$ *exclusively* through the positive-definite metric tensor $H_k = B_k B_k^T$: replacing $B_k$ by $B_k V$ for any orthogonal $V \in \mathrm{O}(d)$ leaves $B_k \tilde{g}_k = H_k g_k$, $\|\tilde{g}_k\|_2 = \sqrt{g_k^T H_k g_k}$, and $H_{k+1} = B_k (I + (\beta^2 - 1)\xi_k \xi_k^T) B_k^T$ completely invariant! Every right-orthogonal equivalence class contains a unique symmetric positive-definite polar representative, which on an $m$-dimensional dilated subspace takes the low-rank ambient form:

$$
B_k = I_d + Q_k (\Sigma_k - I_p) Q_k^T, \qquad Q_k \in \mathbb{R}^{d \times p}, \quad Q_k^T Q_k = I_p, \quad \Sigma_k = \operatorname{diag}(s_1, \dots, s_p) \subset (0, 1], \quad p \le m.
$$

At each update, $\xi_k$ is orthogonalized against $Q_k$ via two-pass classical Gram–Schmidt (`_core.cgs2`; single-pass CGS loses orthogonality when $\xi_k$ lies within $10^{-9}$ of $\operatorname{span}(Q_k)$ and causes metric drift from dense Shor), extending $Q_k$ to $Q_{\text{ext}} \in \mathbb{R}^{d \times (p+1)}$. On $\operatorname{span}(Q_{\text{ext}})$, the exact product $B_k R_\beta(\xi_k)$ restricts to a tiny $(p+1) \times (p+1)$ matrix $M = \operatorname{diag}(s_1, \dots, s_p, 1)(I_{p+1} + (\beta - 1) u u^T)$. Computing the $(p+1) \times (p+1)$ SVD $M = U_{\text{small}} \operatorname{diag}(\tilde{s}) W_{\text{small}}^T$ in $O(m^3)$ time and *discarding the right orthogonal factor $W_{\text{small}}^T$* yields the exact symmetric gauge update! When $p + 1 > m$, the singular value closest to $1$ (the least-dilated, most nearly isotropic direction) is released, and storing root singular values $s_i$ rather than $s_i^2$ preserves full binary64 mantissa down to $s_i \approx 10^{-300}$. Coupled with adaptive `'ralgb5'` / `'cos'` step rules, gap-relative stagnation checks, and a Shiryaev–Roberts stall restart, `solve.nonsmooth_ravine` solves Eremin's max-type benchmark ($\kappa = 10^5$, $25$ pieces, $d = 2000$) to $f - f_* \approx 2.5 \times 10^{-10}$ in roughly $1\text{ s}$ with default settings.

On nonconvex nonsmooth functions, however, $0 \in \partial_{\text{Clarke}} f(x)$ does *not* imply local optimality: for $f(x) = |u_1^T x| - |u_2^T x| + \frac{1}{2}\|x\|_2^2$, the origin is a Clarke stationary saddle ($0 \in \partial_{\text{Clarke}} f(0)$) even though $f(t u_2) = -|t| + \frac{1}{2}t^2 < 0$ descends at linear rate $-1$ along $\pm u_2$. For difference-of-convex (DC) and quasidifferentiable functions, Demyanov & Rubinov (1995) decompose the directional derivative $f'(x; d) = \max_{v \in \underline{\partial} f(x)} \langle v, d \rangle + \min_{w \in \overline{\partial} f(x)} \langle w, d \rangle$ into a *quasidifferential* pair $(\underline{\partial} f(x), \overline{\partial} f(x))$ of compact convex sets (for $f = \varphi - \psi$ with $\varphi, \psi$ convex, $\underline{\partial} f = \partial \varphi$ and $\overline{\partial} f = -\partial \psi$). The exact necessary condition for a local minimum at $x$ is the Minkowski set inclusion:

$$
-\overline{\partial} f(x) \subseteq \underline{\partial} f(x).
$$

When `verify_quasidiff=True`, `solve.nonsmooth_ravine` checks this inclusion (via convex-hull or zonotope separation when DC kink generators are supplied, or via multi-scale directional difference quotients when only a standard subgradient oracle is given). Whenever a point $x_*$ violates $-\overline{\partial} f(x_*) \subseteq \underline{\partial} f(x_*)$, the separating hyperplane furnishes an explicit steepest Dini descent witness $w_*$ with $f'(x_*; w_*) < 0$; the solver steps off the false Clarke saddle via dyadic line search and resumes space dilation to reach a true local minimum (`converged` is asserted only upon unrefuted subgradient vanishing or `ftol`, never upon stagnation).

### 7.3 Krylov solvers, safeguarded Rayleigh polishing, and extraction-cost scaling

`solve.minres` (Paige–Saunders symmetric indefinite solver checking true residuals at the rounding floor), `solve.gmres`, `solve.block_cg`, `solve.eigsh` (thick-restart Lanczos with deflated multiplicity recovery), and `solve.shift_invert_eigs` provide zero-SciPy, scale-covariant matrix-free linear and eigen solvers running across NumPy and GPU array namespaces. To polish a single approximate shift $\sigma$ to machine precision, `solve.rayleigh_polish` runs safeguarded Rayleigh quotient iteration: for Hermitian $A$, the Rayleigh quotient $\mu(x) = x^* A x / (x^* x)$ has stationary error $|\mu(x) - \lambda_i| = O(\|x - v_i\|_2^2)$, yielding cubic convergence once inside the target basin, while fixing the shift on initial steps, rejecting steps that double the residual, and warning if the converged pair lands farther from $\sigma$ than the certified residual bound $\|(A - \sigma I) \hat{v}\|_2$ permits.

Finally, `solve.lift_rank`, `solve.is_extractable`, `solve.extraction_cost`, `solve.fit_cost_law`, and `solve.spectral_complexity` instrument the cross-cutting working hypothesis studied in [`theory/extraction_law.py`](theory/extraction_law.py), [`theory/hardness_exponents.py`](theory/hardness_exponents.py), [`theory/catastrophe_hardness.py`](theory/catastrophe_hardness.py), and [`theory/manifold_extraction.py`](theory/manifold_extraction.py): evaluating a resolvent functional near a point $z$ scales with distance to the *non-removable* singular locus $\Sigma_*$ according to

$$
\operatorname{Cost}(\varepsilon, z) \sim \varepsilon^{-a} \, \operatorname{dist}(z, \Sigma_*)^{-b},
$$

where isolated poles are deflated by Krylov polynomials ($b \approx 0$), Hermitian continuum square-root edges exhibit $b \approx 1/2$ in Lanczos iteration count ($0.434$ measured), and non-Hermitian order-$q$ exceptional points (Arnold $A_q$ discriminant strata) enforce algorithm-independent Wilkinson conditioning exponents $b_q = 1 - 1/q$ ($1/2, 2/3, 3/4, 4/5$ for fold, cusp, swallowtail, and butterfly). Whether an apparent singularity or sequence barrier is removable by a finite coordinate lift is probed empirically by checking whether the Hankel participation ratio (`solve.lift_rank`) saturates with window length or grows extensively; the scope and sharp limitations of both principles are documented in [`FRONTIER.md`](FRONTIER.md).

---

## 8. Standalone Verification Scripts (`theory/`)

Every script in [`theory/`](theory/) is self-contained, prints its numerical comparison against analytical or dense ground truth, and exits with code `0`.

| Script | Mathematical identity or phenomenon verified |
|---|---|
| [`theory/free_prob_bridge.py`](theory/free_prob_bridge.py) | Speicher moment-to-cumulant inversion $M(z) = C(zM(z))$; cumulant additivity for Haar-rotated pairs vs failure on aligned eigenbases |
| [`theory/free_clt.py`](theory/free_clt.py) | Free central limit theorem ($\kappa_4 \cdot K \approx -1$ decay to Wigner semicircle) and free multiplicative moment closure |
| [`theory/freeness_criterion.py`](theory/freeness_criterion.py) | Vanishing of alternating centered trace moments $\tau(\mathring{A}\mathring{B}\cdots)$ for Haar-free vs commuting pairs |
| [`theory/operator_valued.py`](theory/operator_valued.py) | Operator-valued matrix Dyson equation vs scalar Pastur subordination on block-heterogeneous 1-D chains ($4.7\times$ lower RMS error) |
| [`theory/burgers_shock.py`](theory/burgers_shock.py) | Exact gap closing at $t_c = 1$ for $\frac{1}{2}(\delta_{-1} + \delta_{+1})$ under complex inviscid Burgers semicircular flow |
| [`theory/shock_is_linear.py`](theory/shock_is_linear.py) | Exact linearity $R_{\mu_t}(w) = R_{\mu_0}(w) + tw$ in Voiculescu $R$-coordinates across shock formation |
| [`theory/subordination_chaos.py`](theory/subordination_chaos.py) | Contraction Jacobian $|T_z'(g_*)| \to 1$ and iteration divergence of Pastur subordination at spectral edges |
| [`theory/critical_window.py`](theory/critical_window.py) | Non-universal scaling width $d(\varepsilon) \propto (\sigma^2)^\alpha$ of the near-critical subordination window |
| [`theory/extraction_law.py`](theory/extraction_law.py) | Distance-independence ($b \approx 0$) of MINRES near an isolated pole vs critical slowing near band edges and parameter discriminants |
| [`theory/hardness_exponents.py`](theory/hardness_exponents.py) | Wilkinson conditioning exponents $b_q = 1 - 1/q$ ($q = 2 \dots 5$) at exceptional points and $g^{-0.434}$ Lanczos scaling at continuum edges |
| [`theory/catastrophe_hardness.py`](theory/catastrophe_hardness.py) | Arnold $A$-series conditioning ladder ($1/2, 2/3, 3/4, 4/5$) and stratum jump ($1/2 \to 2/3$) on the cuspoid discriminant $4a^3 + 27b^2 = 0$ |
| [`theory/monodromy_galois.py`](theory/monodromy_galois.py) | Local $q$-cycle Riemann-sheet monodromy around $A_q$ strata and global Galois solvability ($C_5$ vs $S_5$ quintics) |
| [`theory/manifold_extraction.py`](theory/manifold_extraction.py) | Coordinate extraction through an exceptional point ($u = \lambda^2$) and Hankel lift-rank saturation vs growth ($3^x \bmod N$) |
| [`theory/zeta_saturation.py`](theory/zeta_saturation.py) | Berry number-variance saturation $L_{\text{sat}} \approx \ln(t/2\pi)$ of Riemann zeta zeros across $18$ decades of height |
| [`theory/sff_typicality.py`](theory/sff_typicality.py) | Filtered-typicality estimator of the spectral form factor $K(t)$ and its $p \gtrsim D/K(t)$ statistical variance barrier |

```bash
python3 theory/free_prob_bridge.py   # run any verification script from the repository root
```

---

## References

- O. Ajanki, L. Erdős, and T. Krüger, "Singularities of solutions to quadratic vector equations on the complex upper half-plane," *Commun. Pure Appl. Math.* **70**, 1672–1705 (2017).
- V. I. Arnold, S. M. Gusein-Zade, and A. N. Varchenko, *Singularities of Differentiable Maps*, Vol. 1, Birkhäuser (1985).
- J. Baik, G. Ben Arous, and S. Péché, "Phase transition of the largest eigenvalue for nonnull complex sample covariance matrices," *Ann. Probab.* **33**, 1643–1697 (2005).
- A. V. Balakrishnan, "Fractional powers of closed operators and the semigroups generated by them," *Pacific J. Math.* **10**, 419–437 (1960).
- F. Benaych-Georges and R. R. Nadakuditi, "The singular values and vectors of low rank perturbations of large rectangular random matrices," *J. Multivariate Anal.* **111**, 120–135 (2012).
- P. Biane, "On the free convolution with a semi-circular distribution," *Indiana Univ. Math. J.* **46**, 705–732 (1997).
- L. G. Brown, "Lidskii's theorem in the type II case," in *Geometric Methods in Operator Algebras*, Pitman Res. Notes Math. Ser. **123**, 1–35, Longman (1986).
- J. Bun, J.-P. Bouchaud, and M. Potters, "Cleaning large correlation matrices: tools from random matrix theory," *Phys. Rep.* **666**, 1–109 (2017).
- J.-F. Cardoso and A. Souloumiac, "Jacobi angles for simultaneous diagonalization," *SIAM J. Matrix Anal. Appl.* **17**, 161–164 (1996).
- T. Carleman, "Application de la théorie des équations intégrales linéaires aux systèmes d'équations différentielles non linéaires," *Acta Math.* **59**, 63–87 (1932).
- R. D. Cook and S. Weisberg, "Comment on 'Sliced inverse regression for dimension reduction' by K.-C. Li," *J. Amer. Statist. Assoc.* **86**, 328–332 (1991).
- S. Das, Y. Saiki, E. Sander, and J. A. Yorke, "Quantitative quasiperiodicity," *Nonlinearity* **30**, 4111–4140 (2017).
- V. F. Demyanov and A. M. Rubinov, *Constructive Nonsmooth Analysis*, Peter Lang (1995).
- I. Dumitriu and A. Edelman, "Matrix models for beta ensembles," *J. Math. Phys.* **43**, 5830–5847 (2002).
- R. Freivalds, "Probabilistic machines can use less running time," *Information Processing 77*, 839–842, North-Holland (1977).
- M. Gavish and D. L. Donoho, "The optimal hard threshold for singular values is $4/\sqrt{3}$," *Trans. Inf. Theory* **60**, 5040–5053 (2014); "Optimal shrinkage of singular values," *Trans. Inf. Theory* **63**, 2137–2152 (2017).
- G. H. Golub and G. Meurant, *Matrices, Moments and Quadrature with Applications*, Princeton University Press (2009).
- U. Haagerup and F. Larsen, "Brown's spectral distribution measure for $R$-diagonal elements in finite von Neumann algebras," *J. Funct. Anal.* **176**, 331–367 (2000).
- N. J. Higham, *Functions of Matrices: Theory and Computation*, SIAM (2008).
- B. O. Koopman, "Hamiltonian systems and transformation in Hilbert space," *Proc. Natl. Acad. Sci. USA* **17**, 315–318 (1931).
- R. Krawczyk, "Newton-Algorithmen zur Bestimmung von Nullstellen mit Fehlerschranken," *Computing* **4**, 187–201 (1969).
- C. Lanczos, "An iteration method for the solution of the eigenvalue problem of linear differential and integral operators," *J. Res. Natl. Bur. Stand.* **45**, 255–282 (1950).
- O. Ledoit and S. Péché, "Eigenvectors of some large sample covariance matrix ensembles," *Probab. Theory Relat. Fields* **151**, 233–264 (2011).
- V. B. Lidskii, "Perturbation theory of non-conjugate operators," *Comput. Math. Math. Phys.* **6**, 1–12 (1966).
- V. A. Marchenko and L. A. Pastur, "Distribution of eigenvalues for some sets of random matrices," *Math. Sb.* **72**, 507–536 (1967).
- R. R. Nadakuditi, "OptShrink: an algorithm for improved low-rank signal matrix denoising by optimal, data-driven singular value shrinkage," *Trans. Inf. Theory* **60**, 3002–3018 (2014).
- C. C. Paige, "Accuracy and effectiveness of the Lanczos algorithm for the symmetric eigenproblem," *Linear Algebra Appl.* **34**, 235–258 (1980).
- Y. Saad, *Numerical Methods for Large Eigenvalue Problems*, 2nd ed., SIAM (2011).
- N. Z. Shor, *Minimization Methods for Non-Differentiable Functions*, Springer (1985).
- R. Speicher, "Multiplicative functions on the lattice of non-crossing partitions and free convolution," *Math. Ann.* **298**, 611–628 (1994).
- H. Tal-Ezer and R. Kosloff, "An accurate and efficient scheme for propagating the time dependent Schrödinger equation," *J. Chem. Phys.* **81**, 3967–3971 (1984).
- L. N. Trefethen and M. Embree, *Spectra and Pseudospectra: The Behavior of Nonnormal Matrices and Operators*, Princeton University Press (2005).
- S. Ubaru, J. Chen, and Y. Saad, "Fast estimation of $\operatorname{tr}(f(A))$ via stochastic Lanczos quadrature," *SIAM J. Matrix Anal. Appl.* **38**, 1075–1099 (2017).
- D. Voiculescu, "Addition of certain non-commuting random variables," *J. Funct. Anal.* **66**, 323–346 (1986); "Multiplication of certain non-commuting random variables," *J. Operator Theory* **18**, 223–235 (1987).
- D. Y. Y. Yun, "On square-free decomposition algorithms," *Proc. ACM Symposium on Symbolic and Algebraic Computation*, 26–35 (1976).
