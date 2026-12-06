"""
quantum/entanglement_transition.py
==============================================================================
The measurement-induced entanglement transition, with entropy as a GF(2) rank.

The phenomenon.  A quantum circuit interleaves entangling two-qubit gates with
single-qubit measurements at rate p.  The gates spread correlations and the
measurements remove them.  The steady state depends on p:
    p < p_c :  volume law, half-chain entanglement entropy S grows like L;
    p > p_c :  area law, S stays bounded as L grows.
This is a dynamical phase transition of quantum circuits; for random Clifford
brickwork circuits in one dimension the literature value is p_c of about 0.16.

Why it can be simulated exactly.  The circuit uses only Clifford gates and Z
measurements.  By the Gottesman-Knill theorem such circuits are linear algebra
over GF(2): the state is a stabilizer tableau (L generators x 2L bits), each
gate is a row or column operation and each measurement a pivot.  No 2^L
amplitudes are stored, so hundreds of qubits fit on a laptop.  The entanglement
entropy of a stabilizer state is a rank:

      S_A  =  rank_GF(2)( tableau restricted to the columns of region A )  -  |A|.

Connection to resona.  This is the same quantity as resona's effective rank
(the number of independent modes), computed over GF(2) instead of the reals.
The transition is a change from extensive rank (volume law) to bounded rank
(area law).  The script uses only numpy.

Scope.  Clifford circuits are a classically simulable corner of quantum
computing (see dequantize.py).  A volume-law state produced by a universal gate
set has no such GF(2) description.  The tableau update ignores signs, which do
not affect the entropy.

Run:  python3 examples/quantum/entanglement_transition.py
"""
import numpy as np

rng = np.random.default_rng(0)


def gf2_rank(M):
    """Rank of a 0/1 matrix over GF(2) by XOR elimination (the entropy counter)."""
    M = M.copy().astype(np.uint8); rows, cols = M.shape; r = 0
    for c in range(cols):
        piv = np.flatnonzero(M[r:, c])
        if piv.size == 0:
            continue
        p = r + piv[0]; M[[r, p]] = M[[p, r]]
        mask = M[:, c].astype(bool); mask[r] = False
        M[mask] ^= M[r]; r += 1
        if r == rows:
            break
    return r


class Stab:
    """Stabilizer tableau over GF(2): L generators x 2L bits (x|z).  Signs are ignored."""
    def __init__(self, L):
        self.L = L
        self.T = np.zeros((L, 2 * L), dtype=np.uint8)
        for q in range(L):
            self.T[q, L + q] = 1                          # |0...0>: stabilizers Z_q

    def H(self, q):                                       # Hadamard: swap x/z columns
        self.T[:, [q, self.L + q]] = self.T[:, [self.L + q, q]]

    def S(self, q):                                       # phase gate
        self.T[:, self.L + q] ^= self.T[:, q]

    def CNOT(self, c, t):                                 # the only two-qubit gate
        self.T[:, t] ^= self.T[:, c]
        self.T[:, self.L + c] ^= self.T[:, self.L + t]

    def rand1q(self, q):
        if rng.random() < 0.5: self.H(q)
        if rng.random() < 0.5: self.S(q)
        if rng.random() < 0.5: self.H(q)

    def two_q(self, a, b):
        self.rand1q(a); self.rand1q(b); self.CNOT(a, b); self.rand1q(a); self.rand1q(b)

    def measure_Z(self, q):                               # removes entanglement
        anti = np.flatnonzero(self.T[:, q])               # generators anticommuting with Z_q
        if anti.size == 0:
            return
        piv, rest = anti[0], anti[1:]
        if rest.size:
            self.T[rest] ^= self.T[piv]
        self.T[piv] = 0; self.T[piv, self.L + q] = 1

    def entropy_half(self):
        """Half-chain entanglement entropy: the GF(2) rank across the cut."""
        L = self.L; h = L // 2
        cols = list(range(h)) + [L + q for q in range(h)]
        return gf2_rank(self.T[:, cols]) - h


def run(L, p, layers, reps):
    out = []
    for _ in range(reps):
        st = Stab(L)
        for _ in range(layers):
            for off in (0, 1):                            # brickwork of entanglers
                for i in range(off, L - 1, 2):
                    st.two_q(i, i + 1)
            for q in np.flatnonzero(rng.random(L) < p):   # measurements at rate p
                st.measure_Z(int(q))
        out.append(st.entropy_half())
    return float(np.mean(out))


if __name__ == "__main__":
    print("=" * 72)
    print("Measurement-induced entanglement transition: entropy as a rank over GF(2)")
    print("=" * 72)
    print("  Clifford brickwork with Z measurements at rate p (Gottesman-Knill, exact).")
    print("  S(2L)/S(L) near 2 means volume law (S ~ L); near 1 means area law.\n")
    Ls = [32, 64]
    print(f"  {'p':>6} " + "".join(f"{'L='+str(L):>9}" for L in Ls) + f"{'S(64)/S(32)':>13}  phase")
    print("  " + "-" * 48)
    phases = []
    for p in [0.04, 0.08, 0.12, 0.16, 0.22, 0.30, 0.45]:
        row = [run(L, p, layers=2 * L + 20, reps=8) for L in Ls]
        ratio = row[1] / max(row[0], 1e-9)
        phase = ("area" if max(row) < 1.5 or ratio < 1.25
                 else "volume" if ratio > 1.6 else "~critical")
        print(f"  {p:>6.2f} " + "".join(f"{v:>9.1f}" for v in row)
              + f"{ratio:>13.2f}  {phase}")
        phases.append((p, phase))
    last_vol = max(p for p, ph in phases if ph == "volume")
    first_area = min(p for p, ph in phases if ph == "area")
    print("\n" + "=" * 72)
    print(f"  The last volume-law point is p={last_vol:.2f} and the first area-law point is")
    print(f"  p={first_area:.2f}, so the crossover lies between them (literature value for")
    print("  1D random Clifford circuits: p_c of about 0.16).  With L=32, 64 and 8")
    print("  repetitions the bracket is coarse, and the ratio is noisy where S is small.")
    print("  The entropy is a GF(2) rank: extensive rank in the volume-law phase, bounded")
    print("  rank in the area-law phase.")
    print("=" * 72)
