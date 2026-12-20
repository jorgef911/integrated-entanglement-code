# %% [markdown]
# # Monogamy of mutual information (MMI) in pure n-qubit states
#
# Code for: J. F. Fraga, "Integrated entanglement and holographic entropy inequalities in multiqubit states" (Preprints.org, 2026).
# Reproduces: state families and the MMI test (Sec. IV A, Table I) and maximally integrated states (Sec. IV B).
# Outputs: folder `results_p35/` (CSV tables and figures).
#
# Numerical model to test premise P3.5 of holographic idealism:
# do entangled pure states of several components (composite qualia, following D'Ariano and Faggin)
# have entanglement patterns compatible with holographic states?
#
# Notebook structure:
# 1. Configuration and seeds.
# 2. Basic functions (partial trace, von Neumann entropy, mutual information) with tests.
# 3. Checks of MMI, subadditivity and strong subadditivity, with tests.
# 4. State families (GHZ, W, Haar, graphs) and the perfect tensor AME(6,2).
# 5. Analysis of all families: summary table, CSV and figures.
# 6. Exploration of a combination rule: maximizing an approximation to integration.
#
# Requirements: only numpy, scipy, pandas and matplotlib (preinstalled in Colab).
# %% [markdown]
# ## Cell 1. General configuration and seeds
# %%
# ============================================================
# CELL 1. General configuration and seeds
# ============================================================
import itertools
import os
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize

SEED = 2026                         # global seed: the whole notebook is reproducible
rng_global = np.random.default_rng(SEED)

N_MIN, N_MAX = 4, 8                 # range of qubit numbers for the families
HAAR_SAMPLES = 5                    # Haar samples per n
TOL = 1e-9                          # numerical tolerance (in bits) to declare a violation

FOLDER = "results_p35"              # in Colab it is /content/results_p35
os.makedirs(FOLDER, exist_ok=True)

np.set_printoptions(precision=4, suppress=True)
T0 = time.time()
print("Configuration ready. Results in:", os.path.abspath(FOLDER))
# %% [markdown]
# ## Cell 2. Basic functions
# %%
# ============================================================
# CELL 2. Basic functions
# ============================================================
# Convention: a pure n-qubit state is a numpy array of shape (2, 2, ..., 2).
# Axis q corresponds to qubit q. A subset of qubits is represented by an integer
# mask: bit q of the mask is 1 if qubit q belongs to the subset.

def mask_to_list(mask, n):
    """Converts an integer mask into the sorted list of qubits it contains."""
    return [q for q in range(n) if (mask >> q) & 1]


def normalize(psi):
    """Returns the normalized state."""
    return psi / np.linalg.norm(psi)


def matrix_A_vs_rest(psi, A):
    """Reshapes the state as a matrix M of size 2^|A| x 2^(n-|A|).
    Rows index the qubits of A and columns those of the complement.
    It holds that rho_A = M M^dagger."""
    n = psi.ndim
    rest = [q for q in range(n) if q not in A]
    return np.transpose(psi, list(A) + rest).reshape(2 ** len(A), -1)


def partial_trace(psi, A):
    """Reduced density matrix rho_A = Tr_{complement of A} |psi><psi|.
    A is a list of qubits (any subset, in any order).
    The order of the factors of rho_A follows the order of the list A."""
    M = matrix_A_vs_rest(psi, A)
    return M @ M.conj().T


def vn_entropy(rho):
    """Von Neumann entropy in base 2: S = -Tr(rho log2 rho) = -sum_k p_k log2 p_k."""
    p = np.linalg.eigvalsh(rho)
    p = p[p > 1e-14]                 # 0 log 0 = 0
    return float(-(p * np.log2(p)).sum())


def subset_entropy(psi, A):
    """S(A) for a pure state, computed from the singular values of M (faster and more stable).
    The squared singular values are the eigenvalues of rho_A."""
    if len(A) == 0 or len(A) == psi.ndim:
        return 0.0
    s = np.linalg.svd(matrix_A_vs_rest(psi, A), compute_uv=False) ** 2
    s = s[s > 1e-14]
    return float(-(s * np.log2(s)).sum())


def entropy_table(psi):
    """Array S of length 2^n with S[mask] = S(subset). Includes S[0] = S[all] = 0."""
    n = psi.ndim
    S = np.zeros(2 ** n)
    for m in range(1, 2 ** n - 1):
        S[m] = subset_entropy(psi, mask_to_list(m, n))
    return S


def mutual_info(S, a, b):
    """I(A:B) = S(A) + S(B) - S(AB) for disjoint masks a and b."""
    return S[a] + S[b] - S[a | b]


# ---------------- Verification tests ----------------
print("TEST 1. Bell pair (|00> + |11>)/sqrt(2)")
bell = np.zeros((2, 2)); bell[0, 0] = bell[1, 1] = 1; bell = normalize(bell)
rho0 = partial_trace(bell, [0])
print("  rho_0 =\n", rho0)
S0, S1 = vn_entropy(rho0), vn_entropy(partial_trace(bell, [1]))
print(f"  S(qubit 0) = {S0:.6f}, S(qubit 1) = {S1:.6f}  (expected: 1 and 1)")
assert np.allclose(rho0, np.eye(2) / 2) and abs(S0 - 1) < 1e-12 and abs(S1 - 1) < 1e-12

print("TEST 2. Partial trace versus the definition with the full density matrix (3 qubits, random state)")
rng_test = np.random.default_rng(SEED + 1)
psi3 = normalize(rng_test.normal(size=(2, 2, 2)) + 1j * rng_test.normal(size=(2, 2, 2)))
rho_total = np.einsum("abc,def->abcdef", psi3, psi3.conj())        # |psi><psi| with indices (a b c ; d e f)
rho_02_def = np.einsum("abcdbf->acdf", rho_total).reshape(4, 4)    # sum over qubit 1 (b = e)
rho_02 = partial_trace(psi3, [0, 2])
print("  maximum difference:", np.abs(rho_02 - rho_02_def).max())
assert np.allclose(rho_02, rho_02_def)
assert abs(np.trace(rho_02).real - 1) < 1e-12

print("TEST 3. Entropy from eigenvalues of rho_A and from singular values agree")
S_a = vn_entropy(partial_trace(psi3, [0, 2])); S_b = subset_entropy(psi3, [0, 2])
print(f"  {S_a:.10f} vs {S_b:.10f}")
assert abs(S_a - S_b) < 1e-10

print("TEST 4. Mutual information of a Bell pair: I(0:1) = 1 + 1 - 0 = 2")
S_bell = entropy_table(bell)
print("  I(0:1) =", mutual_info(S_bell, 0b01, 0b10))
assert abs(mutual_info(S_bell, 0b01, 0b10) - 2) < 1e-12

print("TEST 5. Product state: zero entropies and zero mutual information")
prod = np.zeros((2, 2, 2)); prod[0, 1, 0] = 1
S_prod = entropy_table(prod)
assert np.allclose(S_prod, 0)
print("  all entropies are 0: correct")

print("TEST 6. Global purity: S(X) = S(complement of X) in a random 5-qubit state")
psi5 = normalize(rng_test.normal(size=(2,) * 5) + 1j * rng_test.normal(size=(2,) * 5))
S5 = entropy_table(psi5)
diff = max(abs(S5[m] - S5[(2 ** 5 - 1) ^ m]) for m in range(2 ** 5))
print("  maximum difference:", diff)
assert diff < 1e-10
print("All tests of cell 2 passed.")
# %% [markdown]
# ## Cell 3. MMI, subadditivity and strong subadditivity
# %%
# ============================================================
# CELL 3. MMI, subadditivity and strong subadditivity
# ============================================================
# Each qubit receives a label 0 (A), 1 (B), 2 (C) or 3 (D = complement).
# Running over the 4^n labelings generates all ordered triples of disjoint subsets.
# The tripartite information I3 = I(A:B) + I(A:C) - I(A:BC) is symmetric in A, B and C,
# so MMI is evaluated only once per unordered triple {A, B, C}.
# MMI:  I(A:BC) >= I(A:B) + I(A:C)   <=>   I3(A:B:C) <= 0.
# A violation is I3 > 0, and its magnitude (in bits) is the value of I3.

_triples_cache = {}

def labels(n):
    """Masks of A, B, C and D for all 4^n label assignments (cached)."""
    if n not in _triples_cache:
        codes = np.arange(4 ** n)
        lab = (codes[:, None] // (4 ** np.arange(n))) % 4         # lab[k, q] = label of qubit q
        weights = 2 ** np.arange(n)
        mA, mB, mC, mD = [((lab == e) * weights).sum(axis=1) for e in range(4)]
        _triples_cache[n] = (mA, mB, mC, mD)
    return _triples_cache[n]


def mmi_triples(n):
    """Unordered triples {A, B, C} of disjoint nonempty subsets; D may be empty."""
    mA, mB, mC, mD = labels(n)
    sel = (mA > 0) & (mB > 0) & (mC > 0) & (mA < mB) & (mB < mC)
    return mA[sel], mB[sel], mC[sel], mD[sel]


def check_mmi(S, n):
    """Evaluates MMI on all triples. Returns a dictionary with the summary and the I3 array."""
    a, b, c, d = mmi_triples(n)
    lhs = mutual_info(S, a, b | c)                          # I(A:BC)
    rhs = mutual_info(S, a, b) + mutual_info(S, a, c)       # I(A:B) + I(A:C)
    I3 = rhs - lhs
    viol = I3 > TOL
    k = int(np.argmax(I3))
    return {
        "triples": len(I3),
        "violations": int(viol.sum()),
        "violation_fraction": float(viol.mean()),
        "max_violation_bits": float(I3[viol].max()) if viol.any() else 0.0,   # only triples above TOL
        "I3_min": float(I3.min()),
        "worst_triple": (mask_to_list(a[k], n), mask_to_list(b[k], n), mask_to_list(c[k], n)),
        "I3": I3, "D_empty": d == 0,
    }


def check_sa_ssa(S, n):
    """Correctness checks that every quantum state must satisfy:
    subadditivity      S(A) + S(B) >= S(AB)
    Araki-Lieb         S(AB) >= |S(A) - S(B)|
    strong subadd.     S(AB) + S(BC) >= S(B) + S(ABC)   (A and C nonempty, B may be empty)
    Returns the minimum slack of each inequality (must be >= -TOL)."""
    mA, mB, mC, _ = labels(n)
    pair = (mA > 0) & (mB > 0) & (mC == 0)
    a, b = mA[pair], mB[pair]
    slack_sa = S[a] + S[b] - S[a | b]
    slack_al = S[a | b] - np.abs(S[a] - S[b])
    tri = (mA > 0) & (mC > 0)
    a, b, c = mA[tri], mB[tri], mC[tri]
    slack_ssa = S[a | b] + S[b | c] - S[b] - S[a | b | c]
    return float(slack_sa.min()), float(slack_al.min()), float(slack_ssa.min())


def entropy_profile(S, n):
    """For each size k = 0..n: mean, minimum and maximum of S(A) over subsets with |A| = k."""
    size = np.array([bin(m).count("1") for m in range(2 ** n)])
    return pd.DataFrame({
        "k": np.arange(n + 1),
        "S_mean": [S[size == k].mean() for k in range(n + 1)],
        "S_min": [S[size == k].min() for k in range(n + 1)],
        "S_max": [S[size == k].max() for k in range(n + 1)],
    })


# ---------------- Verification tests ----------------
print("TEST 7. Number of unordered triples: (4^n - 3·3^n + 3·2^n - 1) / 6")
for n in range(3, 9):
    expected = (4 ** n - 3 * 3 ** n + 3 * 2 ** n - 1) // 6
    obtained = len(mmi_triples(n)[0])
    print(f"  n = {n}: {obtained} triples (expected {expected})")
    assert obtained == expected

print("TEST 8. Symmetry of I3: for pure states, I3(A:B:C) = I3(A:B:D) (D nonempty)")
a, b, c, d = mmi_triples(5)
sel = d > 0
I3_abc = (mutual_info(S5, a, b) + mutual_info(S5, a, c) - mutual_info(S5, a, b | c))[sel]
a2, b2, d2 = a[sel], b[sel], d[sel]
I3_abd = mutual_info(S5, a2, b2) + mutual_info(S5, a2, d2) - mutual_info(S5, a2, b2 | d2)
print("  maximum difference:", np.abs(I3_abc - I3_abd).max())
assert np.allclose(I3_abc, I3_abd)

print("TEST 9. If D is empty, I3 = 0 exactly (pure state on ABC)")
res5 = check_mmi(S5, 5)
print("  maximum |I3| with D empty:", np.abs(res5["I3"][res5["D_empty"]]).max())
assert np.allclose(res5["I3"][res5["D_empty"]], 0)

print("TEST 10. SA, Araki-Lieb and SSA in the random 5-qubit state (slacks >= 0)")
print("  minimum slacks:", check_sa_ssa(S5, 5))
assert min(check_sa_ssa(S5, 5)) > -TOL
print("All tests of cell 3 passed.")
# %% [markdown]
# ## Cell 4. State families
# %%
# ============================================================
# CELL 4. State families
# ============================================================

def basis_bits(n):
    """bits[x, q] = value of qubit q in the computational basis state with index x.
    Qubit 0 is the most significant bit, consistent with reshape((2,)*n)."""
    x = np.arange(2 ** n)
    return (x[:, None] >> (n - 1 - np.arange(n))) & 1


def ghz_state(n):
    """(|0...0> + |1...1>) / sqrt(2)."""
    v = np.zeros(2 ** n); v[0] = v[-1] = 1
    return normalize(v).reshape((2,) * n)


def w_state(n):
    """(|10...0> + |01...0> + ... + |0...01>) / sqrt(n)."""
    v = np.zeros(2 ** n)
    for q in range(n):
        v[1 << (n - 1 - q)] = 1
    return normalize(v).reshape((2,) * n)


def haar_state(n, rng):
    """Random state with the Haar measure: normalized complex Gaussian vector."""
    v = rng.normal(size=2 ** n) + 1j * rng.normal(size=2 ** n)
    return normalize(v).reshape((2,) * n)


def graph_state(n, edges):
    """|G> = prod_{(i,j) in edges} CZ_ij |+>^n.
    Each CZ multiplies by -1 the components with x_i = x_j = 1."""
    b = basis_bits(n)
    phase = np.zeros(2 ** n, dtype=int)
    for i, j in edges:
        phase += b[:, i] * b[:, j]
    return ((-1.0) ** phase / 2 ** (n / 2)).reshape((2,) * n)


def ring_edges(n):
    return [(i, (i + 1) % n) for i in range(n)]

def star_edges(n):
    return [(0, i) for i in range(1, n)]

def complete_edges(n):
    return list(itertools.combinations(range(n), 2))


def rank_gf2(M):
    """Rank of a binary matrix over the field GF(2) (Gaussian elimination modulo 2)."""
    M = M.copy() % 2
    r = 0
    rows, cols = M.shape
    for c in range(cols):
        piv = [f for f in range(r, rows) if M[f, c]]
        if not piv:
            continue
        M[[r, piv[0]]] = M[[piv[0], r]]
        for f in range(rows):
            if f != r and M[f, c]:
                M[f] ^= M[r]
        r += 1
        if r == rows:
            break
    return r


# ---------------- Verification tests ----------------
print("TEST 11. Norms and analytic entropies")
for n in (4, 6):
    S_g = entropy_table(ghz_state(n))
    assert np.allclose(S_g[1:-1], 1)                       # GHZ: S = 1 on every proper subset
    S_w = entropy_table(w_state(n))
    h = lambda p: -p * np.log2(p) - (1 - p) * np.log2(1 - p)
    for m in range(1, 2 ** n - 1):                         # W: S(A) = h(|A|/n)
        assert abs(S_w[m] - h(bin(m).count("1") / n)) < 1e-10
print("  GHZ: S = 1 on every proper subset. W: S(A) = h(|A|/n). Correct.")

print("TEST 12. Graph states: S(A) = GF2 rank of the adjacency submatrix Gamma[A, complement]")
for name, ed in [("ring", ring_edges(6)), ("star", star_edges(6)), ("complete", complete_edges(6))]:
    G = np.zeros((6, 6), dtype=int)
    for i, j in ed:
        G[i, j] = G[j, i] = 1
    S_gr = entropy_table(graph_state(6, ed))
    for m in range(1, 2 ** 6 - 1):
        A = mask_to_list(m, 6); B = [q for q in range(6) if q not in A]
        assert abs(S_gr[m] - rank_gf2(G[np.ix_(A, B)])) < 1e-9
    print(f"  {name}: agrees with the rank formula on the 62 proper subsets.")
print("All tests of cell 4 passed.")
# %% [markdown]
# ## Cell 5. 6-qubit perfect tensor: AME(6,2) state
# %%
# ============================================================
# CELL 5. 6-qubit perfect tensor: AME(6,2) state
# ============================================================
# Explicit construction as a "wheel" graph state: qubit 0 is the center, joined to
# qubits 1..5, which in turn form a pentagon (5-ring). The pentagon alone is the
# AME(5,2) state associated with the [[5,1,3]] code; the center adds the sixth tensor index.
# It is verified numerically that it satisfies the definition; the exact equivalence with the
# specific tensor used by Pastawski et al. (2015) is taken from the literature (see the explanation).

wheel_edges = [(0, i) for i in range(1, 6)] + [(i, i % 5 + 1) for i in range(1, 6)]
ame6 = graph_state(6, wheel_edges)
S_ame6 = entropy_table(ame6)

print("VERIFICATION AME(6,2)")
three = [m for m in range(2 ** 6) if bin(m).count("1") == 3]
print("  S on the 20 3|3 bipartitions:", np.round(S_ame6[three], 10))
assert np.allclose(S_ame6[three], 3)
for m in range(1, 2 ** 6 - 1):                       # perfect tensor: S(X) = min(|X|, 6 - |X|)
    k = bin(m).count("1")
    assert abs(S_ame6[m] - min(k, 6 - k)) < 1e-10
print("  Every 3|3 bipartition has S = 3 and every subset satisfies S(X) = min(|X|, 6-|X|).")

# Perfect-tensor property (isometry): for each 3|3 partition, the 8x8 matrix M_{X, X^c},
# multiplied by sqrt(8), is unitary.
for m in three:
    U = np.sqrt(8) * matrix_A_vs_rest(ame6, mask_to_list(m, 6))
    assert np.allclose(U @ U.conj().T, np.eye(8))
print("  sqrt(8) M_{X,X^c} is unitary for the 20 3|3 partitions: perfect tensor verified.")

# Additional check: the pentagon is AME(5,2) (every 2|3 bipartition has S = 2)
S_c5 = entropy_table(graph_state(5, ring_edges(5)))
assert all(abs(S_c5[m] - min(bin(m).count("1"), 5 - bin(m).count("1"))) < 1e-10 for m in range(1, 31))
print("  Check: the 5-qubit ring is AME(5,2).")
# %% [markdown]
# ## Cell 6. Analysis of all families
# %%
# ============================================================
# CELL 6. Analysis of all families
# ============================================================

def integration_measures(S, n):
    """Approximations to integration over all bipartitions X | X^c:
    E_min  = min_X S(X)                         (literal measure)
    E_norm = min_X S(X) / min(|X|, n - |X|)     (normalized; equals 1 only for AME states)"""
    ms = np.arange(1, 2 ** n - 1)
    k = np.array([bin(m).count("1") for m in ms])
    return float(S[ms].min()), float((S[ms] / np.minimum(k, n - k)).min())


def perfect_tensor_distance(S, n):
    """max_X |S(X) - min(|X|, n-|X|)|: equals 0 exactly for an AME(n,2) state."""
    ms = np.arange(1, 2 ** n - 1)
    k = np.array([bin(m).count("1") for m in ms])
    return float(np.abs(S[ms] - np.minimum(k, n - k)).max())


def analyze(psi, family, sample=0):
    n = psi.ndim
    S = entropy_table(psi)
    r = check_mmi(S, n)
    sa, al, ssa = check_sa_ssa(S, n)
    emin, enorm = integration_measures(S, n)
    row = {
        "family": family, "n": n, "sample": sample,
        "triples": r["triples"], "MMI_violations": r["violations"],
        "violation_fraction": r["violation_fraction"],
        "max_violation_bits": r["max_violation_bits"],
        "worst_triple_ABC": str(r["worst_triple"]) if r["violations"] else "",
        "min_slack_SA": sa, "min_slack_ArakiLieb": al, "min_slack_SSA": ssa,
        "E_min": emin, "E_norm": enorm, "perfect_tensor_dist": perfect_tensor_distance(S, n),
    }
    profile = entropy_profile(S, n).assign(family=family, n=n, sample=sample)
    return row, profile


rows, profiles = [], []
for n in range(N_MIN, N_MAX + 1):
    states = [("GHZ", 0, ghz_state(n)), ("W", 0, w_state(n)),
              ("Ring graph", 0, graph_state(n, ring_edges(n))),
              ("Star graph", 0, graph_state(n, star_edges(n))),
              ("Complete graph", 0, graph_state(n, complete_edges(n)))]
    rng_n = np.random.default_rng(SEED + 100 * n)             # own seed for each n
    states += [("Haar", s, haar_state(n, rng_n)) for s in range(HAAR_SAMPLES)]
    for family, s, psi in states:
        f, p = analyze(psi, family, s)
        rows.append(f); profiles.append(p)
f, p = analyze(ame6, "AME(6,2)")
rows.append(f); profiles.append(p)

table = pd.DataFrame(rows)
profile_table = pd.concat(profiles, ignore_index=True)

# Global check: SA, Araki-Lieb and SSA must hold in all states
worst = table[["min_slack_SA", "min_slack_ArakiLieb", "min_slack_SSA"]].min().min()
print(f"Minimum slack of SA, Araki-Lieb and SSA over all states: {worst:.2e}")
assert worst > -TOL, "Error: an inequality valid for every quantum state appears violated."

# Check of known results
ghz4 = table[(table.family == "GHZ") & (table.n == 4)].iloc[0]
print(f"4-qubit GHZ: {ghz4.MMI_violations} violations out of {ghz4.triples}, maximum = {ghz4.max_violation_bits:.6f} bits")
assert ghz4.MMI_violations > 0 and abs(ghz4.max_violation_bits - 1) < 1e-9
ame = table[table.family == "AME(6,2)"].iloc[0]
print(f"AME(6,2): {ame.MMI_violations} violations out of {ame.triples}, minimum I3 satisfies MMI")
assert ame.MMI_violations == 0

# Summary by family and n (the Haar family is summarized by mean and maximum over samples)
summary = (table.groupby(["family", "n"], sort=False)
           .agg(samples=("sample", "count"), triples=("triples", "first"),
                violations_mean=("MMI_violations", "mean"),
                fraction_mean=("violation_fraction", "mean"),
                fraction_max=("violation_fraction", "max"),
                max_violation_bits=("max_violation_bits", "max"),
                E_min=("E_min", "mean"), E_norm=("E_norm", "mean"))
           .reset_index())
pd.set_option("display.width", 160); pd.set_option("display.max_columns", 20)
print(summary.round(4).to_string(index=False))

table.to_csv(f"{FOLDER}/state_table.csv", index=False)
summary.to_csv(f"{FOLDER}/family_summary.csv", index=False)
profile_table.to_csv(f"{FOLDER}/entropy_profiles.csv", index=False)
print("CSV files saved in", FOLDER)
# %% [markdown]
# ## Cell 7. Figures: violations by family and entropy profiles
# %%
# ============================================================
# CELL 7. Figures: violations by family and entropy profiles
# ============================================================
families = ["GHZ", "W", "Ring graph", "Star graph", "Complete graph", "Haar"]
colors = {"GHZ": "#d1495b", "W": "#edae49", "Ring graph": "#00798c", "Star graph": "#8d6a9f",
          "Complete graph": "#c97b84", "Haar": "#30638e", "AME(6,2)": "#2a9d3f"}
ns = list(range(N_MIN, N_MAX + 1))

fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
width = 0.8 / len(ns)
for panel, (col, title) in enumerate([("fraction_mean", "Fraction of triples violating MMI"),
                                      ("max_violation_bits", "Maximum MMI violation (bits)")]):
    ax = axes[panel]
    for j, n in enumerate(ns):
        heights = [summary[(summary.family == fa) & (summary.n == n)][col].values[0] for fa in families]
        ax.bar(np.arange(len(families)) + (j - (len(ns) - 1) / 2) * width, heights, width,
               label=f"n = {n}", color=plt.cm.viridis(j / (len(ns) - 1)))
    x_ame = len(families)
    ax.bar(x_ame, summary[summary.family == "AME(6,2)"][col].values[0], width, color=colors["AME(6,2)"])
    ax.set_xticks(list(range(len(families))) + [x_ame])
    ax.set_xticklabels(families + ["AME(6,2)"], rotation=25, ha="right")
    ax.set_title(title); ax.grid(axis="y", alpha=0.3)
    # Families without violations are marked with "0" to distinguish them from a missing bar
    for i, fa in enumerate(families + ["AME(6,2)"]):
        if summary[summary.family == fa][col].max() == 0:
            ax.text(i, 0.02 * ax.get_ylim()[1], "0", ha="center", va="bottom", fontsize=11,
                    color=colors.get(fa, "k"), fontweight="normal")
axes[0].legend(title="qubits", fontsize=8)
plt.tight_layout(); plt.savefig(f"{FOLDER}/mmi_violations.png", dpi=150); plt.show()

fig, axes = plt.subplots(1, len(ns), figsize=(4 * len(ns), 4.4), sharey=True)
style = {"GHZ": ("o", "-", 7), "Star graph": ("x", "--", 7), "Complete graph": ("+", ":", 9)}
for ax, n in zip(axes, ns):
    k = np.arange(n + 1)
    ax.plot(k, np.minimum(k, n - k), "k--", lw=1, label="maximum min(k, n−k)")
    for fa in families:
        sub = profile_table[(profile_table.family == fa) & (profile_table.n == n)]
        mean = sub.groupby("k").S_mean.mean()
        marker, line, size = style.get(fa, ("o", "-", 3))
        ax.plot(mean.index, mean.values, marker=marker, ls=line, ms=size, color=colors[fa], label=fa)
    if n == 6:
        sub = profile_table[profile_table.family == "AME(6,2)"]
        ax.plot(sub.k, sub.S_mean, "s-", ms=5, color=colors["AME(6,2)"], label="AME(6,2)")
    ax.set_title(f"n = {n}"); ax.set_xlabel("subsystem size |A|"); ax.grid(alpha=0.3)
axes[0].set_ylabel("mean S(|A|) (bits)")
handles, labs = axes[2].get_legend_handles_labels()
fig.legend(handles, labs, loc="upper center", ncol=8, fontsize=9, bbox_to_anchor=(0.5, 1.0))
fig.suptitle("Entropy profile (GHZ, star and complete graph coincide: the flat curve at S = 1)",
             y=0.905, fontsize=10)
plt.tight_layout(rect=(0, 0, 1, 0.88)); plt.savefig(f"{FOLDER}/entropy_profiles.png", dpi=150); plt.show()
# %% [markdown]
# ## Cell 8. Combination rule: maximizing an approximation to integration
# %%
# ============================================================
# CELL 8. Combination rule: maximizing an approximation to integration
# ============================================================
# Parameterized circuit on |0...0>:
#   L layers of [ RY(theta) and RZ(phi) on each qubit ; CZ on all neighboring pairs of the ring ]
#   + a final layer of rotations.   Number of parameters: 2 n (L + 1).
# Two integration measures (see the explanation):
#   literal:     E_min  = min_X S(X)
#   normalized:  E_norm = min_X S(X) / min(|X|, n - |X|)
# The minimum is a non-differentiable function; a "soft minimum" (softmin) is optimized with L-BFGS-B
# and the exact minimum is reported afterwards.

LAYERS = {4: 3, 5: 3, 6: 6}         # n = 6 needs more layers to approach the maximum
STARTS = 6                          # random starting points per n and per measure
BETA = 25.0                       # softmin hardness (in 1/bit)


def ry(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -s], [s, c]])

def rz(p):
    return np.diag([np.exp(-1j * p / 2), np.exp(1j * p / 2)])

def apply_1q(psi, U, q):
    return np.moveaxis(np.tensordot(U, psi, axes=([1], [q])), 0, q)

_cz_phase = {}
def ring_cz_phase(n):
    if n not in _cz_phase:
        b = basis_bits(n)
        _cz_phase[n] = ((-1.0) ** sum(b[:, i] * b[:, j] for i, j in ring_edges(n))).reshape((2,) * n)
    return _cz_phase[n]

def circuit(params, n, L):
    psi = np.zeros((2,) * n, dtype=complex); psi[(0,) * n] = 1
    p = params.reshape(L + 1, n, 2)
    for layer in range(L + 1):
        for q in range(n):
            psi = apply_1q(psi, rz(p[layer, q, 1]) @ ry(p[layer, q, 0]), q)
        if layer < L:
            psi = psi * ring_cz_phase(n)
    return psi

def bipartitions(n):
    """One mask per bipartition: the proper subsets containing qubit 0."""
    return [m for m in range(1, 2 ** n - 1) if m & 1]

def bipartition_values(psi, normalized):
    n = psi.ndim
    vals = []
    for m in bipartitions(n):
        A = mask_to_list(m, n)
        s = subset_entropy(psi, A)
        vals.append(s / min(len(A), n - len(A)) if normalized else s)
    return np.array(vals)

def objective(params, n, L, normalized):
    v = bipartition_values(circuit(params, n, L), normalized)
    vmin = v.min()
    softmin = vmin - np.log(np.exp(-BETA * (v - vmin)).sum()) / BETA
    return -softmin

opt_results, opt_states = [], {}
t_opt = time.time()
for measure, normalized in [("literal E_min", False), ("normalized E_norm", True)]:
    for n in (4, 5, 6):
        L = LAYERS[n]
        rng_opt = np.random.default_rng(SEED + 1000 * n + (7 if normalized else 0))
        for start in range(STARTS):
            x0 = rng_opt.uniform(0, 2 * np.pi, size=2 * n * (L + 1))
            sol = minimize(objective, x0, args=(n, L, normalized), method="L-BFGS-B",
                           options={"maxiter": 600})
            psi = circuit(sol.x, n, L)
            row, _ = analyze(psi, f"opt {measure}", start)
            row.update({"measure": measure, "start": start, "layers": L})
            opt_results.append(row)
            opt_states[(measure, n, start)] = psi
print(f"Optimization finished in {time.time() - t_opt:.1f} s")

opt_table = pd.DataFrame(opt_results)
cols = ["measure", "n", "start", "E_min", "E_norm", "perfect_tensor_dist",
        "MMI_violations", "violation_fraction", "max_violation_bits"]
print(opt_table[cols].round(4).to_string(index=False))
opt_table.to_csv(f"{FOLDER}/integration_optimization.csv", index=False)
# %% [markdown]
# ## Cell 9. Optimization results
# %%
# ============================================================
# CELL 9. Optimization results
# ============================================================
# References: GHZ and AME of the same n, evaluated with the same measures
ref = {}
for n in (4, 5, 6):
    ref[("GHZ", n)] = integration_measures(entropy_table(ghz_state(n)), n)
ref[("AME", 5)] = integration_measures(S_c5, 5)
ref[("AME", 6)] = integration_measures(S_ame6, 6)
print("References (E_min, E_norm):", {k: tuple(round(v, 4) for v in val) for k, val in ref.items()})

best = (opt_table.sort_values("E_norm", ascending=False)
        .groupby(["measure", "n"]).head(1).sort_values(["measure", "n"]))
print("\nBest state for each (measure, n), sorted by E_norm:")
print(best[cols].round(4).to_string(index=False))

opt_summary = (opt_table.groupby(["measure", "n"])
               .agg(E_min_max=("E_min", "max"), E_norm_max=("E_norm", "max"),
                    starts_violating_MMI=("MMI_violations", lambda v: int((v > 0).sum())),
                    starts=("start", "count"),
                    perfect_tensor_dist_min=("perfect_tensor_dist", "min"))
               .reset_index())
print("\nSummary by measure and n:")
print(opt_summary.round(4).to_string(index=False))
opt_summary.to_csv(f"{FOLDER}/optimization_summary.csv", index=False)

# Figure: E_norm reached at each start, with GHZ and AME references of the same n.
# Filled marker = the state satisfies MMI; red cross = it violates MMI.
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
rng_jit = np.random.default_rng(SEED)
for ax, measure in zip(axes, ["literal E_min", "normalized E_norm"]):
    sub = opt_table[opt_table.measure == measure]
    x = sub.n + rng_jit.uniform(-0.12, 0.12, size=len(sub))
    ok = sub.MMI_violations.values == 0
    ax.scatter(x[ok], sub.E_norm[ok], s=45, color="#30638e", label="optimized state, satisfies MMI")
    ax.scatter(x[~ok], sub.E_norm[~ok], s=60, marker="x", color="#d1495b", label="optimized state, violates MMI")
    for n in (4, 5, 6):
        ax.hlines(ref[("GHZ", n)][1], n - 0.3, n + 0.3, colors="#d1495b", linestyles=":", lw=2)
        if ("AME", n) in ref:
            ax.hlines(ref[("AME", n)][1], n - 0.3, n + 0.3, colors="#2a9d3f", lw=2)
    ax.plot([], [], ":", color="#d1495b", lw=2, label="GHZ (reference)")
    ax.plot([], [], "-", color="#2a9d3f", lw=2, label="AME (reference, n = 5 and 6)")
    ax.set_xticks([4, 5, 6]); ax.set_xlabel("number of qubits n")
    ax.set_title(f"Optimizing the measure {measure}"); ax.grid(alpha=0.3)
axes[0].set_ylabel("E_norm of the state (1 = perfect tensor)")
axes[1].legend(fontsize=8, loc="lower left")
plt.tight_layout(); plt.savefig(f"{FOLDER}/integration_optimization.png", dpi=150); plt.show()

print(f"\nTotal notebook time: {time.time() - T0:.1f} s")
