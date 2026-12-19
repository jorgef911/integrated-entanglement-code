# %% [markdown]
# # Integration threshold: is being sufficiently integrated enough to be holographically compatible?
#
# Code for: J. F. Fraga, "Integrated entanglement and holographic entropy inequalities in multiqubit states" (Preprints.org, 2026).
# Reproduces: six-qubit population, census of the 32768 graph states, adversarial search and the violation frontier versus Phi_norm (Sec. IV D, Table II, Fig. 1 curve for Phi_norm).
# Outputs: folder `results_p35_threshold/` (CSV tables and figure).
#
# The previous tests showed that maximally integrated states satisfy MMI and the
# cyclic inequality. That conclusion has two weak points:
# 1. It is partially circular: maximal normalized integration defines the perfect tensor.
# 2. It speaks only about the optimum, and a real quale would hardly be an exact optimum.
#
# This notebook addresses both points with 6 qubits:
# - Broad population: random states, circuits, interpolations and all 32768 possible graph states
#   (exhaustive; every stabilizer state has the same entropies as some graph state).
# - Adversarial search: an optimizer tries to violate MMI or the cyclic inequality while requiring a
#   minimum integration t. If the adversary fails for high t, a threshold follows: every state with
#   integration >= t* is compatible with both holographic conditions.
# - Contrast: the same with the literal integration, which admits GHZ as a maximum.
# %% [markdown]
# ## Cell 1. Configuration and seeds
# %%
# ============================================================
# CELL 1. Configuration and seeds
# ============================================================
import itertools
import os
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize

SEED = 2026
TOL = 1e-9                        # bits
N = 6                             # number of qubits
FOLDER = "results_p35_threshold"  # in Colab it is /content/results_p35_threshold
os.makedirs(FOLDER, exist_ok=True)
T0 = time.time()
rng = np.random.default_rng(SEED)
print("Results in:", os.path.abspath(FOLDER))
# %% [markdown]
# ## Cell 2. Functions: batch entropies, inequalities and integration
# %%
# ============================================================
# CELL 2. Functions: batch entropies, inequalities and integration
# ============================================================
FULL = 2 ** N - 1

def mask_to_list(m, n=N):
    return [q for q in range(n) if (m >> q) & 1]

def normalize_rows(V):
    return V / np.linalg.norm(V, axis=1, keepdims=True)

def batch_entropies(V):
    """V: array (G, 2^N) of G states. Returns S (G, 2^N) with S[g, mask].
    Bit q of the mask corresponds to qubit q (tensor axis q; qubit 0 = most significant bit).
    Uses purity: S(X) = S(complement), so the bipartitions containing qubit 0 suffice."""
    G = V.shape[0]
    T = V.reshape((G,) + (2,) * N)
    S = np.zeros((G, 2 ** N))
    for m in range(1, FULL):
        if m & 1:
            A = mask_to_list(m)
            rest = [q for q in range(N) if q not in A]
            M = np.transpose(T, [0] + [q + 1 for q in A] + [q + 1 for q in rest]).reshape(G, 2 ** len(A), -1)
            p = np.linalg.svd(M, compute_uv=False) ** 2
            p_safe = np.where(p > 1e-14, p, 1.0)
            ent = -(np.where(p > 1e-14, p * np.log2(p_safe), 0.0)).sum(axis=1)
            S[:, m] = ent
            S[:, FULL ^ m] = ent
    return S

def basis_bits(n=N):
    x = np.arange(2 ** n)
    return (x[:, None] >> (n - 1 - np.arange(n))) & 1

def graph(edges):
    b = basis_bits()
    phase = sum(b[:, i] * b[:, j] for i, j in edges) if edges else np.zeros(2 ** N, dtype=int)
    return (-1.0) ** phase / 2 ** (N / 2)

GHZ = np.zeros(2 ** N); GHZ[0] = GHZ[-1] = 1 / np.sqrt(2)
W = np.zeros(2 ** N)
for q in range(N):
    W[1 << q] = 1 / np.sqrt(N)
AME = graph([(0, i) for i in range(1, 6)] + [(i, i % 5 + 1) for i in range(1, 6)])   # wheel: AME(6,2)

# Inequalities: left side >= right side; O = complement (purifier), implicit
INEQ = {
    "MMI": (["AB", "AC", "BC"], ["A", "B", "C", "ABC"]),
    "CIC": (["ABC", "BCD", "CDE", "DEA", "EAB"], ["AB", "BC", "CD", "DE", "EA", "ABCDE"]),
}

def regions(k):
    """Masks of k disjoint nonempty regions over all assignments of N qubits to k regions + O."""
    cod = np.arange((k + 1) ** N, dtype=np.int64)
    lab = (cod[:, None] // ((k + 1) ** np.arange(N))) % (k + 1)
    weights = 2 ** np.arange(N)
    masks = [((lab == e) * weights).sum(axis=1) for e in range(k)]
    sel = np.all([m > 0 for m in masks], axis=0)
    return [m[sel] for m in masks]

IDX = {}
for name, (lhs, rhs) in INEQ.items():
    letters = sorted(set("".join(lhs + rhs)))
    R = dict(zip(letters, regions(len(letters))))
    union = lambda t: np.bitwise_or.reduce([R[c] for c in t])
    IDX[name] = (np.stack([union(t) for t in lhs], 1), np.stack([union(t) for t in rhs], 1))
    print(f"{name}: {len(IDX[name][0])} region assignments")

def slacks(S1, name):
    """Slacks (left - right) of one state; negative = violations."""
    Li, Ri = IDX[name]
    return S1[Li].sum(1) - S1[Ri].sum(1)

def batch_violations(S, block=256):
    """Maximum violation (bits, 0 if satisfied) of each state for each inequality."""
    out = {name: np.zeros(len(S)) for name in INEQ}
    for i in range(0, len(S), block):
        Sb = S[i:i + block]
        for name, (Li, Ri) in IDX.items():
            h = Sb[:, Li].sum(-1) - Sb[:, Ri].sum(-1)
            v = -h.min(axis=1)
            out[name][i:i + block] = np.where(v > TOL, v, 0.0)
    return out

MS = np.arange(1, FULL)
CAP = np.array([min(bin(m).count("1"), N - bin(m).count("1")) for m in MS])

def batch_integration(S):
    """Literal E_min and normalized E_norm of each state."""
    return S[:, MS].min(axis=1), (S[:, MS] / CAP).min(axis=1)

def evaluate(V, category):
    """Table with integration and violations of a batch of states."""
    S = batch_entropies(V)
    emin, enorm = batch_integration(S)
    viol = batch_violations(S)
    return pd.DataFrame({"category": category, "E_min": emin, "E_norm": enorm,
                         "viol_MMI": viol["MMI"], "viol_CIC": viol["CIC"],
                         "viol": np.maximum(viol["MMI"], viol["CIC"])})

# ---------------- Tests ----------------
# 1) Batch entropies versus direct computation with the reduced density matrix
v = normalize_rows((rng.normal(size=(1, 64)) + 1j * rng.normal(size=(1, 64))))
S_batch = batch_entropies(v)[0]
T = v[0].reshape((2,) * N)
for m in [0b000011, 0b010101, 0b111000, 0b100000]:
    A = mask_to_list(m); rest = [q for q in range(N) if q not in A]
    M = np.transpose(T, A + rest).reshape(2 ** len(A), -1)
    p = np.linalg.eigvalsh(M @ M.conj().T); p = p[p > 1e-14]
    assert abs(S_batch[m] + (p * np.log2(p)).sum()) < 1e-10
# 2) GHZ: E_norm = 1/3, violates MMI and the cyclic inequality by 1 bit. AME: E_norm = 1 and satisfies both.
check = evaluate(np.stack([GHZ, AME]), "test")
print(check.round(4).to_string(index=False))
assert abs(check.E_norm[0] - 1 / 3) < 1e-9 and abs(check.viol_MMI[0] - 1) < 1e-9 and abs(check.viol_CIC[0] - 1) < 1e-9
assert abs(check.E_norm[1] - 1) < 1e-9 and check.viol[1] == 0
print("Tests passed.")
# %% [markdown]
# ## Cell 3. Broad population of 6-qubit states
# %%
# ============================================================
# CELL 3. Broad population of 6-qubit states
# ============================================================
def haar(k):
    return normalize_rows(rng.normal(size=(k, 64)) + 1j * rng.normal(size=(k, 64)))

def random_circuit(L):
    """Layers of random single-qubit rotations and CZ on a ring, on |000000>."""
    b = basis_bits()
    phase = (-1.0) ** sum(b[:, i] * b[:, (i + 1) % N] for i in range(N))
    psi = np.zeros((2,) * N, dtype=complex); psi[(0,) * N] = 1
    for layer in range(L + 1):
        for q in range(N):
            t, p = rng.uniform(0, 2 * np.pi, 2)
            U = np.diag([np.exp(-1j * p / 2), np.exp(1j * p / 2)]) @ np.array(
                [[np.cos(t / 2), -np.sin(t / 2)], [np.sin(t / 2), np.cos(t / 2)]])
            psi = np.moveaxis(np.tensordot(U, psi, axes=([1], [q])), 0, q)
        if layer < L:
            psi = psi * phase.reshape((2,) * N)
    return psi.reshape(-1)

def interpolate(X, Y, k=60):
    th = np.linspace(0, np.pi / 2, k)
    return normalize_rows(np.cos(th)[:, None] * X + np.sin(th)[:, None] * Y)

blocks = [
    ("Haar", haar(400)),
    ("Random circuits", np.stack([random_circuit(L) for L in range(1, 6) for _ in range(80)])),
    ("GHZ ↔ AME", interpolate(GHZ, AME)),
    ("W ↔ AME", interpolate(W, AME)),
    ("GHZ ↔ W", interpolate(GHZ, W)),
    ("Perturbed AME", normalize_rows(AME + np.logspace(-2.5, 0.3, 80)[:, None] * haar(80))),
]
population = pd.concat([evaluate(V.astype(complex), name) for name, V in blocks], ignore_index=True)
print(population.groupby("category").agg(states=("viol", "size"), E_norm_max=("E_norm", "max"),
                                         violating=("viol", lambda x: int((x > 0).sum()))).to_string())
# %% [markdown]
# ## Cell 4. The 32768 six-qubit graph states (exhaustive search)
# %%
# ============================================================
# CELL 4. The 32768 six-qubit graph states (exhaustive search)
# ============================================================
# Every stabilizer state is equivalent to a graph state under local Clifford operations
# (Van den Nest, Dehaene and De Moor 2004), and these operations preserve entropies. Traversing all
# graphs therefore covers all entropy profiles of 6-qubit stabilizer states.
t = time.time()
pairs = list(itertools.combinations(range(N), 2))
b = basis_bits()
P = np.stack([b[:, i] * b[:, j] for i, j in pairs], axis=1)               # (64, 15)
E = (np.arange(2 ** len(pairs))[:, None] >> np.arange(len(pairs))) & 1     # (32768, 15)
graphs = ((-1.0) ** ((E @ P.T) % 2)) / 8.0
graph_table = evaluate(graphs.astype(complex), "Graphs (all)")
print(f"{len(graph_table)} graph states evaluated in {time.time() - t:.1f} s")
print(f"  violate MMI: {(graph_table.viol_MMI > 0).mean():.4f}   violate cyclic: {(graph_table.viol_CIC > 0).mean():.4f}")
print(f"  satisfy MMI and violate cyclic: {int(((graph_table.viol_MMI == 0) & (graph_table.viol_CIC > 0)).sum())}")
print(f"  with E_norm = 1 (AME): {int((graph_table.E_norm > 1 - 1e-9).sum())}")
# %% [markdown]
# ## Cell 5. Adversarial search: violating holography with minimum integration t
# %%
# ============================================================
# CELL 5. Adversarial search: violating holography with minimum integration t
# ============================================================
# Parameters: the 64 complex amplitudes (full parameterization, with no circuit restrictions).
# Objective: maximize the violation (soft maximum over MMI and cyclic) with the constraint E_norm >= t,
# imposed as a penalty. The soft minimum underestimates E_norm, so the constraint is conservative.
THRESHOLDS = [0.5, 0.7, 0.8, 0.9, 0.95]
STARTS = 3
B_V, B_E, MU = 200.0, 60.0, 300.0

def to_state(x):
    v = x[:64] + 1j * x[64:]
    return (v / np.linalg.norm(v))[None]

def soft_values(x):
    S1 = batch_entropies(to_state(x))[0]
    viol = np.concatenate([-slacks(S1, name) for name in INEQ])
    vmax = viol.max()
    v_soft = vmax + np.log(np.exp(B_V * (viol - vmax)).sum()) / B_V
    r = S1[MS] / CAP; rmin = r.min()
    e_soft = rmin - np.log(np.exp(-B_E * (r - rmin)).sum()) / B_E
    return v_soft, e_soft

def objective(x, t):
    v_s, e_s = soft_values(x)
    return -v_s + MU * max(0.0, t - e_s) ** 2

def to_vector(v):
    return np.concatenate([v.real, v.imag])

t0 = time.time(); adversaries = []
for t in THRESHOLDS:
    starts = [to_vector(AME + 0.3 * haar(1)[0]),               # near the perfect tensor
              to_vector(haar(1)[0]),                           # typical state
              to_vector(np.cos(1.0) * GHZ + np.sin(1.0) * AME)]  # mixture with GHZ
    for i, x0 in enumerate(starts[:STARTS]):
        sol = minimize(objective, x0, args=(t,), method="L-BFGS-B", options={"maxiter": 100})
        row = evaluate(to_state(sol.x), "Adversary").iloc[0].to_dict()
        row.update({"t_required": t, "start": i})
        adversaries.append(row)
    print(f"t = {t}: done ({time.time() - t0:.0f} s cumulative)")
adv_table = pd.DataFrame(adversaries)
print(adv_table[["t_required", "start", "E_norm", "viol_MMI", "viol_CIC"]].round(4).to_string(index=False))
# %% [markdown]
# ## Cell 6. Central result: violation frontier versus integration
# %%
# ============================================================
# CELL 6. Central result: violation frontier versus integration
# ============================================================
all_states = pd.concat([population, graph_table, adv_table[population.columns]], ignore_index=True)
all_states.to_csv(f"{FOLDER}/all_states.csv", index=False)

thresholds = np.round(np.arange(0.30, 1.0001, 0.05), 2)
frontier = pd.DataFrame([{
    "t": t,
    "states_with_E_norm>=t": int((all_states.E_norm >= t - 1e-9).sum()),
    "max_violation_bits": all_states[all_states.E_norm >= t - 1e-9].viol.max(),
} for t in thresholds])
frontier.to_csv(f"{FOLDER}/frontier.csv", index=False)
print("Maximum violation found among states with E_norm >= t:")
print(frontier.round(4).to_string(index=False))

no_viol = frontier[frontier.max_violation_bits <= TOL]
t_star = no_viol.t.min() if len(no_viol) else None
print(f"\nEmpirical threshold t*: {t_star}  (from there on, no state found violates MMI or cyclic)")
print(f"States that satisfy MMI and violate cyclic: {int(((all_states.viol_MMI == 0) & (all_states.viol_CIC > 0)).sum())}")
lit = all_states[all_states.E_min >= 1 - 1e-9]
print(f"Literal contrast: among {len(lit)} states with maximal E_min (= 1), "
      f"{int((lit.viol > 0).sum())} violate, with maximum violation {lit.viol.max():.3f} bits")

fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
colors = dict(zip(all_states.category.unique(), plt.cm.tab10.colors))
for ax, col, title in [(axes[0], "E_norm", "Normalized integration E_norm"),
                       (axes[1], "E_min", "Literal integration E_min")]:
    for cat in all_states.category.unique():
        s = all_states[all_states.category == cat]
        ax.scatter(s[col], s.viol, s=10 if cat == "Graphs (all)" else 22,
                   alpha=0.35 if cat == "Graphs (all)" else 0.8, color=colors[cat], label=cat,
                   marker="*" if cat == "Adversary" else "o")
    ax.set_xlabel(title); ax.grid(alpha=0.3)
axes[0].step(frontier.t, frontier.max_violation_bits, where="post", color="k", lw=1.5,
             label="frontier: max. violation with E_norm ≥ t")
axes[0].set_ylabel("maximum violation of MMI or cyclic (bits)")
axes[0].set_title("Does high integration imply holographic compatibility?")
axes[1].set_title("Contrast: the literal measure accepts GHZ (E_min = 1, violation 1)")
axes[0].legend(fontsize=7, loc="upper left")
plt.tight_layout(); plt.savefig(f"{FOLDER}/integration_frontier.png", dpi=150); plt.show()

print(f"\nTotal time: {time.time() - T0:.1f} s")
