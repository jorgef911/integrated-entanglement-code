# Code for: J. F. Fraga, "Integrated entanglement and holographic entropy inequalities
# in multiqubit states" (Preprints.org, 2026).
# Reproduces: Fig. 1 (maximal violation versus integration relative to its maximum,
# for Phi_norm and Phi_BT/3, on 33843 six-qubit states).
# Requires p35_threshold.py in the same folder. Run: python p35_summary_figure.py
import time
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
T0 = time.time()

# Reproduces test 3 with the same seeds (cells 1 to 5), now keeping the adversarial states
ns = {}
src = open("p35_threshold.py").read().replace("plt.show()", "plt.close('all')")
cell5 = src[src.index("# CELL 5."):src.index("# CELL 6.")]
cell5 = cell5.replace("t0 = time.time(); adversaries = []", "t0 = time.time(); adversaries = []; adv_states = []")
cell5 = cell5.replace("        adversaries.append(row)", "        adversaries.append(row); adv_states.append(to_state(sol.x)[0])")
assert "adv_states.append" in cell5
exec(src[:src.index("# CELL 5.")] + cell5, ns)
print(f"Test 3 reproduced in {time.time() - T0:.0f} s")

# Same population for the three curves: 33828 common states + 15 adversarial = 33843
V_all = [V.astype(complex) for _, V in ns["blocks"]] + [ns["graphs"].astype(complex), np.array(ns["adv_states"])]
S = np.vstack([ns["batch_entropies"](V) for V in V_all])
viol = ns["batch_violations"](S)
viol = np.maximum(viol["MMI"], viol["CIC"])
Sm = S[:, ns["MS"]]; R = Sm / ns["CAP"]
e_norm = R.min(axis=1)
tied = R <= e_norm[:, None] + 1e-6
phi_a = np.where(tied, Sm, np.inf).min(axis=1)
phi_b = np.where(tied, Sm, -np.inf).max(axis=1)
print("states:", len(S), " max Phi_BT (a, b):", phi_a.max(), phi_b.max())
pd.DataFrame({"E_norm": e_norm, "phi_a": phi_a, "phi_b": phi_b, "viol": viol}).to_csv("common_population.csv", index=False)

xs = np.linspace(1 / 3, 1.0, 401)
def frontier(v):
    return np.array([viol[v >= x - 1e-9].max() if (v >= x - 1e-9).any() else np.nan for x in xs])
f_norm, f_a, f_b = frontier(e_norm), frontier(phi_a / 3), frontier(phi_b / 3)
inside = xs < 1 - 1e-9
print("rules a and b differ before x = 1:", np.nanmax(np.abs(f_a[inside] - f_b[inside])))
print("Phi_BT above Phi_norm at some x:", bool(np.any(f_b > f_norm + 1e-12)),
      " maximum difference Phi_norm - Phi_BT:", np.nanmax(f_norm - f_b))
for x in [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]:
    i = np.argmin(abs(xs - x)); print(f"  x={x}: Phi_norm {f_norm[i]:.4f}  Phi_BT/3 {f_b[i]:.4f}")

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "legend.fontsize": 8, "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(3.4, 2.4))
ax.step(xs, f_norm, where="post", color="#30638e", lw=1.4, label="Phi_norm")
ax.step(xs, f_b, where="post", color="#d1495b", lw=1.2, ls="--", label="Phi_BT/3 (rules a and b)")
ax.plot([1 / 3], [1.0], "o", color="k", ms=4, zorder=5)
ax.plot([1.0], [0.0], "o", color="k", ms=4, zorder=5)
ax.annotate("GHZ", (1 / 3, 1.0), xytext=(0.40, 0.93), fontsize=8)
ax.annotate("perfect\ntensor", (1.0, 0.0), xytext=(0.80, 0.16), fontsize=8,
            arrowprops=dict(arrowstyle="->", lw=0.7))
ax.set_xlabel("Integration relative to its maximum")
ax.set_ylabel("Maximal violation (bits)")
ax.set_xlim(0.30, 1.03); ax.set_ylim(-0.04, 1.08)
ax.grid(alpha=0.3, lw=0.5)
ax.legend(loc="upper right", frameon=False, handlelength=2.2)
fig.tight_layout(pad=0.3)
fig.savefig("summary_figure.pdf"); fig.savefig("summary_figure_preview.png", dpi=200)
print(f"Total time {time.time() - T0:.0f} s")
