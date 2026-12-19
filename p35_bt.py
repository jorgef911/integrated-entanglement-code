import time, numpy as np, pandas as pd
from scipy.optimize import minimize
T0 = time.time()
# Reutiliza el código de las pruebas 1 y 3 (solo funciones y población; sin optimizaciones previas)
ns1, ns2 = {}, {}
s1 = open("p35_mmi.py").read().replace("plt.show()", "plt.close('all')")
exec(s1[:s1.index("# CELDA 6.")], ns1)
exec(s1[s1.index("CAPAS = {4: 3"):s1.index("resultados_opt, estados_opt")], ns1)
s2 = open("p35_umbral.py").read().replace("plt.show()", "plt.close('all')")
exec(s2[:s2.index("# CELDA 5.")], ns2)
print(f"Código previo cargado en {time.time()-T0:.0f} s")
TIE = 1e-6

def phi_bt(S, n):
    ms = np.arange(1, 2 ** n - 1)
    k = np.array([bin(m).count("1") for m in ms]); cap = np.minimum(k, n - k)
    r = S[ms] / cap
    emp = r <= r.min() + TIE
    return S[ms][emp].min(), S[ms][emp].max(), r.min(), int(emp.sum())

# ---------- Prueba 4a ----------
CAPAS = {4: 3, 5: 3, 6: 6}; BETA = 50.0
def obj(p, n, L):
    psi = ns1["circuito"](p, n, L)
    S = np.array([ns1["entropia_subconjunto"](psi, ns1["mascara_a_lista"](m, n)) for m in range(1, 2 ** n - 1) if m & 1])
    cap = np.array([min(bin(m).count("1"), n - bin(m).count("1")) for m in range(1, 2 ** n - 1) if m & 1])
    r = S / cap; w = np.exp(-BETA * (r - r.min())); w /= w.sum()
    return -(w * S).sum()

filas = []
for n, L in CAPAS.items():
    for sem in range(5):
        x0 = np.random.default_rng(2026 + 10 * n + sem).uniform(0, 2 * np.pi, 2 * n * (L + 1))
        sol = minimize(obj, x0, args=(n, L), method="L-BFGS-B", options={"maxiter": 600})
        psi = ns1["circuito"](sol.x, n, L); S = ns1["tabla_entropias"](psi)
        a, b, rmin, nemp = phi_bt(S, n)
        mmi = ns1["comprobar_mmi"](S, n)["violacion_max_bits"]
        cic = float(max(0.0, -ns2["holguras"](S, "CIC").min())) if n == 6 else np.nan
        k = np.array([bin(m).count("1") for m in range(2 ** n)])
        dist = max(abs(S[m] - min(k[m], n - k[m])) for m in range(1, 2 ** n - 1))
        perfil = [round(S[k == j].mean(), 3) for j in range(n + 1)]
        filas.append(dict(n=n, semilla=sem, phi_a=a, phi_b=b, phi_norm=rmin, empates=nemp,
                          mmi=mmi, cic=cic, dist_tp=dist, perfil=perfil))
    print(f"4a n={n} listo, {time.time()-T0:.0f} s")
t4a = pd.DataFrame(filas)
pd.set_option("display.width", 200)
print(t4a.round(4).to_string(index=False))

# Referencias exactas
for nombre, V in [("AME(6,2)", ns2["AME"]), ("GHZ6", ns2["GHZ"])]:
    S = ns2["entropias_lote"](V[None].astype(complex))[0]
    print(nombre, "Phi_BT (a, b, Phi_norm, empates):", phi_bt(S, 6))

# ---------- Prueba 4b ----------
todo = pd.concat([ns2["poblacion"], ns2["tabla_grafos"]], ignore_index=True)
# Recalcular Phi_BT requiere las entropías: rehacer el lote completo
bloques = [V.astype(complex) for _, V in ns2["bloques"]] + [ns2["grafos"].astype(complex)]
S_all = np.vstack([ns2["entropias_lote"](V) for V in bloques])
assert len(S_all) == len(todo)
ms = ns2["MS"]; cap = ns2["CAP"]
R = S_all[:, ms] / cap; rmin = R.min(1, keepdims=True); emp = R <= rmin + TIE
Sm = S_all[:, ms]
todo["phi_a"] = np.where(emp, Sm, np.inf).min(1)
todo["phi_b"] = np.where(emp, Sm, -np.inf).max(1)
assert np.allclose(rmin[:, 0], todo.E_norm)
filas = []
for u in [1.0, 1.5, 2.0, 2.5, 2.8, 3.0]:
    for regla in ["phi_a", "phi_b"]:
        s = todo[todo[regla] >= u - 1e-9]
        filas.append(dict(u=u, regla=regla[-1], estados=len(s),
                          viol_max=s.viol.max() if len(s) else np.nan,
                          estados_que_violan=int((s.viol > 0).sum()),
                          Phi_norm_min=s.E_norm.min() if len(s) else np.nan))
t4b = pd.DataFrame(filas)
print(t4b.round(4).to_string(index=False))
print("Phi_BT máximo (a, b):", todo.phi_a.max(), todo.phi_b.max())
top = todo[todo.phi_a >= todo.phi_a.max() - 1e-6]
print("Estados con Phi_BT(a) máxima:", len(top), "categorias:", top.categoria.value_counts().to_dict(), "viol max:", top.viol.max())
top = todo[todo.phi_b >= todo.phi_b.max() - 1e-6]
print("Estados con Phi_BT(b) máxima:", len(top), "categorias:", top.categoria.value_counts().to_dict(), "viol max:", top.viol.max())
print(f"Tiempo total {time.time()-T0:.0f} s")
