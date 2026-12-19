# %% [markdown]
# # P3.5: monogamia de la información mutua (MMI) en estados puros de n qubits
#
# Modelo numérico para poner a prueba la premisa P3.5 del idealismo holográfico:
# ¿tienen los estados puros entrelazados de varios componentes (qualia compuestos, según D'Ariano y Faggin)
# patrones de entrelazamiento compatibles con los estados holográficos?
#
# Estructura del notebook:
# 1. Configuración y semillas.
# 2. Funciones básicas (traza parcial, entropía de von Neumann, información mutua) con pruebas.
# 3. Comprobación de MMI, subaditividad y subaditividad fuerte, con pruebas.
# 4. Familias de estados (GHZ, W, Haar, grafos) y el tensor perfecto AME(6,2).
# 5. Análisis de todas las familias: tabla resumen, CSV y gráficas.
# 6. Exploración de una regla de combinación: maximizar una aproximación a la integración.
#
# Requisitos: solo numpy, scipy, pandas y matplotlib (vienen instalados en Colab).

# %%
# ============================================================
# CELDA 1. Configuración general y semillas
# ============================================================
import itertools
import os
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize

SEMILLA = 2026                      # semilla global: todo el notebook es reproducible
rng_global = np.random.default_rng(SEMILLA)

N_MIN, N_MAX = 4, 8                 # rango de número de qubits para las familias
MUESTRAS_HAAR = 5                   # muestras de Haar por cada n
TOL = 1e-9                          # tolerancia numérica (en bits) para decidir una violación

CARPETA = "resultados_p35"          # en Colab queda en /content/resultados_p35
os.makedirs(CARPETA, exist_ok=True)

np.set_printoptions(precision=4, suppress=True)
T0 = time.time()
print("Configuración lista. Resultados en:", os.path.abspath(CARPETA))

# %%
# ============================================================
# CELDA 2. Funciones básicas
# ============================================================
# Convención: un estado puro de n qubits es un arreglo numpy de forma (2, 2, ..., 2).
# El eje q corresponde al qubit q. Un subconjunto de qubits se representa con una
# máscara entera: el bit q de la máscara vale 1 si el qubit q pertenece al subconjunto.

def mascara_a_lista(mascara, n):
    """Convierte una máscara entera en la lista ordenada de qubits que contiene."""
    return [q for q in range(n) if (mascara >> q) & 1]


def normalizar(psi):
    """Devuelve el estado normalizado."""
    return psi / np.linalg.norm(psi)


def matriz_A_vs_resto(psi, A):
    """Reordena el estado como matriz M de tamaño 2^|A| x 2^(n-|A|).
    Las filas indexan los qubits de A y las columnas los del complemento.
    Se cumple rho_A = M M^dagger."""
    n = psi.ndim
    resto = [q for q in range(n) if q not in A]
    return np.transpose(psi, list(A) + resto).reshape(2 ** len(A), -1)


def traza_parcial(psi, A):
    """Matriz densidad reducida rho_A = Tr_{complemento de A} |psi><psi|.
    A es una lista de qubits (cualquier subconjunto, en cualquier orden).
    El orden de los factores de rho_A sigue el orden de la lista A."""
    M = matriz_A_vs_resto(psi, A)
    return M @ M.conj().T


def entropia_vn(rho):
    """Entropía de von Neumann en base 2: S = -Tr(rho log2 rho) = -sum_k p_k log2 p_k."""
    p = np.linalg.eigvalsh(rho)
    p = p[p > 1e-14]                 # 0 log 0 = 0
    return float(-(p * np.log2(p)).sum())


def entropia_subconjunto(psi, A):
    """S(A) para un estado puro, calculada con los valores singulares de M (más rápido y estable).
    Los cuadrados de los valores singulares son los autovalores de rho_A."""
    if len(A) == 0 or len(A) == psi.ndim:
        return 0.0
    s = np.linalg.svd(matriz_A_vs_resto(psi, A), compute_uv=False) ** 2
    s = s[s > 1e-14]
    return float(-(s * np.log2(s)).sum())


def tabla_entropias(psi):
    """Arreglo S de longitud 2^n con S[mascara] = S(subconjunto). Incluye S[0] = S[todo] = 0."""
    n = psi.ndim
    S = np.zeros(2 ** n)
    for m in range(1, 2 ** n - 1):
        S[m] = entropia_subconjunto(psi, mascara_a_lista(m, n))
    return S


def info_mutua(S, a, b):
    """I(A:B) = S(A) + S(B) - S(AB) para máscaras disjuntas a y b."""
    return S[a] + S[b] - S[a | b]


# ---------------- Pruebas de verificación ----------------
print("PRUEBA 1. Par de Bell (|00> + |11>)/sqrt(2)")
bell = np.zeros((2, 2)); bell[0, 0] = bell[1, 1] = 1; bell = normalizar(bell)
rho0 = traza_parcial(bell, [0])
print("  rho_0 =\n", rho0)
S0, S1 = entropia_vn(rho0), entropia_vn(traza_parcial(bell, [1]))
print(f"  S(qubit 0) = {S0:.6f}, S(qubit 1) = {S1:.6f}  (esperado: 1 y 1)")
assert np.allclose(rho0, np.eye(2) / 2) and abs(S0 - 1) < 1e-12 and abs(S1 - 1) < 1e-12

print("PRUEBA 2. Traza parcial frente a la definición con la matriz densidad completa (3 qubits, estado aleatorio)")
rng_prueba = np.random.default_rng(SEMILLA + 1)
psi3 = normalizar(rng_prueba.normal(size=(2, 2, 2)) + 1j * rng_prueba.normal(size=(2, 2, 2)))
rho_total = np.einsum("abc,def->abcdef", psi3, psi3.conj())        # |psi><psi| con índices (a b c ; d e f)
rho_02_def = np.einsum("abcdbf->acdf", rho_total).reshape(4, 4)    # suma sobre el qubit 1 (b = e)
rho_02 = traza_parcial(psi3, [0, 2])
print("  diferencia máxima:", np.abs(rho_02 - rho_02_def).max())
assert np.allclose(rho_02, rho_02_def)
assert abs(np.trace(rho_02).real - 1) < 1e-12

print("PRUEBA 3. Entropía por autovalores de rho_A y por valores singulares coinciden")
S_a = entropia_vn(traza_parcial(psi3, [0, 2])); S_b = entropia_subconjunto(psi3, [0, 2])
print(f"  {S_a:.10f} vs {S_b:.10f}")
assert abs(S_a - S_b) < 1e-10

print("PRUEBA 4. Información mutua de un par de Bell: I(0:1) = 1 + 1 - 0 = 2")
S_bell = tabla_entropias(bell)
print("  I(0:1) =", info_mutua(S_bell, 0b01, 0b10))
assert abs(info_mutua(S_bell, 0b01, 0b10) - 2) < 1e-12

print("PRUEBA 5. Estado producto: entropías nulas e información mutua nula")
prod = np.zeros((2, 2, 2)); prod[0, 1, 0] = 1
S_prod = tabla_entropias(prod)
assert np.allclose(S_prod, 0)
print("  todas las entropías son 0: correcto")

print("PRUEBA 6. Pureza global: S(X) = S(complemento de X) en un estado aleatorio de 5 qubits")
psi5 = normalizar(rng_prueba.normal(size=(2,) * 5) + 1j * rng_prueba.normal(size=(2,) * 5))
S5 = tabla_entropias(psi5)
dif = max(abs(S5[m] - S5[(2 ** 5 - 1) ^ m]) for m in range(2 ** 5))
print("  diferencia máxima:", dif)
assert dif < 1e-10
print("Todas las pruebas de la celda 2 pasaron.")

# %%
# ============================================================
# CELDA 3. MMI, subaditividad y subaditividad fuerte
# ============================================================
# Cada qubit recibe una etiqueta 0 (A), 1 (B), 2 (C) o 3 (D = complemento).
# Recorrer las 4^n etiquetas genera todas las ternas ordenadas de subconjuntos disjuntos.
# La información tripartita I3 = I(A:B) + I(A:C) - I(A:BC) es simétrica en A, B y C,
# así que la MMI se evalúa una sola vez por terna no ordenada {A, B, C}.
# MMI:  I(A:BC) >= I(A:B) + I(A:C)   <=>   I3(A:B:C) <= 0.
# Una violación es I3 > 0, y su magnitud (en bits) es el valor de I3.

_cache_ternas = {}

def etiquetas(n):
    """Máscaras de A, B, C y D para todas las 4^n asignaciones de etiquetas (con caché)."""
    if n not in _cache_ternas:
        codigos = np.arange(4 ** n)
        lab = (codigos[:, None] // (4 ** np.arange(n))) % 4         # lab[k, q] = etiqueta del qubit q
        pesos = 2 ** np.arange(n)
        mA, mB, mC, mD = [((lab == e) * pesos).sum(axis=1) for e in range(4)]
        _cache_ternas[n] = (mA, mB, mC, mD)
    return _cache_ternas[n]


def ternas_mmi(n):
    """Ternas no ordenadas {A, B, C} de subconjuntos disjuntos y no vacíos; D puede ser vacío."""
    mA, mB, mC, mD = etiquetas(n)
    sel = (mA > 0) & (mB > 0) & (mC > 0) & (mA < mB) & (mB < mC)
    return mA[sel], mB[sel], mC[sel], mD[sel]


def comprobar_mmi(S, n):
    """Evalúa la MMI en todas las ternas. Devuelve un diccionario con el resumen y el arreglo I3."""
    a, b, c, d = ternas_mmi(n)
    lado_izq = info_mutua(S, a, b | c)                        # I(A:BC)
    lado_der = info_mutua(S, a, b) + info_mutua(S, a, c)      # I(A:B) + I(A:C)
    I3 = lado_der - lado_izq
    viol = I3 > TOL
    k = int(np.argmax(I3))
    return {
        "ternas": len(I3),
        "violaciones": int(viol.sum()),
        "fraccion_violaciones": float(viol.mean()),
        "violacion_max_bits": float(I3[viol].max()) if viol.any() else 0.0,   # solo ternas que superan TOL
        "I3_min": float(I3.min()),
        "peor_terna": (mascara_a_lista(a[k], n), mascara_a_lista(b[k], n), mascara_a_lista(c[k], n)),
        "I3": I3, "D_vacio": d == 0,
    }


def comprobar_sa_ssa(S, n):
    """Controles de corrección, que todo estado cuántico debe cumplir:
    subaditividad      S(A) + S(B) >= S(AB)
    Araki-Lieb         S(AB) >= |S(A) - S(B)|
    subad. fuerte      S(AB) + S(BC) >= S(B) + S(ABC)   (A y C no vacíos, B puede ser vacío)
    Devuelve la holgura mínima de cada desigualdad (debe ser >= -TOL)."""
    mA, mB, mC, _ = etiquetas(n)
    par = (mA > 0) & (mB > 0) & (mC == 0)
    a, b = mA[par], mB[par]
    holg_sa = S[a] + S[b] - S[a | b]
    holg_al = S[a | b] - np.abs(S[a] - S[b])
    tri = (mA > 0) & (mC > 0)
    a, b, c = mA[tri], mB[tri], mC[tri]
    holg_ssa = S[a | b] + S[b | c] - S[b] - S[a | b | c]
    return float(holg_sa.min()), float(holg_al.min()), float(holg_ssa.min())


def perfil_entropia(S, n):
    """Para cada tamaño k = 0..n: media, mínimo y máximo de S(A) sobre los subconjuntos con |A| = k."""
    tam = np.array([bin(m).count("1") for m in range(2 ** n)])
    return pd.DataFrame({
        "k": np.arange(n + 1),
        "S_media": [S[tam == k].mean() for k in range(n + 1)],
        "S_min": [S[tam == k].min() for k in range(n + 1)],
        "S_max": [S[tam == k].max() for k in range(n + 1)],
    })


# ---------------- Pruebas de verificación ----------------
print("PRUEBA 7. Número de ternas no ordenadas: (4^n - 3·3^n + 3·2^n - 1) / 6")
for n in range(3, 9):
    esperado = (4 ** n - 3 * 3 ** n + 3 * 2 ** n - 1) // 6
    obtenido = len(ternas_mmi(n)[0])
    print(f"  n = {n}: {obtenido} ternas (esperado {esperado})")
    assert obtenido == esperado

print("PRUEBA 8. Simetría de I3: para estados puros, I3(A:B:C) = I3(A:B:D) (D no vacío)")
a, b, c, d = ternas_mmi(5)
sel = d > 0
I3_abc = (info_mutua(S5, a, b) + info_mutua(S5, a, c) - info_mutua(S5, a, b | c))[sel]
a2, b2, d2 = a[sel], b[sel], d[sel]
I3_abd = info_mutua(S5, a2, b2) + info_mutua(S5, a2, d2) - info_mutua(S5, a2, b2 | d2)
print("  diferencia máxima:", np.abs(I3_abc - I3_abd).max())
assert np.allclose(I3_abc, I3_abd)

print("PRUEBA 9. Si D es vacío, I3 = 0 exactamente (estado puro en ABC)")
res5 = comprobar_mmi(S5, 5)
print("  |I3| máximo con D vacío:", np.abs(res5["I3"][res5["D_vacio"]]).max())
assert np.allclose(res5["I3"][res5["D_vacio"]], 0)

print("PRUEBA 10. SA, Araki-Lieb y SSA en el estado aleatorio de 5 qubits (holguras >= 0)")
print("  holguras mínimas:", comprobar_sa_ssa(S5, 5))
assert min(comprobar_sa_ssa(S5, 5)) > -TOL
print("Todas las pruebas de la celda 3 pasaron.")

# %%
# ============================================================
# CELDA 4. Familias de estados
# ============================================================

def bits_base(n):
    """bits[x, q] = valor del qubit q en el estado de la base computacional de índice x.
    El qubit 0 es el bit más significativo, en coherencia con reshape((2,)*n)."""
    x = np.arange(2 ** n)
    return (x[:, None] >> (n - 1 - np.arange(n))) & 1


def estado_ghz(n):
    """(|0...0> + |1...1>) / sqrt(2)."""
    v = np.zeros(2 ** n); v[0] = v[-1] = 1
    return normalizar(v).reshape((2,) * n)


def estado_w(n):
    """(|10...0> + |01...0> + ... + |0...01>) / sqrt(n)."""
    v = np.zeros(2 ** n)
    for q in range(n):
        v[1 << (n - 1 - q)] = 1
    return normalizar(v).reshape((2,) * n)


def estado_haar(n, rng):
    """Estado aleatorio con la medida de Haar: vector gaussiano complejo normalizado."""
    v = rng.normal(size=2 ** n) + 1j * rng.normal(size=2 ** n)
    return normalizar(v).reshape((2,) * n)


def estado_grafo(n, aristas):
    """|G> = prod_{(i,j) en aristas} CZ_ij |+>^n.
    Cada CZ multiplica por -1 las componentes con x_i = x_j = 1."""
    b = bits_base(n)
    fase = np.zeros(2 ** n, dtype=int)
    for i, j in aristas:
        fase += b[:, i] * b[:, j]
    return ((-1.0) ** fase / 2 ** (n / 2)).reshape((2,) * n)


def aristas_anillo(n):
    return [(i, (i + 1) % n) for i in range(n)]

def aristas_estrella(n):
    return [(0, i) for i in range(1, n)]

def aristas_completo(n):
    return list(itertools.combinations(range(n), 2))


def rango_gf2(M):
    """Rango de una matriz binaria sobre el cuerpo GF(2) (eliminación gaussiana módulo 2)."""
    M = M.copy() % 2
    r = 0
    filas, cols = M.shape
    for c in range(cols):
        piv = [f for f in range(r, filas) if M[f, c]]
        if not piv:
            continue
        M[[r, piv[0]]] = M[[piv[0], r]]
        for f in range(filas):
            if f != r and M[f, c]:
                M[f] ^= M[r]
        r += 1
        if r == filas:
            break
    return r


# ---------------- Pruebas de verificación ----------------
print("PRUEBA 11. Normas y entropías analíticas")
for n in (4, 6):
    S_g = tabla_entropias(estado_ghz(n))
    assert np.allclose(S_g[1:-1], 1)                       # GHZ: S = 1 en todo subconjunto propio
    S_w = tabla_entropias(estado_w(n))
    h = lambda p: -p * np.log2(p) - (1 - p) * np.log2(1 - p)
    for m in range(1, 2 ** n - 1):                         # W: S(A) = h(|A|/n)
        assert abs(S_w[m] - h(bin(m).count("1") / n)) < 1e-10
print("  GHZ: S = 1 en todo subconjunto propio. W: S(A) = h(|A|/n). Correcto.")

print("PRUEBA 12. Estados de grafo: S(A) = rango_GF2 de la submatriz de adyacencia Gamma[A, complemento]")
for nombre, ar in [("anillo", aristas_anillo(6)), ("estrella", aristas_estrella(6)), ("completo", aristas_completo(6))]:
    G = np.zeros((6, 6), dtype=int)
    for i, j in ar:
        G[i, j] = G[j, i] = 1
    S_gr = tabla_entropias(estado_grafo(6, ar))
    for m in range(1, 2 ** 6 - 1):
        A = mascara_a_lista(m, 6); B = [q for q in range(6) if q not in A]
        assert abs(S_gr[m] - rango_gf2(G[np.ix_(A, B)])) < 1e-9
    print(f"  {nombre}: coincide con la fórmula de rango en los 62 subconjuntos propios.")
print("Todas las pruebas de la celda 4 pasaron.")

# %%
# ============================================================
# CELDA 5. Tensor perfecto de 6 qubits: estado AME(6,2)
# ============================================================
# Construcción explícita como estado de grafo "rueda": el qubit 0 es el centro, unido a los
# qubits 1..5, que a su vez forman un pentágono (anillo de 5). El pentágono solo es el estado
# AME(5,2) asociado al código [[5,1,3]]; el centro añade el sexto índice del tensor.
# Se verifica numéricamente que cumple la definición; la equivalencia exacta con el tensor
# concreto usado por Pastawski et al. (2015) se toma de la literatura (ver la explicación).

aristas_rueda = [(0, i) for i in range(1, 6)] + [(i, i % 5 + 1) for i in range(1, 6)]
ame6 = estado_grafo(6, aristas_rueda)
S_ame6 = tabla_entropias(ame6)

print("VERIFICACIÓN AME(6,2)")
tres = [m for m in range(2 ** 6) if bin(m).count("1") == 3]
print("  S en las 20 biparticiones 3|3:", np.round(S_ame6[tres], 10))
assert np.allclose(S_ame6[tres], 3)
for m in range(1, 2 ** 6 - 1):                       # tensor perfecto: S(X) = min(|X|, 6 - |X|)
    k = bin(m).count("1")
    assert abs(S_ame6[m] - min(k, 6 - k)) < 1e-10
print("  Toda bipartición 3|3 tiene S = 3 y todo subconjunto cumple S(X) = min(|X|, 6-|X|).")

# Propiedad de tensor perfecto (isometría): para cada partición 3|3, la matriz 8x8 M_{X, X^c},
# multiplicada por sqrt(8), es unitaria.
for m in tres:
    U = np.sqrt(8) * matriz_A_vs_resto(ame6, mascara_a_lista(m, 6))
    assert np.allclose(U @ U.conj().T, np.eye(8))
print("  sqrt(8) M_{X,X^c} es unitaria para las 20 particiones 3|3: tensor perfecto verificado.")

# Control adicional: el pentágono es AME(5,2) (toda bipartición 2|3 con S = 2)
S_c5 = tabla_entropias(estado_grafo(5, aristas_anillo(5)))
assert all(abs(S_c5[m] - min(bin(m).count("1"), 5 - bin(m).count("1"))) < 1e-10 for m in range(1, 31))
print("  Control: el anillo de 5 qubits es AME(5,2).")

# %%
# ============================================================
# CELDA 6. Análisis de todas las familias
# ============================================================

def medidas_integracion(S, n):
    """Aproximaciones a la integración sobre todas las biparticiones X | X^c:
    E_min  = min_X S(X)                         (medida literal)
    E_norm = min_X S(X) / min(|X|, n - |X|)     (normalizada; vale 1 solo para estados AME)"""
    ms = np.arange(1, 2 ** n - 1)
    k = np.array([bin(m).count("1") for m in ms])
    return float(S[ms].min()), float((S[ms] / np.minimum(k, n - k)).min())


def distancia_tensor_perfecto(S, n):
    """max_X |S(X) - min(|X|, n-|X|)|: vale 0 exactamente para un estado AME(n,2)."""
    ms = np.arange(1, 2 ** n - 1)
    k = np.array([bin(m).count("1") for m in ms])
    return float(np.abs(S[ms] - np.minimum(k, n - k)).max())


def analizar(psi, familia, muestra=0):
    n = psi.ndim
    S = tabla_entropias(psi)
    r = comprobar_mmi(S, n)
    sa, al, ssa = comprobar_sa_ssa(S, n)
    emin, enorm = medidas_integracion(S, n)
    fila = {
        "familia": familia, "n": n, "muestra": muestra,
        "ternas": r["ternas"], "violaciones_MMI": r["violaciones"],
        "fraccion_violaciones": r["fraccion_violaciones"],
        "violacion_max_bits": r["violacion_max_bits"],
        "peor_terna_ABC": str(r["peor_terna"]) if r["violaciones"] else "",
        "holgura_min_SA": sa, "holgura_min_ArakiLieb": al, "holgura_min_SSA": ssa,
        "E_min": emin, "E_norm": enorm, "dist_tensor_perfecto": distancia_tensor_perfecto(S, n),
    }
    perfil = perfil_entropia(S, n).assign(familia=familia, n=n, muestra=muestra)
    return fila, perfil


filas, perfiles = [], []
for n in range(N_MIN, N_MAX + 1):
    estados = [("GHZ", 0, estado_ghz(n)), ("W", 0, estado_w(n)),
               ("Grafo anillo", 0, estado_grafo(n, aristas_anillo(n))),
               ("Grafo estrella", 0, estado_grafo(n, aristas_estrella(n))),
               ("Grafo completo", 0, estado_grafo(n, aristas_completo(n)))]
    rng_n = np.random.default_rng(SEMILLA + 100 * n)          # semilla propia por cada n
    estados += [("Haar", s, estado_haar(n, rng_n)) for s in range(MUESTRAS_HAAR)]
    for familia, s, psi in estados:
        f, p = analizar(psi, familia, s)
        filas.append(f); perfiles.append(p)
f, p = analizar(ame6, "AME(6,2)")
filas.append(f); perfiles.append(p)

tabla = pd.DataFrame(filas)
tabla_perfiles = pd.concat(perfiles, ignore_index=True)

# Control global: SA, Araki-Lieb y SSA deben cumplirse en todos los estados
peor = tabla[["holgura_min_SA", "holgura_min_ArakiLieb", "holgura_min_SSA"]].min().min()
print(f"Holgura mínima de SA, Araki-Lieb y SSA en todos los estados: {peor:.2e}")
assert peor > -TOL, "Error: alguna desigualdad válida para todo estado cuántico aparece violada."

# Comprobación de los resultados conocidos
ghz4 = tabla[(tabla.familia == "GHZ") & (tabla.n == 4)].iloc[0]
print(f"GHZ de 4 qubits: {ghz4.violaciones_MMI} violaciones de {ghz4.ternas}, máxima = {ghz4.violacion_max_bits:.6f} bits")
assert ghz4.violaciones_MMI > 0 and abs(ghz4.violacion_max_bits - 1) < 1e-9
ame = tabla[tabla.familia == "AME(6,2)"].iloc[0]
print(f"AME(6,2): {ame.violaciones_MMI} violaciones de {ame.ternas}, I3 mínimo cumple MMI")
assert ame.violaciones_MMI == 0

# Resumen por familia y n (la familia Haar se resume con media y máximo sobre las muestras)
resumen = (tabla.groupby(["familia", "n"], sort=False)
           .agg(muestras=("muestra", "count"), ternas=("ternas", "first"),
                violaciones_media=("violaciones_MMI", "mean"),
                fraccion_media=("fraccion_violaciones", "mean"),
                fraccion_max=("fraccion_violaciones", "max"),
                violacion_max_bits=("violacion_max_bits", "max"),
                E_min=("E_min", "mean"), E_norm=("E_norm", "mean"))
           .reset_index())
pd.set_option("display.width", 160); pd.set_option("display.max_columns", 20)
print(resumen.round(4).to_string(index=False))

tabla.to_csv(f"{CARPETA}/tabla_estados.csv", index=False)
resumen.to_csv(f"{CARPETA}/resumen_familias.csv", index=False)
tabla_perfiles.to_csv(f"{CARPETA}/perfiles_entropia.csv", index=False)
print("CSV guardados en", CARPETA)

# %%
# ============================================================
# CELDA 7. Gráficas: violaciones por familia y perfiles de entropía
# ============================================================
familias = ["GHZ", "W", "Grafo anillo", "Grafo estrella", "Grafo completo", "Haar"]
colores = {"GHZ": "#d1495b", "W": "#edae49", "Grafo anillo": "#00798c", "Grafo estrella": "#8d6a9f",
           "Grafo completo": "#c97b84", "Haar": "#30638e", "AME(6,2)": "#2a9d3f"}
ns = list(range(N_MIN, N_MAX + 1))

fig, ejes = plt.subplots(1, 2, figsize=(14, 4.8))
ancho = 0.8 / len(ns)
for panel, (col, titulo) in enumerate([("fraccion_media", "Fracción de ternas que violan la MMI"),
                                       ("violacion_max_bits", "Violación máxima de la MMI (bits)")]):
    ax = ejes[panel]
    for j, n in enumerate(ns):
        alturas = [resumen[(resumen.familia == fa) & (resumen.n == n)][col].values[0] for fa in familias]
        ax.bar(np.arange(len(familias)) + (j - (len(ns) - 1) / 2) * ancho, alturas, ancho,
               label=f"n = {n}", color=plt.cm.viridis(j / (len(ns) - 1)))
    x_ame = len(familias)
    ax.bar(x_ame, resumen[resumen.familia == "AME(6,2)"][col].values[0], ancho, color=colores["AME(6,2)"])
    ax.set_xticks(list(range(len(familias))) + [x_ame])
    ax.set_xticklabels(familias + ["AME(6,2)"], rotation=25, ha="right")
    ax.set_title(titulo); ax.grid(axis="y", alpha=0.3)
    # Las familias sin violaciones se marcan con "0" para distinguirlas de una barra ausente
    for i, fa in enumerate(familias + ["AME(6,2)"]):
        if resumen[resumen.familia == fa][col].max() == 0:
            ax.text(i, 0.02 * ax.get_ylim()[1], "0", ha="center", va="bottom", fontsize=11,
                    color=colores.get(fa, "k"), fontweight="normal")
ejes[0].legend(title="qubits", fontsize=8)
plt.tight_layout(); plt.savefig(f"{CARPETA}/violaciones_mmi.png", dpi=150); plt.show()

fig, ejes = plt.subplots(1, len(ns), figsize=(4 * len(ns), 4.4), sharey=True)
estilo = {"GHZ": ("o", "-", 7), "Grafo estrella": ("x", "--", 7), "Grafo completo": ("+", ":", 9)}
for ax, n in zip(ejes, ns):
    k = np.arange(n + 1)
    ax.plot(k, np.minimum(k, n - k), "k--", lw=1, label="máximo min(k, n−k)")
    for fa in familias:
        sub = tabla_perfiles[(tabla_perfiles.familia == fa) & (tabla_perfiles.n == n)]
        media = sub.groupby("k").S_media.mean()
        marca, linea, tam = estilo.get(fa, ("o", "-", 3))
        ax.plot(media.index, media.values, marker=marca, ls=linea, ms=tam, color=colores[fa], label=fa)
    if n == 6:
        sub = tabla_perfiles[tabla_perfiles.familia == "AME(6,2)"]
        ax.plot(sub.k, sub.S_media, "s-", ms=5, color=colores["AME(6,2)"], label="AME(6,2)")
    ax.set_title(f"n = {n}"); ax.set_xlabel("tamaño del subsistema |A|"); ax.grid(alpha=0.3)
ejes[0].set_ylabel("S(|A|) promedio (bits)")
manijas, etiq = ejes[2].get_legend_handles_labels()
fig.legend(manijas, etiq, loc="upper center", ncol=8, fontsize=9, bbox_to_anchor=(0.5, 1.0))
fig.suptitle("Perfil de entropía (GHZ, estrella y grafo completo coinciden: la curva plana en S = 1)",
             y=0.905, fontsize=10)
plt.tight_layout(rect=(0, 0, 1, 0.88)); plt.savefig(f"{CARPETA}/perfiles_entropia.png", dpi=150); plt.show()

# %%
# ============================================================
# CELDA 8. Regla de combinación: maximizar una aproximación a la integración
# ============================================================
# Circuito parametrizado sobre |0...0>:
#   L capas de [ RY(theta) y RZ(phi) en cada qubit ; CZ en todos los pares vecinos del anillo ]
#   + una capa final de rotaciones.   Número de parámetros: 2 n (L + 1).
# Dos medidas de integración (ver la explicación):
#   literal:     E_min  = min_X S(X)
#   normalizada: E_norm = min_X S(X) / min(|X|, n - |X|)
# El mínimo es una función no diferenciable; se optimiza un "mínimo suave" (softmin) con L-BFGS-B
# y después se reporta el mínimo exacto.

CAPAS = {4: 3, 5: 3, 6: 6}          # n = 6 necesita más capas para acercarse al máximo
INICIOS = 6                         # puntos iniciales aleatorios por n y por medida
BETA = 25.0                       # dureza del softmin (en 1/bit)


def ry(t):
    c, s = np.cos(t / 2), np.sin(t / 2)
    return np.array([[c, -s], [s, c]])

def rz(p):
    return np.diag([np.exp(-1j * p / 2), np.exp(1j * p / 2)])

def aplicar_1q(psi, U, q):
    return np.moveaxis(np.tensordot(U, psi, axes=([1], [q])), 0, q)

_fase_cz = {}
def fase_cz_anillo(n):
    if n not in _fase_cz:
        b = bits_base(n)
        _fase_cz[n] = ((-1.0) ** sum(b[:, i] * b[:, j] for i, j in aristas_anillo(n))).reshape((2,) * n)
    return _fase_cz[n]

def circuito(params, n, L):
    psi = np.zeros((2,) * n, dtype=complex); psi[(0,) * n] = 1
    p = params.reshape(L + 1, n, 2)
    for capa in range(L + 1):
        for q in range(n):
            psi = aplicar_1q(psi, rz(p[capa, q, 1]) @ ry(p[capa, q, 0]), q)
        if capa < L:
            psi = psi * fase_cz_anillo(n)
    return psi

def biparticiones(n):
    """Una máscara por bipartición: los subconjuntos propios que contienen al qubit 0."""
    return [m for m in range(1, 2 ** n - 1) if m & 1]

def valores_biparticion(psi, normalizada):
    n = psi.ndim
    vals = []
    for m in biparticiones(n):
        A = mascara_a_lista(m, n)
        s = entropia_subconjunto(psi, A)
        vals.append(s / min(len(A), n - len(A)) if normalizada else s)
    return np.array(vals)

def objetivo(params, n, L, normalizada):
    v = valores_biparticion(circuito(params, n, L), normalizada)
    vmin = v.min()
    softmin = vmin - np.log(np.exp(-BETA * (v - vmin)).sum()) / BETA
    return -softmin

resultados_opt, estados_opt = [], {}
t_opt = time.time()
for medida, normalizada in [("literal E_min", False), ("normalizada E_norm", True)]:
    for n in (4, 5, 6):
        L = CAPAS[n]
        rng_opt = np.random.default_rng(SEMILLA + 1000 * n + (7 if normalizada else 0))
        for inicio in range(INICIOS):
            x0 = rng_opt.uniform(0, 2 * np.pi, size=2 * n * (L + 1))
            sol = minimize(objetivo, x0, args=(n, L, normalizada), method="L-BFGS-B",
                           options={"maxiter": 600})
            psi = circuito(sol.x, n, L)
            fila, _ = analizar(psi, f"opt {medida}", inicio)
            fila.update({"medida": medida, "inicio": inicio, "capas": L})
            resultados_opt.append(fila)
            estados_opt[(medida, n, inicio)] = psi
print(f"Optimización terminada en {time.time() - t_opt:.1f} s")

tabla_opt = pd.DataFrame(resultados_opt)
cols = ["medida", "n", "inicio", "E_min", "E_norm", "dist_tensor_perfecto",
        "violaciones_MMI", "fraccion_violaciones", "violacion_max_bits"]
print(tabla_opt[cols].round(4).to_string(index=False))
tabla_opt.to_csv(f"{CARPETA}/optimizacion_integracion.csv", index=False)

# %%
# ============================================================
# CELDA 9. Resultados de la optimización
# ============================================================
# Referencias: GHZ y AME del mismo n, evaluados con las mismas medidas
ref = {}
for n in (4, 5, 6):
    ref[("GHZ", n)] = medidas_integracion(tabla_entropias(estado_ghz(n)), n)
ref[("AME", 5)] = medidas_integracion(S_c5, 5)
ref[("AME", 6)] = medidas_integracion(S_ame6, 6)
print("Referencias (E_min, E_norm):", {k: tuple(round(v, 4) for v in val) for k, val in ref.items()})

mejor = (tabla_opt.sort_values("E_norm", ascending=False)
         .groupby(["medida", "n"]).head(1).sort_values(["medida", "n"]))
print("\nMejor estado de cada (medida, n), ordenado por E_norm:")
print(mejor[cols].round(4).to_string(index=False))

resumen_opt = (tabla_opt.groupby(["medida", "n"])
               .agg(E_min_max=("E_min", "max"), E_norm_max=("E_norm", "max"),
                    inicios_que_violan_MMI=("violaciones_MMI", lambda v: int((v > 0).sum())),
                    inicios=("inicio", "count"),
                    dist_tensor_perfecto_min=("dist_tensor_perfecto", "min"))
               .reset_index())
print("\nResumen por medida y n:")
print(resumen_opt.round(4).to_string(index=False))
resumen_opt.to_csv(f"{CARPETA}/resumen_optimizacion.csv", index=False)

# Gráfica: E_norm alcanzado en cada inicio, con referencias GHZ y AME del mismo n.
# Marcador relleno = el estado cumple la MMI; cruz roja = la viola.
fig, ejes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
rng_jit = np.random.default_rng(SEMILLA)
for ax, medida in zip(ejes, ["literal E_min", "normalizada E_norm"]):
    sub = tabla_opt[tabla_opt.medida == medida]
    x = sub.n + rng_jit.uniform(-0.12, 0.12, size=len(sub))
    cumple = sub.violaciones_MMI.values == 0
    ax.scatter(x[cumple], sub.E_norm[cumple], s=45, color="#30638e", label="estado optimizado, cumple MMI")
    ax.scatter(x[~cumple], sub.E_norm[~cumple], s=60, marker="x", color="#d1495b", label="estado optimizado, viola MMI")
    for n in (4, 5, 6):
        ax.hlines(ref[("GHZ", n)][1], n - 0.3, n + 0.3, colors="#d1495b", linestyles=":", lw=2)
        if ("AME", n) in ref:
            ax.hlines(ref[("AME", n)][1], n - 0.3, n + 0.3, colors="#2a9d3f", lw=2)
    ax.plot([], [], ":", color="#d1495b", lw=2, label="GHZ (referencia)")
    ax.plot([], [], "-", color="#2a9d3f", lw=2, label="AME (referencia, n = 5 y 6)")
    ax.set_xticks([4, 5, 6]); ax.set_xlabel("número de qubits n")
    ax.set_title(f"Optimizando la medida {medida}"); ax.grid(alpha=0.3)
ejes[0].set_ylabel("E_norm del estado (1 = tensor perfecto)")
ejes[1].legend(fontsize=8, loc="lower left")
plt.tight_layout(); plt.savefig(f"{CARPETA}/optimizacion_integracion.png", dpi=150); plt.show()

print(f"\nTiempo total del notebook: {time.time() - T0:.1f} s")
