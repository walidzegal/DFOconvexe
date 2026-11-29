"""HS21 résolu par la recherche directe projetée curviligne de rdp_curviligne.py.

HS21 : min 0.01 x1^2 + x2^2 - 100
       s.c. 10 x1 - x2 >= 10,  2 <= x1 <= 50,  -50 <= x2 <= 50     (X = {x : A x <= b})
Solution connue : x* = (2, 0), f* = -99.96.   Point de départ : (10, 10).

Le fichier rdp_curviligne.py (algorithme inchangé) doit se trouver dans le même dossier.
On y ajoute seulement le projecteur sur le polyèdre X : projection euclidienne
min 1/2 ||x - t||^2 s.c. A x <= b, résolue par la méthode duale de Hildreth.
"""
import math

import numpy as np

from rdp_curviligne import rdp_curviligne


# ---------- Problème HS21 ----------
def f_hs21(x):
    return 0.01 * x[0] ** 2 + x[1] ** 2 - 100.0


# X = {x : A x <= b}
#   10 x1 - x2 >= 10  ->  -10 x1 + x2 <= -10
#   2 <= x1 <= 50     ->  -x1 <= -2 ,  x1 <= 50
#   -50 <= x2 <= 50   ->  -x2 <= 50 ,  x2 <= 50
A_HS21 = np.array([[-10.0, 1.0],
                   [-1.0, 0.0],
                   [1.0, 0.0],
                   [0.0, -1.0],
                   [0.0, 1.0]])
B_HS21 = np.array([-10.0, -2.0, 50.0, 50.0, 50.0])

X0_HS21 = np.array([10.0, 10.0])
X_STAR = np.array([2.0, 0.0])
F_STAR = -99.96


def dans_X(x, tol=1e-9):
    """x appartient à X (à une tolérance près)."""
    return bool(np.all(A_HS21 @ x <= B_HS21 + tol))


# ---------- Projecteur sur le polyèdre {A x <= b} ----------
def proj_polyedre(t, A=A_HS21, b=B_HS21, tol=1e-13, max_sweeps=5000):
    """Projection euclidienne de t sur {x : A x <= b} (Hildreth : x = t - A^T lam, lam >= 0)."""
    if np.all(A @ t <= b):
        return t.copy()
    m = A.shape[0]
    lam = np.zeros(m)
    x = np.asarray(t, dtype=float).copy()
    rn2 = np.einsum("ij,ij->i", A, A)
    for _ in range(max_sweeps):
        biggest = 0.0
        for i in range(m):
            if rn2[i] == 0.0:
                continue
            new = max(0.0, lam[i] + (A[i] @ x - b[i]) / rn2[i])
            d = new - lam[i]
            if d != 0.0:
                x -= d * A[i]
                lam[i] = new
                biggest = max(biggest, abs(d) * math.sqrt(rn2[i]))
        if biggest < tol:
            break
    return x


# ---------- Exécution sur HS21 ----------
if __name__ == "__main__":
    print(f"HS21  f* = {F_STAR}  x* = {X_STAR}  x0 = {X0_HS21}")
    print(f"{'seed':>4s}  {'f trouvé':>14s}  {'f - f*':>10s}  {'||x-x*||':>9s}  {'évals':>6s}  dans X")
    for seed in range(5):
        x, fx, n_eval, hist = rdp_curviligne(f_hs21, proj_polyedre, X0_HS21, seed=seed)
        print(f"{seed:4d}  {fx:14.8f}  {fx - F_STAR:10.2e}  "
              f"{np.linalg.norm(x - X_STAR):9.2e}  {n_eval:6d}  {dans_X(x)}")
