#pylint:disable=W0104
"""Application de la recherche directe projetée avec backtracking curviligne à HS21.

HS21 : min 0.01 x1^2 + x2^2 - 100
       s.c. 10 x1 - x2 >= 10,  2 <= x1 <= 50,  -50 <= x2 <= 50     (X = {Ax <= b}, polyèdre)
Solution connue : x* = (2, 0), f* = -99.96.   Point de départ : (10, 10).
Le projecteur sur X est la projection euclidienne (QP résolu par Hildreth) de mads_linear.py.
"""
import numpy as np

from mads_linear import in_X, mads_linear, project_l2


# ---------- Directions du Poll ----------
def directions_poll(n, rng):
    """Base orthonormale aléatoire Q, puis ensemble générateur positif {±q_i}."""
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    return np.hstack([Q, -Q]).T  # 2n directions (lignes)


# ---------- Algorithme (code fourni, inchangé) ----------
def rdp_curviligne(f, proj, x0, delta0=1.0, tol=1e-8, max_eval=5000,
                   theta=0.5, gamma=2.0, delta_max=10.0, c_dec=1e-4,
                   max_backtrack=5, seed=0):
    rng = np.random.default_rng(seed)
    x = proj(np.asarray(x0, dtype=float))          # Initialisation
    fx = f(x)
    n_eval, delta = 1, delta0
    historique = [(n_eval, fx)]

    while delta >= tol and n_eval < max_eval:      # Arrêt ?
        succes = False
        for d in directions_poll(len(x), rng):     # Poll
            alpha = delta
            for _ in range(max_backtrack + 1):     # Backtracking sur α
                if n_eval >= max_eval:
                    break
                y = proj(x + alpha * d)            # Arc admissible
                fy = f(y)
                n_eval += 1
                if fy < fx - c_dec * delta**2:     # Décroissance suffisante ?
                    x, fx, succes = y, fy, True
                    break
                alpha *= theta
            if succes or n_eval >= max_eval:
                break
        delta = min(gamma * delta, delta_max) if succes else theta * delta
        historique.append((n_eval, fx))

    return x, fx, n_eval, historique


# ---------- HS21 ----------
if __name__ == "__main__":
    A = np.array([[-10, 1], [-1, 0], [1, 0], [0, -1], [0, 1]], float)
    b = np.array([-10, -2, 50, 50, 50], float)
    f = lambda x: 0.01 * x[0] ** 2 + x[1] ** 2 - 100.0
    proj = lambda x: project_l2(x, A, b)
    x_ref, f_ref = np.array([2.0, 0.0]), -99.96
    x0 = [10.0, 10.0]

    print(f"HS21  f* = {f_ref}  x* = {x_ref}")
    print("\nRDP curviligne (projection L2 sur X) :")
    print(f"{'seed':>4s}  {'f trouvé':>14s}  {'f - f*':>10s}  {'||x-x*||':>9s}  {'évals':>6s}  dans X")
    for seed in range(5):
        x, fx, ne, hist = rdp_curviligne(f, proj, x0, seed=seed)
        print(f"{seed:4d}  {fx:14.8f}  {fx - f_ref:10.2e}  {np.linalg.norm(x - x_ref):9.2e}  {ne:6d}  {in_X(x, A, b)}")

    print("\nRéférence : mads_linear (stratégie L2, même budget 5000) :")
    for seed in range(5):
        r = mads_linear(f, x0, A, b, strategy="L2", eps_stop=1e-8, max_evals=5000, seed=seed)
        print(f"{seed:4d}  {r.f:14.8f}  {r.f - f_ref:10.2e}  {np.linalg.norm(r.x - x_ref):9.2e}  {r.n_evals:6d}  {in_X(r.x, A, b)}")
