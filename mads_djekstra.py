"""
mads.py -- Implémentation compacte de MADS (Mesh Adaptive Direct Search)
pour l'optimisation de boîte noire sans dérivées.

    min f(x)   s.t.  lb <= x <= ub,  c_j(x) <= 0,  x dans C (convexe, via projection)

Caractéristiques
- Maillage de taille Δm = 4^(-l), taille de sondage Δp = 2^(-l) (Δp >= Δm)
- Directions de sondage OrthoMADS (Householder + séquence de Halton), 2n directions
- Étape de recherche (search) curviligne : chemin x(a) = P_C(xc + a*d), avec d la
  dernière direction de succès ou un gradient estimé par régression sur le cache
- Barrière extrême pour les contraintes (points non réalisables rejetés)
- Projection optionnelle sur un ensemble convexe (project(x) -> x_proj),
  appliquée aux points d'essai, puis réalignée sur le maillage
- Cache des évaluations (aucune réévaluation d'un même point)
- Sondage opportuniste, avec ordonnancement par la dernière direction réussie

Référence : Audet & Dennis (2006), Abramson et al. (2009) pour OrthoMADS.

Exemple :
    import numpy as np
    from mads import mads
    f = lambda x: np.sum((x - 1.0) ** 2)
    res = mads(f, x0=np.zeros(5), lb=-5, ub=5)
    print(res.x, res.f, res.nfev)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np


# ----------------------------------------------------------------------
# Séquence de Halton
# ----------------------------------------------------------------------
def _first_primes(n: int) -> list[int]:
    primes: list[int] = []
    c = 2
    while len(primes) < n:
        if all(c % p for p in primes):
            primes.append(c)
        c += 1
    return primes


def _halton(index: int, base: int) -> float:
    f, r, i = 1.0, 0.0, index
    while i > 0:
        f /= base
        r += f * (i % base)
        i //= base
    return r


# ----------------------------------------------------------------------
# Résultat
# ----------------------------------------------------------------------
@dataclass
class MadsResult:
    x: np.ndarray
    f: float
    nfev: int
    niter: int
    success: bool
    message: str
    mesh_size: float
    history: list = field(default_factory=list)  # (nfev, f_best)
    n_feas_evals: int = 0      # évaluations de la violation h(x) en phase linéaire
    feas_found: bool = True    # un point réalisable a-t-il été trouvé ?


# ----------------------------------------------------------------------
# MADS
# ----------------------------------------------------------------------
def mads(
    f: Callable[[np.ndarray], float],
    x0: Sequence[float],
    lb: Optional[Sequence[float] | float] = None,
    ub: Optional[Sequence[float] | float] = None,
    constraints: Optional[Sequence[Callable[[np.ndarray], float]]] = None,
    project: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    max_eval: int = 2000,
    mesh_tol: float = 1e-10,
    init_mesh_exp: int = 0,
    opportunistic: bool = True,
    use_search: bool = False,
    curvilinear_poll: bool = True,
    linear_first: bool = True,
    max_feas_eval: int = 2000,
    seed: Optional[int] = None,
    verbose: bool = False,
) -> MadsResult:
    """
    Paramètres
    ----------
    f           : fonction objectif (boîte noire), retourne un float
    x0          : point de départ (doit être réalisable, ou sera projeté)
    lb, ub      : bornes (scalaires ou vecteurs), None = non borné
    constraints : liste de c_j avec c_j(x) <= 0 (barrière extrême)
    project     : projection sur un ensemble convexe C (optionnel)
    max_eval    : budget d'évaluations de f
    mesh_tol    : arrêt lorsque la taille de maillage Δm < mesh_tol
    init_mesh_exp : l0 ; Δm0 = 4^(-l0)
    opportunistic : arrêt du sondage au premier succès
    use_search  : étape de search curviligne (désactivée par défaut)
    curvilinear_poll : après un succès du poll, prolonge le long de la courbe
                  P_C(xc + a*d) (expansion a = 1, 2, 4, ...)
    linear_first : si x0 n'est pas réalisable, phase 1 « mads_linear » : sondage
                  linéaire (sans projection) qui minimise la violation h(x) jusqu'à
                  obtenir un point réalisable ; ensuite phase 2 (poll curviligne) sur f.
                  Si False, x0 est projeté sur C ∩ [lb, ub] par Dykstra (les contraintes
                  c_j éventuelles ne sont pas prises en compte par cette projection).
    max_feas_eval : budget d'évaluations de h(x) pour la phase 1
    seed        : graine pour le décalage de la séquence de Halton
    """
    x0 = np.asarray(x0, dtype=float).copy()
    n = x0.size
    rng = np.random.default_rng(seed)

    lb_a = np.full(n, -np.inf) if lb is None else np.broadcast_to(np.asarray(lb, float), (n,)).copy()
    ub_a = np.full(n, np.inf) if ub is None else np.broadcast_to(np.asarray(ub, float), (n,)).copy()
    constraints = list(constraints) if constraints else []

    # Échelle par variable : le maillage vit dans l'espace normalisé z = (x - x0)/scale
    width = ub_a - lb_a
    scale = np.where(np.isfinite(width) & (width > 0), width / 10.0,
                     np.maximum(np.abs(x0), 1.0))
    # Δ0 ~ 10 % de la largeur des bornes (ou de |x0|)

    cache: dict[tuple, float] = {}
    nfev = 0
    inf = float("inf")

    def feasible(x: np.ndarray) -> bool:
        if np.any(x < lb_a) or np.any(x > ub_a):
            return False
        if project is not None:
            # x appartient à C ssi la projection le laisse (quasi) inchangé
            px = np.asarray(project(x), float)
            if np.linalg.norm(px - x) > 1e-12 * (1.0 + np.linalg.norm(x)):
                return False
        return all(c(x) <= 0.0 for c in constraints)

    def violation(x: np.ndarray) -> float:
        """Violation h(x) >= 0 (bornes, contraintes, distance à C) ; 0 si réalisable."""
        v2 = float(np.sum(np.maximum(lb_a - x, 0.0) ** 2 + np.maximum(x - ub_a, 0.0) ** 2))
        for c in constraints:
            v2 += max(float(c(x)), 0.0) ** 2
        if project is not None:
            v2 += float(np.sum((np.asarray(project(x), float) - x) ** 2))
        return v2 ** 0.5

    def evaluate(x: np.ndarray) -> float:
        """Évalue f(x) avec barrière extrême et cache ; +inf si non réalisable."""
        nonlocal nfev
        key = tuple(np.round(x, 14))
        if key in cache:
            return cache[key]
        if not feasible(x):
            cache[key] = inf
            return inf
        nfev += 1
        try:
            val = float(f(x))
        except Exception:
            val = inf
        if not np.isfinite(val):
            val = inf
        cache[key] = val
        return val

    def to_mesh(x: np.ndarray, x_base: np.ndarray, dm: float) -> np.ndarray:
        """Arrondit x sur le maillage ancré en x_base (en coordonnées normalisées)."""
        z = (x - x_base) / (scale * dm)
        return x_base + np.round(z) * scale * dm

    def make_trial(xc: np.ndarray, d: np.ndarray, dm: float) -> np.ndarray:
        xt = xc + dm * scale * d
        if project is not None:
            xt = to_mesh(np.asarray(project(xt), float), xc, dm)
        return xt

    def curvilinear_search(xc_, fc_, d, dm_):
        """
        Recherche curviligne le long de x(a) = P_C(xc + a*dm*scale*d), a > 0.
        Sans projection, c'est une recherche linéaire ; avec projection, le chemin
        se courbe en longeant la frontière de C. Expansion a = 1, 2, 4, ... tant que
        f décroît ; si a = 1 échoue, repli a = 1/2, 1/4.
        """
        best_x, best_f = None, fc_
        a, max_exp = 1.0, 8
        for _ in range(max_exp):
            if nfev >= max_eval:
                break
            xt = make_trial(xc_, a * d, dm_)
            if np.array_equal(xt, xc_):
                break
            ft = evaluate(xt)
            if ft < best_f:
                best_x, best_f = xt, ft
                a *= 2.0
            else:
                break
        if best_x is None:  # repli (backtracking)
            for a in (0.5, 0.25):
                if nfev >= max_eval:
                    break
                xt = make_trial(xc_, a * d, dm_)
                if np.array_equal(xt, xc_):
                    continue
                ft = evaluate(xt)
                if ft < best_f:
                    best_x, best_f = xt, ft
                    break
        if best_x is None:
            return xc_, fc_, False
        return best_x, best_f, True

    def model_direction(xc_, fc_, dm_, dp_):
        """
        Direction de descente (entière, en unités de maillage) obtenue par régression
        linéaire sur les points déjà évalués (cache) proches de xc. None si pas assez de points.
        """
        radius = 4.0 * dp_
        rows, vals = [], []
        for key, val in cache.items():
            if not np.isfinite(val):
                continue
            z = (np.asarray(key) - xc_) / scale
            r = np.max(np.abs(z))
            if 0 < r <= radius:
                rows.append(z)
                vals.append(val - fc_)
        if len(rows) < n + 1:
            return None
        Z, y = np.array(rows), np.array(vals)
        w = 1.0 / (1.0 + np.linalg.norm(Z, axis=1))
        g, *_ = np.linalg.lstsq(Z * w[:, None], y * w, rcond=None)
        gm = np.max(np.abs(g))
        if not np.isfinite(gm) or gm < 1e-14:
            return None
        d = np.round((dp_ / dm_) * (-g) / gm)
        return d if np.any(d != 0) else None

    def project_initial(x: np.ndarray, max_iter: int = 5000) -> np.ndarray:
        """
        Projection de x sur C ∩ [lb, ub] par l'algorithme de Dykstra (projections
        alternées avec correction), qui converge vers la vraie projection euclidienne
        sur l'intersection (contrairement aux projections alternées simples).
        S'arrête dès que le point est réalisable (tolérance de feasible) ou stagne.
        """
        if project is None:
            return np.clip(x, lb_a, ub_a)
        y = x.copy()
        p = np.zeros_like(y)   # incrément associé à C
        q = np.zeros_like(y)   # incrément associé à la boîte
        for _ in range(max_iter):
            z = np.asarray(project(y + p), float)
            p = y + p - z
            y_new = np.clip(z + q, lb_a, ub_a)
            q = z + q - y_new
            if np.linalg.norm(y_new - y) <= 1e-15 * (1.0 + np.linalg.norm(y)):
                y = y_new
                break
            y = y_new
        return y

    # --- Point initial
    xc = x0.copy()
    need_phase1 = False
    if linear_first:
        need_phase1 = not feasible(xc)
    else:
        xc = project_initial(xc)
    fc = inf
    if not need_phase1:
        fc = evaluate(xc)
        if not np.isfinite(fc):
            return MadsResult(xc, inf, nfev, 0, False,
                              "Le point initial n'est pas réalisable ou f non finie.",
                              4.0 ** (-init_mesh_exp))

    primes = _first_primes(n)
    halton_shift = int(rng.integers(0, 1000)) + n + 1
    halton_idx = halton_shift
    ell = init_mesh_exp
    last_dir: Optional[np.ndarray] = None
    history = [(nfev, fc)] if np.isfinite(fc) else []
    it = 0
    nfeas = 0
    feas_found = True
    message = "Budget d'évaluations atteint."
    success_flag = False

    def orthomads_dirs(ell_: int, t_: int, dm_: float, dp_: float) -> np.ndarray:
        """Retourne une matrice (2n, n) de directions entières de sondage."""
        u = np.array([_halton(t_, p) for p in primes])
        q = 2.0 * u - 1.0
        nq = np.linalg.norm(q)
        if nq < 1e-12:
            q = np.ones(n) / np.sqrt(n)
            nq = 1.0
        v = q / nq
        H = np.eye(n) - 2.0 * np.outer(v, v)  # Householder, colonnes orthogonales
        B = np.empty((n, n))
        for j in range(n):
            h = H[:, j]
            B[:, j] = np.round((dp_ / dm_) * h / np.max(np.abs(h)))
        D = np.vstack([B.T, -B.T])
        # élimine les directions nulles
        return D[np.any(D != 0, axis=1)]

    # ------------------ PHASE 1 : mads_linear jusqu'à un point réalisable ------------------
    if need_phase1:
        feas_found = False
        hcache: dict[tuple, float] = {}

        def hval(x: np.ndarray) -> float:
            nonlocal nfeas
            key = tuple(np.round(x, 14))
            if key not in hcache:
                nfeas += 1
                hcache[key] = violation(x)
            return hcache[key]

        hc = hval(xc)
        while nfeas < max_feas_eval:
            it += 1
            dm = 4.0 ** (-ell)
            dp = max(2.0 ** (-ell), dm)
            if dm < mesh_tol:
                break
            halton_idx += 1
            D = orthomads_dirs(ell, halton_idx, dm, dp)
            best_x, best_h = None, hc
            for d in D:
                if nfeas >= max_feas_eval:
                    break
                xt = xc + dm * scale * d          # sondage linéaire (pas de projection)
                ht = hval(xt)
                if ht < best_h:
                    best_x, best_h = xt, ht
                    if opportunistic or feasible(xt):
                        break
            if best_x is not None:
                xc, hc = best_x, best_h
                ell = max(ell - 1, init_mesh_exp - 3)
                if verbose:
                    print(f"phase 1 | it {it:4d} | h = {hc:.3e}")
                if feasible(xc):
                    feas_found = True
                    break
            else:
                ell += 1
        if feas_found:
            fc = evaluate(xc)
        if not feas_found or not np.isfinite(fc):
            return MadsResult(xc, inf, nfev, it, False,
                              "Phase linéaire : aucun point réalisable (ou f non finie).",
                              4.0 ** (-ell), [], nfeas, feas_found)
        history.append((nfev, fc))
        last_dir = None

    while nfev < max_eval:
        it += 1
        dm = 4.0 ** (-ell)
        dp = 2.0 ** (-ell)
        if dp < dm:
            dp = dm
        if dm < mesh_tol:
            message = "Taille de maillage inférieure à mesh_tol."
            success_flag = True
            break

        improved = False

        # ------------------ SEARCH (curviligne) ------------------
        if use_search:
            cand_dirs = []
            if last_dir is not None and np.any(last_dir != 0):
                cand_dirs.append(last_dir)
            gd = model_direction(xc, fc, dm, dp)
            if gd is not None:
                cand_dirs.append(gd)
            for d in cand_dirs:
                if nfev >= max_eval:
                    break
                xs, fs, ok = curvilinear_search(xc, fc, d, dm)
                if ok:
                    xc, fc, improved = xs, fs, True
                    last_dir = d
                    break

        # ------------------ POLL ------------------
        if not improved and nfev < max_eval:
            halton_idx += 1
            D = orthomads_dirs(ell, halton_idx, dm, dp)
            if last_dir is not None and opportunistic:
                D = np.vstack([last_dir, D])  # essaie la direction réussie d'abord
            best_x, best_f, best_d = None, fc, None
            for d in D:
                if nfev >= max_eval:
                    break
                xt = make_trial(xc, d, dm)
                if np.array_equal(xt, xc):
                    continue
                ft = evaluate(xt)
                if ft < best_f:
                    best_x, best_f, best_d = xt, ft, d
                    if opportunistic:
                        break
            if best_x is not None:
                if curvilinear_poll and nfev < max_eval:
                    # prolonge le succès le long de la courbe P_C(xc + a*d)
                    xs, fs, _ = curvilinear_search(xc, fc, best_d, dm)
                    if fs < best_f:
                        best_x, best_f = xs, fs
                xc, fc, improved = best_x, best_f, True
                last_dir = best_d

        # ------------------ MISE À JOUR DU MAILLAGE ------------------
        if improved:
            if last_dir is None:
                last_dir = np.zeros(n)
            ell = max(ell - 1, init_mesh_exp - 3)  # grossit le maillage (borné)
            history.append((nfev, fc))
            if verbose:
                print(f"it {it:4d} | nfev {nfev:5d} | f = {fc:.6e} | Δm = {dm:.1e} | succès")
        else:
            ell += 1  # raffine le maillage
            if verbose:
                print(f"it {it:4d} | nfev {nfev:5d} | f = {fc:.6e} | Δm = {dm:.1e} | échec")

    return MadsResult(
        x=xc, f=fc, nfev=nfev, niter=it, success=success_flag,
        message=message, mesh_size=4.0 ** (-ell), history=history,
        n_feas_evals=nfeas, feas_found=feas_found,
    )


# ----------------------------------------------------------------------
# Démonstration
# ----------------------------------------------------------------------
if __name__ == "__main__":
    # 1) Rosenbrock 2D avec bornes
    def rosen(x):
        return float(100.0 * (x[1] - x[0] ** 2) ** 2 + (1 - x[0]) ** 2)

    r = mads(rosen, x0=[-1.2, 1.0], lb=[-3, -3], ub=[3, 3], max_eval=3000, seed=0)
    print("Rosenbrock :", r.x, r.f, "nfev =", r.nfev, "|", r.message)

    # 2) Sphère sous contrainte convexe (boule de rayon 1 centrée en 0),
    #    minimum de ||x - (2,2)||^2 -> (1/sqrt2, 1/sqrt2)
    def sphere(x):
        return float(np.sum((x - 2.0) ** 2))

    def proj_ball(x, r=1.0):
        nx = np.linalg.norm(x)
        return x if nx <= r else x * (r / nx)

    r2 = mads(sphere, x0=[0.0, 0.0], lb=-5, ub=5, project=proj_ball,
              max_eval=3000, seed=0)
    print("Boule unité :", r2.x, r2.f, "nfev =", r2.nfev, "|", r2.message)
    print("Optimum théorique :", np.array([1, 1]) / np.sqrt(2))
