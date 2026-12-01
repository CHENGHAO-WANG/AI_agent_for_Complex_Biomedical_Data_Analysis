"""Dimension-reduction family (heritage: dr-agent): 2-D layouts for figures, a few spectral/kernel
methods that can also serve as analytical representations, a structure-preservation evaluator for
2-D layouts and a plain scatter plot.

Visualization methods (umap, tsne, pacmap, phate, mds) fit on all samples (`transductive: true`):
they only make pictures. Kernel and spectral methods (kernel_pca, isomap, laplacian_eigenmaps,
diffusion_map) fit on a seeded subsample of the training rows and place every other row with the
method's out-of-sample extension (transform or Nystrom), as dr-agent did. With `n_components == 2`
they emit `viz2d`; with more components they emit an analytical `embedding`.

`pca` is deliberately absent: the single-cell family owns it.
"""

from __future__ import annotations

import time
import warnings
from typing import Any

import numpy as np
import scipy.sparse as sp

from ..core import Artifact, ToolContext, ToolError, ToolResult, tool

MAX_FEATURES = 3000          # dense layouts on wider inputs: reduce first


# ================================================================ helpers

def _dense(a: Artifact, op: str, max_features: int = MAX_FEATURES) -> np.ndarray:
    """Dense float64 rows of an embedding / matrix artifact; refuses sparse or very wide input."""
    X = a.data
    if a.type == "paired_embedding":
        raise ToolError(f"{op} takes one embedding; fuse the paired views first")
    if sp.issparse(X):
        raise ToolError(f"{op} needs a dense input; run a PCA / representation tool first and pass its "
                        "embedding instead of the sparse matrix")
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ToolError(f"{op} needs a 2-D (samples x features) input, got shape {X.shape}")
    if X.shape[1] > max_features:
        raise ToolError(f"{op}: {X.shape[1]} features is too wide for a layout method; reduce to <= "
                        f"{max_features} dimensions first (e.g. pca -> embedding)")
    if not np.isfinite(X).all():
        raise ToolError(f"{op}: input contains NaN/inf; impute or filter first")
    return X


def _fit_rows(ctx: ToolContext, max_fit: int) -> np.ndarray:
    """Training rows used to fit, capped at `max_fit` by a seeded subsample (sorted)."""
    tr = ctx.train_idx
    if len(tr) > max_fit:
        tr = np.sort(np.random.default_rng(ctx.seed).choice(tr, max_fit, replace=False))
    return tr


def _emit(Z: np.ndarray, method: str, src: Artifact, n_components: int, extra: dict | None = None) -> dict:
    """`viz2d` for two components, analytical `embedding` otherwise."""
    meta = {"method": method, "modality": src.meta.get("modality"), "source_method": src.meta.get("method"),
            **(extra or {})}
    if src.meta.get("modalities"):
        meta["modalities"] = src.meta["modalities"]
    Z = np.ascontiguousarray(Z, dtype=np.float32)
    if n_components == 2:
        return {"viz2d": Artifact("viz2d", Z, meta)}
    return {"embedding": Artifact("embedding", Z, meta)}


def _check_components(n_components: int, op: str, max_c: int = 100) -> int:
    n_components = int(n_components)
    if not 2 <= n_components <= max_c:
        raise ToolError(f"{op}: n_components must be between 2 and {max_c}")
    return n_components


def _neighbours_below(n_neighbors: int, n_samples: int, op: str) -> None:
    if n_neighbors >= n_samples:
        raise ToolError(f"{op}: n_neighbors={n_neighbors} is not smaller than the {n_samples} samples available")


def _graph_components(X: np.ndarray, n_neighbors: int) -> tuple[int, np.ndarray]:
    # dr-agent manifold.py/_graph_components: connected components of the symmetric kNN graph
    from scipy.sparse.csgraph import connected_components
    from sklearn.neighbors import kneighbors_graph

    graph = kneighbors_graph(X, n_neighbors=n_neighbors, mode="connectivity")
    n_parts, membership = connected_components(graph.maximum(graph.T), directed=False)
    _, sizes = np.unique(membership, return_counts=True)
    return n_parts, sizes


def _require_connected(X: np.ndarray, n_neighbors: int, op: str) -> None:
    n_parts, sizes = _graph_components(X, n_neighbors)
    if n_parts > 1:
        raise ToolError(
            f"{op}: the k={n_neighbors} neighbourhood graph has {n_parts} disconnected components (largest "
            f"holds {int(sizes.max())} of {X.shape[0]} points); on a disconnected graph the method returns "
            f"component indicators or infinite geodesics. Raise n_neighbors above {n_neighbors}, or use "
            "umap / pacmap, which do not need a connected graph.")


def _chunked(fn, X: np.ndarray, chunk: int = 1000) -> np.ndarray:
    return np.concatenate([fn(X[i:i + chunk]) for i in range(0, len(X), chunk)])


def _place(ctx: ToolContext, X: np.ndarray, fit: np.ndarray, Z_fit: np.ndarray, extend) -> np.ndarray:
    """Coordinates for all rows: fitted rows keep their fit, the rest go through `extend`."""
    Z = np.zeros((X.shape[0], Z_fit.shape[1]))
    Z[fit] = Z_fit
    rest = np.setdiff1d(np.arange(X.shape[0]), fit)
    if len(rest):
        Z[rest] = _chunked(extend, X[rest])
    return Z


def _r(x: float) -> float:
    return round(float(x), 4)


# ================================================================ visualization methods (transductive)

# ported from dr-agent executors/neighbour.py::umap
@tool("umap")
def umap_tool(ctx: ToolContext, inputs: dict, n_neighbors: int = 15, min_dist: float = 0.1,
              metric: str = "euclidean", **_) -> ToolResult:
    import umap as umap_module

    E = inputs["embedding"]
    X = _dense(E, "umap")
    _neighbours_below(n_neighbors, X.shape[0], "umap")
    t0 = time.time()
    # a fixed random_state makes UMAP reproducible (single-threaded optimisation)
    model = umap_module.UMAP(n_components=2, n_neighbors=n_neighbors, min_dist=min_dist, metric=metric,
                             random_state=ctx.seed, compatibility_layout=True, verbose=False)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="n_jobs value")
        Z = np.asarray(model.fit_transform(X))
    return ToolResult(outputs=_emit(Z, "umap", E, 2, {"n_neighbors": n_neighbors, "min_dist": min_dist}),
                      metrics={"seconds": _r(time.time() - t0), "n_neighbors": int(n_neighbors)},
                      notes=["UMAP: inter-cluster distances and cluster sizes are not metric; read neighbourhoods, "
                             "not gaps or areas."])


# ported from dr-agent executors/neighbour.py::tsne (openTSNE)
@tool("tsne")
def tsne_tool(ctx: ToolContext, inputs: dict, perplexity: float = 30.0, n_iter: int = 500, **_) -> ToolResult:
    from openTSNE import TSNE

    E = inputs["embedding"]
    X = _dense(E, "tsne")
    n = X.shape[0]
    # perplexity near n/3 flattens every neighbourhood into most of the data
    if perplexity >= n / 3:
        suggested = max(5.0, round(n / 100) * 5.0)
        raise ToolError(f"tsne: perplexity={perplexity:g} is at or above n/3 = {n / 3:.0f}; the embedding would "
                        f"degenerate. Try perplexity around {suggested:g}.")
    t0 = time.time()
    model = TSNE(n_components=2, perplexity=perplexity, initialization="pca", n_iter=n_iter,
                 random_state=ctx.seed, n_jobs=4, verbose=False)
    fitted = model.fit(X)
    return ToolResult(outputs=_emit(np.asarray(fitted), "tsne", E, 2, {"perplexity": perplexity}),
                      metrics={"seconds": _r(time.time() - t0), "kl_divergence": _r(fitted.kl_divergence),
                               "perplexity": float(perplexity)},
                      notes=["t-SNE: cluster sizes and distances between clusters are not interpretable; only "
                             "which points are near which is."])


# ported from dr-agent executors/neighbour.py::pacmap
@tool("pacmap")
def pacmap_tool(ctx: ToolContext, inputs: dict, n_neighbors: int = 10, **_) -> ToolResult:
    import pacmap as pacmap_module

    E = inputs["embedding"]
    X = _dense(E, "pacmap").astype(np.float32)
    _neighbours_below(n_neighbors, X.shape[0], "pacmap")
    t0 = time.time()
    model = pacmap_module.PaCMAP(n_components=2, n_neighbors=n_neighbors, random_state=ctx.seed,
                                 save_tree=False, verbose=False)
    Z = np.asarray(model.fit_transform(X), dtype=np.float64)
    return ToolResult(outputs=_emit(Z, "pacmap", E, 2, {"n_neighbors": n_neighbors}),
                      metrics={"seconds": _r(time.time() - t0), "n_neighbors": int(n_neighbors)},
                      notes=["PaCMAP keeps the arrangement of groups better than t-SNE/UMAP, but distances and "
                             "group sizes are not to scale."])


# ported from dr-agent executors/neighbour.py::phate
@tool("phate")
def phate_tool(ctx: ToolContext, inputs: dict, knn: int = 5, t: Any = "auto", **_) -> ToolResult:
    import phate as phate_module

    E = inputs["embedding"]
    X = _dense(E, "phate")
    _neighbours_below(knn, X.shape[0], "phate")
    t0 = time.time()
    t = t if t == "auto" else int(t)
    model = phate_module.PHATE(n_components=2, knn=knn, t=t, random_state=ctx.seed, n_jobs=1, verbose=0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        Z = np.asarray(model.fit_transform(X))
    t_used = getattr(model, "optimal_t", None) or model.t
    notes = ["PHATE: a continuous path in the picture may join groups that are separate in the data (diffusion "
             "smooths across gaps); distances are not to scale."]
    notes += [f"PHATE warning: {w.message}" for w in caught if "disconnected" in str(w.message)]
    return ToolResult(outputs=_emit(Z, "phate", E, 2, {"knn": knn, "t": t_used}),
                      metrics={"seconds": _r(time.time() - t0), "diffusion_t": int(t_used)}, notes=notes)


# ported from dr-agent executors/manifold.py::mds
@tool("mds")
def mds_tool(ctx: ToolContext, inputs: dict, metric: bool = True, n_init: int = 1, max_samples: int = 3000,
             **_) -> ToolResult:
    from sklearn.manifold import MDS

    E = inputs["embedding"]
    X = _dense(E, "mds")
    if X.shape[0] > max_samples:
        raise ToolError(f"mds: {X.shape[0]} samples exceeds max_samples={max_samples}; SMACOF is O(n^2) per "
                        "iteration and MDS has no out-of-sample extension. Use isomap or pacmap for large n.")
    t0 = time.time()
    model = MDS(n_components=2, metric_mds=bool(metric), n_init=n_init, init="classical_mds",
                random_state=ctx.seed, normalized_stress="auto")
    Z = model.fit_transform(X)
    return ToolResult(outputs=_emit(Z, "mds", E, 2, {"metric": bool(metric)}),
                      metrics={"seconds": _r(time.time() - t0), "kruskal_stress": _r(_kruskal_stress_1(X, Z))},
                      notes=["MDS: Kruskal stress-1 (0 = distances kept exactly; > 0.2 is a poor fit) measures how "
                             "far 2-D distances are from the input distances."])


def _kruskal_stress_1(X: np.ndarray, Z: np.ndarray) -> float:
    # ported from dr-agent executors/manifold.py::kruskal_stress_1
    from scipy.spatial.distance import pdist

    delta, fitted = pdist(X), pdist(Z)
    den = float((fitted ** 2).sum())
    return float(np.sqrt(((delta - fitted) ** 2).sum() / den)) if den else 1.0


# ================================================================ kernel / spectral methods (fit on train rows)

def _median_heuristic_gamma(X: np.ndarray, seed: int, cap: int = 1000) -> float:
    # ported from dr-agent executors/linear.py::_median_heuristic_gamma
    from sklearn.metrics import pairwise_distances

    rng = np.random.default_rng(seed)
    sample = X if X.shape[0] <= cap else X[rng.choice(X.shape[0], size=cap, replace=False)]
    d = pairwise_distances(sample, squared=True)
    median = float(np.median(d[d > 0])) if d.any() else 1.0
    return 1.0 / median if median > 0 else 1.0


# ported from dr-agent executors/linear.py::kernel_pca
@tool("kernel_pca")
def kernel_pca_tool(ctx: ToolContext, inputs: dict, n_components: int = 2, kernel: str = "rbf",
                    gamma: float | None = None, max_fit: int = 3000, **_) -> ToolResult:
    from sklearn.decomposition import KernelPCA

    E = inputs["embedding"]
    X = _dense(E, "kernel_pca")
    n_components = _check_components(n_components, "kernel_pca")
    fit = _fit_rows(ctx, max_fit)
    t0 = time.time()
    # gamma from the median pairwise distance puts the kernel width where the kernel varies
    if gamma is None and kernel in ("rbf", "sigmoid", "laplacian"):
        gamma, src = _median_heuristic_gamma(X[fit], ctx.seed), "median heuristic"
    else:
        src = "specified" if gamma is not None else "library default"
    model = KernelPCA(n_components=n_components, kernel=kernel, gamma=gamma, random_state=ctx.seed,
                      eigen_solver="auto")
    Z_fit = model.fit_transform(X[fit])
    if Z_fit.shape[1] < n_components:
        raise ToolError("kernel_pca: the kernel matrix is rank-deficient (bandwidth far too small); set a "
                        "smaller gamma")
    Z = _place(ctx, X, fit, Z_fit, model.transform)
    ev = np.clip(np.asarray(model.eigenvalues_, float), 0, None)
    return ToolResult(outputs=_emit(Z, "kernel_pca", E, n_components, {"kernel": kernel, "gamma": gamma}),
                      metrics={"seconds": _r(time.time() - t0), "n_fit": int(len(fit)),
                               "gamma": _r(gamma) if gamma is not None else None,
                               "top_eigenvalue_share": _r(ev[0] / ev.sum()) if ev.sum() > 0 else None},
                      notes=[f"kernel_pca fitted on {len(fit)} training rows (gamma: {src}); other rows "
                             "projected with the fitted kernel."])


# ported from dr-agent executors/manifold.py::isomap
@tool("isomap")
def isomap_tool(ctx: ToolContext, inputs: dict, n_components: int = 2, n_neighbors: int = 10,
                max_fit: int = 3000, **_) -> ToolResult:
    from sklearn.manifold import Isomap

    E = inputs["embedding"]
    X = _dense(E, "isomap")
    n_components = _check_components(n_components, "isomap")
    fit = _fit_rows(ctx, max_fit)
    _neighbours_below(n_neighbors, len(fit), "isomap")
    _require_connected(X[fit], n_neighbors, "isomap")
    t0 = time.time()
    model = Isomap(n_components=n_components, n_neighbors=n_neighbors)
    Z_fit = model.fit_transform(X[fit])
    Z = _place(ctx, X, fit, Z_fit, model.transform)
    return ToolResult(outputs=_emit(Z, "isomap", E, n_components, {"n_neighbors": n_neighbors}),
                      metrics={"seconds": _r(time.time() - t0), "n_fit": int(len(fit)),
                               "reconstruction_error": _r(model.reconstruction_error())},
                      notes=["Isomap: one spurious edge bridging two folds short-circuits geodesics and corrupts "
                             f"the whole embedding; fitted on {len(fit)} training rows."])


class _LaplacianNystrom:
    """Place new rows in a fitted Laplacian Eigenmaps embedding (dr-agent spectral.py::LaplacianNystrom):
    mu * y(x) = sum_j w(x, j) y_j / sum_j w(x, j) with w the fitted symmetrised 0/1 kNN affinity."""

    def __init__(self, X_fit, embedding, affinity, n_neighbors):
        from sklearn.neighbors import NearestNeighbors

        W = sp.csr_matrix(affinity, dtype=np.float64).tolil()
        W.setdiag(0.0)
        W = W.tocsr()
        deg = np.asarray(W.sum(axis=1)).ravel()
        self.embedding = np.asarray(embedding, dtype=np.float64)
        # each coordinate's random-walk eigenvalue as a Rayleigh quotient
        self.eigenvalues = np.array([float(y @ (W @ y)) / float(y @ (deg * y)) for y in self.embedding.T])
        self.X_fit = X_fit
        self.n_others = n_neighbors - 1
        dist, _ = NearestNeighbors(n_neighbors=n_neighbors).fit(X_fit).kneighbors(X_fit)
        self.radius = dist[:, -1] * (1.0 + 1e-9)

    def __call__(self, Z):
        from sklearn.metrics import pairwise_distances

        d = pairwise_distances(Z, self.X_fit)
        nearest = np.argpartition(d, self.n_others - 1, axis=1)[:, :self.n_others]
        fwd = np.zeros_like(d)
        np.put_along_axis(fwd, nearest, 1.0, axis=1)
        w = 0.5 * (fwd + (d <= self.radius[None, :]))
        mean = w @ self.embedding / w.sum(axis=1, keepdims=True)
        return mean / self.eigenvalues[None, :]


# ported from dr-agent executors/spectral.py::laplacian_eigenmaps
@tool("laplacian_eigenmaps")
def laplacian_eigenmaps_tool(ctx: ToolContext, inputs: dict, n_components: int = 2, n_neighbors: int = 15,
                             max_fit: int = 5000, **_) -> ToolResult:
    from sklearn.manifold import SpectralEmbedding

    E = inputs["embedding"]
    X = _dense(E, "laplacian_eigenmaps")
    n_components = _check_components(n_components, "laplacian_eigenmaps")
    fit = _fit_rows(ctx, max_fit)
    _neighbours_below(n_neighbors, len(fit), "laplacian_eigenmaps")
    _require_connected(X[fit], n_neighbors, "laplacian_eigenmaps")
    t0 = time.time()
    model = SpectralEmbedding(n_components=n_components, affinity="nearest_neighbors", n_neighbors=n_neighbors,
                              random_state=ctx.seed)
    Z_fit = model.fit_transform(X[fit])
    ext = _LaplacianNystrom(X[fit], Z_fit, model.affinity_matrix_, n_neighbors)
    Z = _place(ctx, X, fit, Z_fit, ext)
    return ToolResult(outputs=_emit(Z, "laplacian_eigenmaps", E, n_components, {"n_neighbors": n_neighbors}),
                      metrics={"seconds": _r(time.time() - t0), "n_fit": int(len(fit)),
                               "first_eigenvalue": _r(ext.eigenvalues[0])},
                      notes=["Laplacian Eigenmaps: scale is arbitrary and inter-cluster distances are not "
                             f"meaningful; fitted on {len(fit)} training rows, others placed by Nystrom extension."])


# ---------------------------------------------------------------- diffusion maps (dr-agent spectral.py)

LOCALISED_SUPPORT = 5
LOCALISED_SHARE = 0.25
SUPPORT_CHECKED = 20
SPLIT_GAP = 1e-10
MAX_FLOOR_DOUBLINGS = 12


def _bandwidth_by_kernel_scaling(sq: np.ndarray, seed: int, n_grid: int = 60, cap: int = 800):
    """Coifman-Singer kernel-sum criterion: lower edge of the linear regime of log S(eps) vs log eps;
    returns (epsilon, implied intrinsic dimension). Searched on a capped random submatrix."""
    n = sq.shape[0]
    if n > cap:
        idx = np.random.default_rng(seed).choice(n, size=cap, replace=False)
        sq = sq[np.ix_(idx, idx)]
    pos = sq[sq > 0]
    if pos.size == 0:
        return 0.0, None
    low, high = np.percentile(pos, [1, 99])
    grid = np.geomspace(max(low, np.finfo(float).tiny) / 100, high * 10, n_grid)
    sums = np.array([float(np.exp(-sq / b).sum()) for b in grid])
    slopes = np.gradient(np.log(sums), np.log(grid))
    steepest = float(slopes.max())
    if steepest <= 0:
        return float(np.median(pos)), None
    return float(grid[np.flatnonzero(slopes >= 0.5 * steepest)[0]]), float(2.0 * steepest)


def _diffusion_spectrum(sq: np.ndarray, epsilon: float, alpha: float):
    """Eigenpairs (decreasing) of the symmetric conjugate of the alpha-normalised diffusion operator."""
    K = np.exp(-sq / epsilon)
    density = K.sum(axis=1)
    if alpha:
        s = np.power(density, -alpha)
        K = K * np.outer(s, s)
    isd = 1.0 / np.sqrt(K.sum(axis=1))
    S = K * np.outer(isd, isd)
    S = (S + S.T) / 2.0
    w, v = np.linalg.eigh(S)
    order = np.argsort(w)[::-1]
    return w[order], v[:, order], isd, density


def _isolates(w: np.ndarray, v: np.ndarray) -> bool:
    """The kernel isolates samples: leading eigenvalue repeated, or many leading coordinates live on
    a handful of samples (inverse participation ratio)."""
    if w[0] - w[1] < SPLIT_GAP:
        return True
    support = 1.0 / np.sum(v[:, 1:1 + SUPPORT_CHECKED] ** 4, axis=0)
    return bool((support < LOCALISED_SUPPORT).sum() > LOCALISED_SHARE * support.size)


class _DiffusionNystrom:
    """psi(x) = sum_j P(x, j) psi_j / lambda with P(x, .) the fitted normalisation applied to x's kernel row
    (computed as a softmax so far rows do not underflow)."""

    def __init__(self, X_fit, psi, lam, density, epsilon, alpha, t):
        self.X_fit, self.psi, self.lam = X_fit, psi, lam
        self.density, self.epsilon, self.alpha, self.t = density, epsilon, alpha, t

    def __call__(self, Z):
        from sklearn.metrics import pairwise_distances

        lk = -pairwise_distances(Z, self.X_fit, squared=True) / self.epsilon
        lk -= self.alpha * np.log(self.density)[None, :]
        lk -= lk.max(axis=1, keepdims=True)
        P = np.exp(lk)
        P /= P.sum(axis=1, keepdims=True)
        return (P @ self.psi / self.lam[None, :]) * np.power(self.lam, self.t)[None, :]


# ported from dr-agent executors/spectral.py::diffusion_maps
@tool("diffusion_map")
def diffusion_map_tool(ctx: ToolContext, inputs: dict, n_components: int = 2, epsilon: float | None = None,
                       alpha: float = 1.0, t: int = 1, max_fit: int = 2000, **_) -> ToolResult:
    from sklearn.metrics import pairwise_distances

    E = inputs["embedding"]
    X = _dense(E, "diffusion_map")
    n_components = _check_components(n_components, "diffusion_map")
    fit = _fit_rows(ctx, max_fit)
    if n_components >= len(fit):
        raise ToolError("diffusion_map: n_components must be smaller than the number of fitted rows")
    t0 = time.time()
    Xf = X[fit]
    sq = pairwise_distances(Xf, squared=True)
    dim = None
    if epsilon is None:
        # bandwidth rule, then double until the kernel stops isolating samples (connectivity floor)
        eps0, dim = _bandwidth_by_kernel_scaling(sq, ctx.seed)
        if eps0 <= 0:
            raise ToolError("diffusion_map: most points are exact duplicates; deduplicate first")
        for k in range(MAX_FLOOR_DOUBLINGS + 1):
            epsilon = eps0 * 2.0 ** k
            w, v, isd, dens = _diffusion_spectrum(sq, epsilon, alpha)
            if not _isolates(w, v):
                break
        else:
            raise ToolError("diffusion_map: no bandwidth stops the kernel isolating samples; the input may be "
                            "noise-dominated - reduce with PCA to fewer components first")
        src = "kernel-sum scaling + connectivity floor"
    else:
        w, v, isd, dens = _diffusion_spectrum(sq, float(epsilon), alpha)
        if _isolates(w, v):
            raise ToolError(f"diffusion_map: epsilon={epsilon:g} is too narrow (kernel isolates samples); widen "
                            "it or leave it unset")
        src = "specified"
    psi = v * isd[:, None]                     # right eigenvectors of the Markov operator
    lam = w[1:n_components + 1]                # skip the constant stationary vector
    Z_fit = psi[:, 1:n_components + 1] * np.power(lam, t)
    ext = _DiffusionNystrom(Xf, psi[:, 1:n_components + 1], lam, dens, float(epsilon), alpha, t)
    Z = _place(ctx, X, fit, Z_fit, ext)
    return ToolResult(outputs=_emit(Z, "diffusion_map", E, n_components, {"epsilon": float(epsilon), "t": t}),
                      metrics={"seconds": _r(time.time() - t0), "n_fit": int(len(fit)), "epsilon": _r(epsilon),
                               "spectral_gap": _r(w[1] - w[2]),
                               "implied_dimension": _r(dim) if dim is not None else None},
                      notes=[f"diffusion_map (epsilon: {src}; t={t}) fitted on {len(fit)} training rows, others "
                             "placed by Nystrom extension; the geometry depends on t."])


# ================================================================ evaluation: structure preservation

def _inverted_ranks(D: np.ndarray) -> np.ndarray:
    # dr-agent metrics.py::_inverted_ranks: rank[i, j] = j's position among i's neighbours (1 = nearest)
    n = D.shape[0]
    M = D.copy()
    np.fill_diagonal(M, np.inf)
    order = np.argsort(M, axis=1)
    ranks = np.zeros((n, n), dtype=np.int32)
    ranks[np.arange(n)[:, None], order] = np.arange(1, n + 1, dtype=np.int32)[None, :]
    return ranks


def _neighbour_indices(X: np.ndarray, k: int) -> np.ndarray:
    # dr-agent metrics.py::_neighbour_indices (exactly as sklearn trustworthiness finds them)
    from sklearn.neighbors import NearestNeighbors

    return NearestNeighbors(n_neighbors=k).fit(X).kneighbors(return_distance=False)


def _trust(ranks: np.ndarray, neighbours: np.ndarray, k: int) -> float:
    # dr-agent metrics.py::_trust: sklearn trustworthiness from one space's ranks and the other's neighbours
    n = ranks.shape[0]
    excess = ranks[np.arange(n)[:, None], neighbours].astype(np.int64) - k
    penalty = float(excess[excess > 0].sum())
    return 1.0 - penalty * (2.0 / (n * k * (2.0 * n - 3.0 * k - 1.0)))


def _centred_rank_vector(D: np.ndarray, upper) -> np.ndarray:
    from scipy.stats import rankdata

    r = rankdata(D[upper])
    r = r - r.mean()
    nrm = np.linalg.norm(r)
    return r / nrm if nrm > 0 else r


_CMAP_SIZE = 20


def _label_colors(lab: np.ndarray):
    """Categories in sorted order -> tab10/tab20 colours (fixed order); '' -> grey 'unassigned'."""
    import matplotlib.pyplot as plt

    lab = np.asarray(lab).astype(str)
    import re

    # natural order ("c2" before "c10"), so colours follow the category, not its string rank
    cats = sorted(set(lab) - {""}, key=lambda c: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", c)])
    cmap = plt.get_cmap("tab10" if len(cats) <= 10 else "tab20")
    lut = {c: cmap(i % cmap.N) for i, c in enumerate(cats)}
    lut[""] = (0.75, 0.75, 0.75, 1.0)
    return lut, cats + ([""] if "" in set(lab) else [])


def _scatter_labels(ax, Y, lab, lut, s):
    lab = np.asarray(lab).astype(str)
    order = np.random.default_rng(0).permutation(len(Y))   # avoid one class painting over the others
    ax.scatter(Y[order, 0], Y[order, 1], c=[lut[x] for x in lab[order]], s=s, linewidths=0, rasterized=True)


def _legend_handles(lut, cats, max_items: int = 30):
    from matplotlib.lines import Line2D

    shown = cats[:max_items]
    return [Line2D([], [], marker="o", ls="", color=lut[c], label=c or "unassigned", markersize=6) for c in shown]


def _point_size(n: int) -> float:
    return float(np.clip(6000 / max(n, 1), 0.5, 12))


# ported from dr-agent metrics.py::BatteryScorer (trustworthiness, continuity, Shepard correlation)
@tool("viz_rank")
def viz_rank(ctx: ToolContext, inputs: dict, k: int = 15, max_points: int = 3000, **_) -> ToolResult:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import pairwise_distances

    cands: dict[str, Artifact] = inputs["candidates"]
    ref = inputs["reference"]
    R = ref.data
    n = R.shape[0]
    for name, a in cands.items():
        if a.data.shape[0] != n:
            raise ToolError(f"viz_rank: candidate {name} has {a.data.shape[0]} rows, the reference {n}; they must "
                            "cover the same samples in dataset order")
    # one seeded subsample shared by all candidates, so the comparison is paired
    idx = np.arange(n) if n <= max_points else np.sort(
        np.random.default_rng(ctx.seed).choice(n, max_points, replace=False))
    m = len(idx)
    if k >= m - 1:
        raise ToolError(f"viz_rank: k={k} is too large for {m} scored points")
    Rs = R[idx]
    Rs = Rs.toarray() if sp.issparse(Rs) else np.asarray(Rs, dtype=np.float64)
    t0 = time.time()
    D_ref = pairwise_distances(Rs)
    upper = np.triu_indices(m, k=1)
    ref_ranks = _inverted_ranks(D_ref)
    ref_nb = _neighbour_indices(Rs, k)
    ref_order = _centred_rank_vector(D_ref, upper)
    del D_ref
    per: dict[str, dict] = {}
    for name, a in cands.items():
        Y = np.asarray(a.data, dtype=np.float64)[idx]
        D = pairwise_distances(Y)
        nb = _neighbour_indices(Y, k)
        overlap = np.mean([len(np.intersect1d(nb[i], ref_nb[i], assume_unique=True)) for i in range(m)]) / k
        per[name] = {"trustworthiness": _r(_trust(ref_ranks, nb, k)),
                     "continuity": _r(_trust(_inverted_ranks(D), ref_nb, k)),
                     "knn_preservation": _r(overlap),
                     "distance_spearman": _r(float(_centred_rank_vector(D, upper) @ ref_order))}
    secs = time.time() - t0

    # grid figure of all layouts; colours (optional labels) are display only
    names = list(cands)
    ncol = min(3, len(names))
    nrow = int(np.ceil(len(names) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 4.0 * nrow), squeeze=False)
    lab = inputs["color"].data if "color" in inputs else None
    lut = cats = None
    if lab is not None:
        lut, cats = _label_colors(lab)
    s = _point_size(n)
    for ax, name in zip(axes.ravel(), names):
        Y = np.asarray(cands[name].data)
        if lab is not None:
            _scatter_labels(ax, Y, lab, lut, s)
        else:
            ax.scatter(Y[:, 0], Y[:, 1], s=s, c="#4a6fa5", linewidths=0, rasterized=True)
        p = per[name]
        ax.set_title(f"{name}\nT={p['trustworthiness']:.3f}  C={p['continuity']:.3f}  "
                     f"kNN={p['knn_preservation']:.3f}", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes.ravel()[len(names):]:
        ax.axis("off")
    if lab is not None:
        fig.legend(handles=_legend_handles(lut, cats), loc="upper left", bbox_to_anchor=(1.0, 0.95),
                   frameon=False, fontsize=8, title=inputs["color"].meta.get("kind", "labels"))
    fig.tight_layout()
    path = ctx.figure("layouts")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)

    notes = [f"Structure-preservation metrics (k={k}) computed on {m} of {n} points (seeded subsample shared by "
             "all candidates) against the reference space; trustworthiness penalises false neighbours, continuity "
             "missed ones."]
    if lab is not None:
        notes.append("Point colours are for display only and do not enter the metrics.")
    return ToolResult(
        metrics={"per_candidate": per,
                 "higher_is_better": {"trustworthiness": True, "continuity": True, "knn_preservation": True,
                                      "distance_spearman": True},
                 "n_scored": int(m), "k": int(k), "seconds": _r(secs)},
        figures=[ctx.rel(path)],
        tables={"viz_rank": [{"candidate": c, **v} for c, v in per.items()]},
        notes=notes)


# ================================================================ plain scatter plot

@tool("viz_plot")
def viz_plot(ctx: ToolContext, inputs: dict, title: str = "", **_) -> ToolResult:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    V = inputs["viz2d"]
    Y = np.asarray(V.data)
    n = len(Y)
    panels = [k for k in ("color", "scores") if k in inputs] or [None]
    fig, axes = plt.subplots(1, len(panels), figsize=(5.6 * len(panels), 4.6), squeeze=False)
    s = _point_size(n)
    metrics: dict[str, Any] = {"n_points": int(n)}
    for ax, kind in zip(axes.ravel(), panels):
        if kind == "color":
            lab = inputs["color"].data
            lut, cats = _label_colors(lab)
            _scatter_labels(ax, Y, lab, lut, s)
            ax.legend(handles=_legend_handles(lut, cats), loc="upper left", bbox_to_anchor=(1.02, 1.0),
                      frameon=False, fontsize=8, title=inputs["color"].meta.get("kind", "labels"))
            metrics["n_label_levels"] = int(len(cats))
            sub = inputs["color"].meta.get("method") or inputs["color"].meta.get("kind") or "labels"
        elif kind == "scores":
            sc = np.asarray(inputs["scores"].data, dtype=float)
            order = np.argsort(sc)          # high scores drawn last (on top)
            h = ax.scatter(Y[order, 0], Y[order, 1], c=sc[order], cmap="viridis", s=s, linewidths=0,
                           rasterized=True)
            fig.colorbar(h, ax=ax, fraction=0.046, pad=0.02, label=inputs["scores"].meta.get("method", "score"))
            sub = inputs["scores"].meta.get("method", "scores")
        else:
            ax.scatter(Y[:, 0], Y[:, 1], s=s, c="#4a6fa5", linewidths=0, rasterized=True)
            sub = ""
        ax.set_title(f"{title or V.meta.get('method', 'layout')}" + (f" - {sub}" if sub else ""), fontsize=10)
        ax.set_xlabel(f"{V.meta.get('method', 'dim')} 1")
        ax.set_ylabel(f"{V.meta.get('method', 'dim')} 2")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    path = ctx.figure("scatter")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return ToolResult(metrics=metrics, figures=[ctx.rel(path)],
                      notes=["2-D layouts are for display: distances and cluster sizes in the picture are not "
                             "measurements."])


# ================================================================ smoke cases

def _syn_matrix(ds):
    from ..invoke import data_artifact

    return data_artifact(ds, "m1")


def _pbmc_embedding(ds, ctx, d: int = 30) -> Artifact:
    """Small smoke helper: library-size normalise + log1p the RNA counts, then sklearn PCA (train rows)."""
    from sklearn.decomposition import PCA

    X = sp.csr_matrix(ds.modalities["rna"].X, dtype=np.float32)
    lib = np.asarray(X.sum(1)).ravel()
    X = sp.diags(1e4 / np.maximum(lib, 1)) @ X
    X.data = np.log1p(X.data)
    keep = np.argsort(-np.asarray(X.power(2).mean(0)).ravel())[:2000]
    Xd = X[:, keep].toarray()
    p = PCA(d, random_state=ctx.seed).fit(Xd[ctx.train_idx])
    return Artifact("embedding", p.transform(Xd).astype(np.float32), {"modality": "rna", "method": "pca(smoke)"})


def _roll_embedding(ds, ctx) -> Artifact:
    """Smoke helper: a connected Swiss-roll embedding with one row per sample (the synthetic
    dataset's classes are separated, so kNN graphs on it are disconnected)."""
    from sklearn.datasets import make_swiss_roll

    X, _ = make_swiss_roll(ds.n, noise=0.05, random_state=ctx.seed)
    return Artifact("embedding", X.astype(np.float32), {"method": "swiss_roll(smoke)"})


def _rank_build(ds, ctx):
    from ..invoke import invoke

    X = _syn_matrix(ds)
    c = {m: invoke(m, ctx, {"embedding": X}).outputs["viz2d"] for m in ("umap", "pacmap")}
    lab = Artifact("labels", ds.labels(), {"kind": "annotation"})
    return {"candidates": c, "reference": X, "color": lab}, {"k": 15}


def _plot_build(ds, ctx):
    from ..invoke import invoke

    V = invoke("pacmap", ctx, {"embedding": _syn_matrix(ds)}).outputs["viz2d"]
    sc = Artifact("scores", np.linalg.norm(ds.modalities["m1"].X, axis=1), {"method": "norm", "direction": "high"})
    return {"viz2d": V, "color": Artifact("labels", ds.labels(), {"kind": "annotation"}), "scores": sc}, {}


SMOKE = {
    "umap": {"data": "pbmc", "build": lambda ds, ctx: ({"embedding": _pbmc_embedding(ds, ctx)}, {})},
    "tsne": {"data": "synthetic", "build": lambda ds, ctx: ({"embedding": _syn_matrix(ds)}, {"n_iter": 250})},
    "pacmap": {"data": "pbmc", "build": lambda ds, ctx: ({"embedding": _pbmc_embedding(ds, ctx)}, {})},
    "phate": {"data": "synthetic", "build": lambda ds, ctx: ({"embedding": _syn_matrix(ds)}, {})},
    "mds": {"data": "synthetic", "build": lambda ds, ctx: ({"embedding": _syn_matrix(ds)}, {})},
    "isomap": {"data": "synthetic", "build": lambda ds, ctx: ({"embedding": _roll_embedding(ds, ctx)}, {})},
    "kernel_pca": {"data": "synthetic", "build": lambda ds, ctx: ({"embedding": _syn_matrix(ds)},
                                                                  {"n_components": 5})},
    "laplacian_eigenmaps": {"data": "synthetic", "build": lambda ds, ctx: ({"embedding": _roll_embedding(ds, ctx)},
                                                                           {"n_components": 3})},
    "diffusion_map": {"data": "synthetic", "build": lambda ds, ctx: ({"embedding": _syn_matrix(ds)}, {})},
    "viz_rank": {"data": "synthetic", "build": _rank_build},
    "viz_plot": {"data": "synthetic", "build": _plot_build},
}
