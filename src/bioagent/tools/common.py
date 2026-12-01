"""Generic graph tools shared by every modality: kNN graph construction and Leiden clustering."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ..core import Artifact, ToolContext, ToolError, ToolResult, tool


def knn_connectivities(Z: np.ndarray, k: int, seed: int = 0) -> sp.csr_matrix:
    """Symmetric UMAP-style fuzzy kNN connectivities (scanpy's implementation) of an embedding."""
    import anndata as ad
    import scanpy as sc

    a = ad.AnnData(np.zeros((Z.shape[0], 1), np.float32))
    a.obsm["Z"] = np.asarray(Z, np.float32)
    sc.pp.neighbors(a, n_neighbors=k, use_rep="Z", random_state=seed)
    return sp.csr_matrix(a.obsp["connectivities"])


def leiden_labels(G: sp.csr_matrix, resolution: float, seed: int) -> np.ndarray:
    """Leiden partition of a weighted graph (leidenalg via scanpy), as string labels."""
    import anndata as ad
    import scanpy as sc

    a = ad.AnnData(np.zeros((G.shape[0], 1), np.float32))
    a.obsp["connectivities"] = sp.csr_matrix(G)
    a.uns["neighbors"] = {"connectivities_key": "connectivities", "params": {"method": "custom"}}
    sc.tl.leiden(a, resolution=resolution, random_state=seed, flavor="igraph", n_iterations=2,
                 directed=False)
    return a.obs["leiden"].astype(str).to_numpy()


@tool("knn_graph")
def knn_graph(ctx: ToolContext, inputs: dict, k: int = 15, **_) -> ToolResult:
    E = inputs["embedding"]
    if E.type == "paired_embedding":
        raise ToolError("knn_graph takes one embedding; fuse the paired views first (e.g. concat_fusion)")
    G = knn_connectivities(E.data, k, ctx.seed)
    return ToolResult(outputs={"graph": Artifact("graph", G, {"k": k, "method": "knn", "source": E.meta})},
                      metrics={"k": k, "mean_degree": float((G > 0).sum(1).mean())})


@tool("leiden")
def leiden(ctx: ToolContext, inputs: dict, resolution: float = 1.0, **_) -> ToolResult:
    lab = leiden_labels(inputs["graph"].data, resolution, ctx.seed)
    vals, cnt = np.unique(lab, return_counts=True)
    return ToolResult(outputs={"labels": Artifact("labels", lab, {"kind": "cluster", "method": "leiden",
                                                                  "resolution": resolution})},
                      metrics={"n_clusters": int(len(vals)), "smallest_cluster": int(cnt.min()),
                               "largest_cluster_frac": round(float(cnt.max() / cnt.sum()), 4)})


def _smoke_graph(ds, ctx):
    from ..invoke import invoke

    E = Artifact("embedding", np.asarray(ds.modalities["m1"].X, np.float32))
    return {"graph": invoke("knn_graph", ctx, {"embedding": E}).outputs["graph"]}, {"resolution": 1.0}


SMOKE = {
    "knn_graph": {"data": "synthetic", "build": lambda ds, ctx: (
        {"embedding": Artifact("embedding", np.asarray(ds.modalities["m1"].X, np.float32))}, {"k": 15})},
    "leiden": {"data": "synthetic", "build": _smoke_graph},
}
