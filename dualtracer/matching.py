"""Lesion matching between tracers and phenotype assignment.

Both label maps must be on the same voxel grid (the PSMA grid, after the FDG
labels have been transformed with the FDG-to-PSMA registration).

An FDG lesion and a PSMA lesion are matched when the number of overlapping
voxels exceeds ``overlap_fraction`` of the voxel count of the smaller of the two
lesions. Matched lesions form a bipartite graph; every connected component of
this graph is one concordant lesion, so a lesion that matches several lesions
of the other tracer is merged with all of them. Lesions without a match are
PSMA-only or FDG-only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CONCORDANT = "concordant"
PSMA_ONLY = "psma_only"
FDG_ONLY = "fdg_only"


def overlap_table(psma_labels: np.ndarray, fdg_labels: np.ndarray) -> pd.DataFrame:
    """Voxel overlap for every pair of overlapping PSMA and FDG lesions."""
    if psma_labels.shape != fdg_labels.shape:
        raise ValueError("label maps must have the same shape")
    p = psma_labels.ravel().astype(np.int64)
    f = fdg_labels.ravel().astype(np.int64)
    both = (p > 0) & (f > 0)
    psma_sizes = np.bincount(p)
    fdg_sizes = np.bincount(f)
    if not both.any():
        return pd.DataFrame(columns=["psma_id", "fdg_id", "overlap_voxels", "psma_voxels", "fdg_voxels", "overlap_fraction"])
    pairs, counts = np.unique(np.stack([p[both], f[both]], axis=1), axis=0, return_counts=True)
    df = pd.DataFrame({"psma_id": pairs[:, 0], "fdg_id": pairs[:, 1], "overlap_voxels": counts})
    df["psma_voxels"] = psma_sizes[df["psma_id"]]
    df["fdg_voxels"] = fdg_sizes[df["fdg_id"]]
    df["overlap_fraction"] = df["overlap_voxels"] / np.minimum(df["psma_voxels"], df["fdg_voxels"])
    return df


def propose_matches(psma_labels: np.ndarray, fdg_labels: np.ndarray, overlap_fraction: float = 0.10) -> pd.DataFrame:
    """Pairs of lesions whose overlap exceeds ``overlap_fraction`` of the smaller lesion."""
    df = overlap_table(psma_labels, fdg_labels)
    matched = df[df["overlap_fraction"] > overlap_fraction].copy()
    return matched.reset_index(drop=True)


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def assign_phenotypes(psma_ids, fdg_ids, matches: pd.DataFrame) -> pd.DataFrame:
    """Assign each lesion its phenotype and concordant group.

    Parameters
    ----------
    psma_ids, fdg_ids : iterables of lesion ids present on each tracer
    matches : DataFrame with columns ``psma_id`` and ``fdg_id`` (accepted matches)

    Returns
    -------
    DataFrame with one row per lesion: tracer, lesion_id, phenotype and
    ``concordant_id`` (shared by all lesions merged into one concordant lesion;
    empty for single-tracer lesions).
    """
    uf = _UnionFind()
    for row in matches.itertuples(index=False):
        uf.union(("psma", int(row.psma_id)), ("fdg", int(row.fdg_id)))
    matched_nodes = {("psma", int(r.psma_id)) for r in matches.itertuples(index=False)} | {
        ("fdg", int(r.fdg_id)) for r in matches.itertuples(index=False)
    }
    roots = sorted({uf.find(n) for n in matched_nodes}, key=lambda n: (n[0] != "psma", n[1]))
    group_of_root = {root: i + 1 for i, root in enumerate(roots)}

    rows = []
    for tracer, ids, single in (("psma", psma_ids, PSMA_ONLY), ("fdg", fdg_ids, FDG_ONLY)):
        for lid in sorted(int(i) for i in ids):
            node = (tracer, lid)
            if node in matched_nodes:
                rows.append((tracer, lid, CONCORDANT, group_of_root[uf.find(node)]))
            else:
                rows.append((tracer, lid, single, pd.NA))
    out = pd.DataFrame(rows, columns=["tracer", "lesion_id", "phenotype", "concordant_id"])
    out["concordant_id"] = out["concordant_id"].astype("Int64")
    return out


def phenotype_counts(phenotypes: pd.DataFrame) -> dict:
    """Lesion counts by phenotype; a merged concordant lesion counts once."""
    n_conc = phenotypes["concordant_id"].dropna().nunique()
    n_psma_only = int(((phenotypes["tracer"] == "psma") & (phenotypes["phenotype"] == PSMA_ONLY)).sum())
    n_fdg_only = int(((phenotypes["tracer"] == "fdg") & (phenotypes["phenotype"] == FDG_ONLY)).sum())
    return {CONCORDANT: int(n_conc), PSMA_ONLY: n_psma_only, FDG_ONLY: n_fdg_only}
