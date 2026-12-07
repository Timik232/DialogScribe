"""Speaker-count estimation and label assignment for hybrid diarization.

Pure numpy/scikit-learn: the embeddings come from
:meth:`HybridDiarization._embed_segments` (ECAPA-TDNN, L2-normalised), the
segment durations from the VAD/silence splitter.

Two estimators are available:

* ``threshold`` — agglomerative average-linkage clustering over cosine distance
  with a stopping distance; every cluster shorter than ``min_cluster_seconds`` is
  folded into its most similar cluster.
* ``eigengap`` — normalised-Laplacian eigengap of the clipped cosine affinity.

Both honour ``max_speakers`` as a hard ceiling and are calibrated on the labelled
set in ``docs/design/hybrid-diarization-quality.md``; the defaults below are the
calibrated production values.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
from sklearn.cluster import AgglomerativeClustering

logger = logging.getLogger(__name__)


def _row_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.clip(norms, 1e-8, None)


def agglomerative_labels(embeddings: np.ndarray, n_clusters: int) -> np.ndarray:
    """Average-linkage AHC over cosine distance with a fixed cluster count."""
    n_clusters = int(max(1, min(n_clusters, len(embeddings))))
    if n_clusters == 1:
        return np.zeros(len(embeddings), dtype=int)
    model = AgglomerativeClustering(n_clusters=n_clusters, metric="cosine", linkage="average")
    return model.fit_predict(embeddings).astype(int)


def cluster_durations(labels: np.ndarray, durations: np.ndarray, n_clusters: int) -> np.ndarray:
    out = np.zeros(int(n_clusters), dtype=float)
    np.add.at(out, np.clip(labels, 0, int(n_clusters) - 1), durations)
    return out


def renumber_by_first_appearance(labels: np.ndarray) -> np.ndarray:
    """Map cluster ids to 0..K-1 in order of first appearance (speaker 1 speaks first)."""
    mapping: dict = {}
    return np.array([mapping.setdefault(int(label), len(mapping)) for label in labels], dtype=int)


def _merge_small_clusters(
    labels: np.ndarray, centroids: np.ndarray, durations: np.ndarray, min_cluster_seconds: float
) -> np.ndarray:
    """Fold clusters shorter than ``min_cluster_seconds`` into the most similar big cluster.

    When every cluster is under the floor there is no big cluster to fold into and
    the partition is kept as it is: a short two-voice clip stays two speakers
    instead of collapsing into one.
    """
    labels = labels.copy()
    while True:
        unique = np.unique(labels)
        if len(unique) <= 1:
            return labels
        total = cluster_durations(labels, durations, int(labels.max()) + 1)
        small = [int(c) for c in unique if total[c] < min_cluster_seconds]
        if not small or len(small) == len(unique):
            return labels
        victim = min(small, key=lambda c: total[c])
        others = [int(c) for c in unique if c != victim]
        similarity = np.argmax([float(centroids[victim] @ centroids[c]) for c in others])
        target = others[int(similarity)]
        labels[labels == victim] = target
        keep = np.unique(labels)
        remap = {int(old): new for new, old in enumerate(keep)}
        labels = np.array([remap[int(old)] for old in labels], dtype=int)
        centroids = np.stack([centroids[old] for old in keep])


def estimate_speaker_count(
    embeddings: np.ndarray,
    durations: np.ndarray,
    max_speakers: int = 8,
    min_cluster_seconds: float = 5.0,
    method: str = "threshold",
    threshold: float = 0.7,
) -> tuple[int, np.ndarray]:
    """Estimate the number of speakers; returns ``(count, labels)`` for every embedding."""
    if len(embeddings) == 0:
        return 0, np.zeros(0, dtype=int)
    unit = _row_normalize(np.asarray(embeddings, dtype=np.float64))
    if len(unit) == 1:
        return 1, np.zeros(1, dtype=int)
    max_speakers = int(max(1, max_speakers))
    if method == "eigengap":
        count = eigengap_speaker_count(unit, max_speakers=max_speakers)
        labels = agglomerative_labels(unit, count)
    elif method == "threshold":
        model = AgglomerativeClustering(
            n_clusters=None, distance_threshold=threshold, metric="cosine", linkage="average"
        )
        labels = model.fit_predict(unit).astype(int)
    else:
        raise ValueError(f"Unknown speaker-count method: {method!r}")

    n_clusters = int(labels.max()) + 1
    centroids = _row_normalize(
        np.stack([unit[labels == c].mean(axis=0) for c in range(n_clusters)])
    )
    labels = _merge_small_clusters(
        labels, centroids, np.asarray(durations, dtype=float), min_cluster_seconds
    )
    if int(labels.max()) + 1 > max_speakers:
        # The stopping distance alone is unbounded: the ceiling is honoured last,
        # by re-clustering over the same distances with a fixed cluster count.
        labels = agglomerative_labels(unit, max_speakers)
    return int(labels.max()) + 1, labels


def eigengap_speaker_count(unit: np.ndarray, max_speakers: int = 8) -> int:
    """Eigengap heuristic: largest gap between consecutive eigenvalues of the
    normalised Laplacian of the clipped cosine affinity (``max(0, cos)``).

    Deliberately unrefined: p-percentile / diffusion refinement from the
    windowed-segmentation literature needs hundreds of points and breaks on
    segment-level embeddings (tens to a few hundred per file).
    """
    n = len(unit)
    max_speakers = int(max(1, min(max_speakers, n)))
    if max_speakers == 1:
        return 1
    affinity = np.clip(unit @ unit.T, 0.0, 1.0)
    np.fill_diagonal(affinity, 0.0)
    inv_sqrt = 1.0 / np.clip(np.sqrt(affinity.sum(axis=1)), 1e-8, None)
    laplacian = np.eye(n) - inv_sqrt[:, None] * affinity * inv_sqrt[None, :]
    eigenvalues = np.sort(np.linalg.eigvalsh(laplacian))[: max_speakers + 1]
    return int(np.argmax(np.diff(eigenvalues))) + 1


def assign_speakers(
    embeddings: np.ndarray,
    durations: np.ndarray,
    n_clusters: int,
    reliable: Sequence[bool] | None = None,
    min_cluster_seconds: float = 0.0,
) -> np.ndarray:
    """Cluster the reliable embeddings, then attach the rest to the nearest centroid."""
    embeddings = np.asarray(embeddings, dtype=np.float64)
    unit = _row_normalize(embeddings)
    durations = np.asarray(durations, dtype=float)
    n_clusters = int(max(1, n_clusters))
    if len(unit) <= n_clusters:
        return np.arange(len(unit)) if n_clusters > 1 else np.zeros(len(unit), dtype=int)
    mask = np.ones(len(unit), dtype=bool) if reliable is None else np.asarray(reliable, dtype=bool)
    if mask.sum() < n_clusters:
        mask = np.ones(len(unit), dtype=bool)
    labels = np.full(len(unit), -1, dtype=int)
    labels[mask] = agglomerative_labels(unit[mask], n_clusters)
    n_found = int(labels.max()) + 1
    if min_cluster_seconds > 0 and n_found > 1:
        centroids = _row_normalize(
            np.stack([unit[labels == c].mean(axis=0) for c in range(n_found)])
        )
        # Only the clustered (reliable) phrases take part: the not yet assigned ones carry
        # the placeholder -1 and are neither a cluster nor part of any cluster's time.
        merged = _merge_small_clusters(
            labels[mask].copy(), centroids, durations[mask], min_cluster_seconds
        )
        n_found = int(merged.max()) + 1
        labels[mask] = merged
    if n_found == 1:
        return np.zeros(len(unit), dtype=int)
    centroids = _row_normalize(np.stack([unit[labels == c].mean(axis=0) for c in range(n_found)]))
    rest = labels < 0
    if rest.any():
        labels[rest] = np.argmax(unit[rest] @ centroids.T, axis=1)
    return renumber_by_first_appearance(labels.astype(int))
