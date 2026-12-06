"""Speaker-count estimation on synthetic embeddings (numpy/scikit-learn only)."""

from __future__ import annotations

import numpy as np
import pytest

# scikit-learn нет в CI-образе python (requirements.dev.txt без torch/sklearn):
# пропускаем модуль, а не роняем коллекцию — как torch-тесты ниже по списку.
pytest.importorskip("sklearn", reason="scikit-learn is not installed")

from gigaam_transcriber.speaker_count import (  # noqa: E402
    agglomerative_labels,
    assign_speakers,
    estimate_speaker_count,
)


def _clusters(
    n_clusters: int, per_cluster: int = 8, noise: float = 0.05, seed: int = 0
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    directions = np.linalg.qr(rng.normal(size=(192, n_clusters)))[0].T
    points = []
    for cluster in range(n_clusters):
        for _ in range(per_cluster):
            vector = directions[cluster] + noise * rng.normal(size=192)
            points.append(vector / np.linalg.norm(vector))
    rng.shuffle(points)
    return np.array(points)


@pytest.mark.parametrize("method", ["threshold", "eigengap"])
@pytest.mark.parametrize("n_clusters", [1, 2, 3, 4])
def test_estimates_known_cluster_count(method: str, n_clusters: int) -> None:
    embeddings = _clusters(n_clusters, seed=n_clusters)
    durations = np.full(len(embeddings), 3.0)
    count, labels = estimate_speaker_count(embeddings, durations, method=method)
    assert count == n_clusters
    assert len(np.unique(labels)) == n_clusters


def test_short_cluster_is_folded_into_its_neighbour() -> None:
    embeddings = _clusters(2, per_cluster=10, seed=5)
    durations = np.full(len(embeddings), 5.0)
    # an 0.4 s fragment of a third "speaker" (orthogonal direction) must not create a speaker
    extra = np.zeros(192)
    extra[-1] = 1.0
    embeddings = np.vstack([embeddings, extra])
    durations = np.append(durations, 0.4)
    count, _ = estimate_speaker_count(embeddings, durations, method="threshold")
    assert count == 2


def test_threshold_method_honours_max_speakers() -> None:
    # 12 well-separated voices under the ceiling of 8: the stopping distance alone keeps
    # all 12, the ceiling re-clusters with a fixed count
    embeddings = _clusters(12, per_cluster=2, seed=12)
    durations = np.full(len(embeddings), 3.0)
    count, labels = estimate_speaker_count(embeddings, durations, max_speakers=8)
    assert count == 8
    assert len(np.unique(labels)) == 8


def test_short_recording_keeps_the_split_when_no_cluster_reaches_the_floor() -> None:
    # two voices, 4 s each: nobody reaches the 5 s floor, so there is no big cluster to fold into
    embeddings = _clusters(2, per_cluster=2, seed=3)
    durations = np.full(len(embeddings), 4.0)
    count, labels = estimate_speaker_count(embeddings, durations)
    assert count == 2 and sorted(np.unique(labels).tolist()) == [0, 1]


def test_no_speech_and_single_segment() -> None:
    assert estimate_speaker_count(np.zeros((0, 192)), np.zeros(0))[0] == 0
    count, labels = estimate_speaker_count(np.ones((1, 192)), np.array([2.0]))
    assert count == 1 and labels.tolist() == [0]


def test_unknown_method_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown speaker-count method"):
        estimate_speaker_count(_clusters(2), np.full(16, 2.0), method="magic")


def test_assign_speakers_attaches_short_segments_to_centroids() -> None:
    reliable = _clusters(2, per_cluster=6, seed=1)
    # short segments: one clearly near each cluster, plus one unreliable sample
    short = np.array([reliable[0] * 0.9, reliable[6] * 0.9, reliable[3] + 0.2])
    embeddings = np.vstack([reliable, short])
    durations = np.append(np.full(len(reliable), 4.0), [0.6, 0.6, 0.6])
    mask = durations >= 1.0
    labels = assign_speakers(embeddings, durations, 2, reliable=mask)
    assert len(np.unique(labels[: len(reliable)])) == 2
    assert labels[len(reliable)] == labels[0] and labels[len(reliable) + 1] == labels[6]


def test_assign_speakers_merge_ignores_the_unassigned_placeholder() -> None:
    """With a cluster floor the not yet assigned (-1) phrases are neither a cluster nor cluster time."""
    eye = np.eye(3)
    a, b = eye[0], eye[1]
    c = np.array([0.0, 1.0, 0.35])
    c /= np.linalg.norm(c)  # close to B, but only 2 s long
    embeddings = np.array([a, b, c, a, a])  # A 15 s, B 15 s, C 2 s, then two short A phrases
    durations = np.array([15.0, 15.0, 2.0, 1.0, 1.0])
    labels = assign_speakers(
        embeddings, durations, 3, reliable=durations >= 2.0, min_cluster_seconds=5.0
    )
    assert labels[2] == labels[1]  # C was folded into its most similar big cluster
    assert labels[3] == labels[4] == labels[0]  # the short A phrases stay with A


def test_assign_speakers_degenerate_inputs() -> None:
    embeddings = _clusters(3, per_cluster=2, seed=2)
    durations = np.full(6, 3.0)
    assert assign_speakers(embeddings, durations, 1).tolist() == [0] * 6
    # fewer points than clusters: every point becomes its own cluster
    assert sorted(assign_speakers(embeddings[:2], durations[:2], 3).tolist()) == [0, 1]
    assert agglomerative_labels(embeddings, 1).tolist() == [0] * 6
