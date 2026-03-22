"""Client partition helpers for single-machine federated simulation.

This module supports:
- IID partitioning
- Label-skew partitioning (Dirichlet over label bins)
- Missing-modality skew (client-specific modality dropout profile)
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

PARTITION_MODES = ("iid", "label_skew", "modality_skew")
_MODALITY_KEYS = ("text", "audio", "vision")


@dataclass
class ClientPartitionResult:
    """Container for federated client partition outputs."""

    client_indices: Dict[int, List[int]]
    client_profiles: Dict[int, Dict[str, Any]]
    partition_mode: str


class ModalitySkewSubset(Dataset):
    """Subset wrapper that applies client-specific modality missing simulation.

    Notes:
    - This wrapper is optional and only used when partition mode is ``modality_skew``.
    - It only zero-masks ``text/audio/vision`` tensors and preserves other fields.
    - It adds ``modality_present_mask`` to each sample for downstream use.
    """

    def __init__(
        self,
        subset: Subset,
        missing_probs: Mapping[str, float],
        client_id: int,
        seed: int = 1111,
    ):
        self.subset = subset
        self.missing_probs = {k: float(v) for k, v in missing_probs.items()}
        self.client_id = int(client_id)
        self.seed = int(seed)

    def __len__(self):
        return len(self.subset)

    def _rng_for_index(self, local_index: int) -> np.random.RandomState:
        # Deterministic per client+sample for reproducibility.
        return np.random.RandomState(self.seed + self.client_id * 1000003 + int(local_index))

    def __getitem__(self, index: int):
        sample = self.subset[index]
        if not isinstance(sample, dict):
            return sample

        out = dict(sample)
        rng = self._rng_for_index(index)
        present_mask = []

        for key in _MODALITY_KEYS:
            prob = float(self.missing_probs.get(key, 0.0))
            present = 1.0

            if prob > 0.0 and key in out and rng.rand() < prob:
                value = out[key]
                if torch.is_tensor(value):
                    out[key] = torch.zeros_like(value)
                else:
                    out[key] = np.zeros_like(value)
                present = 0.0

            present_mask.append(present)

        out["modality_present_mask"] = torch.tensor(present_mask, dtype=torch.float32)
        return out


def _extract_labels(train_dataset, label_key: str = "M") -> np.ndarray:
    if hasattr(train_dataset, "labels") and label_key in getattr(train_dataset, "labels", {}):
        labels = np.asarray(train_dataset.labels[label_key]).reshape(-1)
        return labels

    # Slow fallback when dataset does not expose labels directly.
    labels = []
    for idx in range(len(train_dataset)):
        sample = train_dataset[idx]
        labels.append(float(sample["labels"][label_key].reshape(-1)[0]))
    return np.asarray(labels).reshape(-1)


def _labels_to_classes(labels: np.ndarray, num_bins: int = 7) -> np.ndarray:
    labels = np.asarray(labels).reshape(-1)
    unique_vals = np.unique(labels)

    if np.issubdtype(labels.dtype, np.integer) and unique_vals.size <= num_bins:
        # Classification-like labels; remap to contiguous ids.
        mapping = {v: i for i, v in enumerate(sorted(unique_vals.tolist()))}
        return np.asarray([mapping[v] for v in labels], dtype=np.int64)

    # Regression-like labels; bin by quantiles.
    quantiles = np.linspace(0.0, 1.0, num_bins + 1)
    edges = np.quantile(labels, quantiles)
    edges = np.unique(edges)
    if edges.size <= 2:
        return np.zeros_like(labels, dtype=np.int64)

    classes = np.digitize(labels, bins=edges[1:-1], right=True)
    return classes.astype(np.int64)


def _iid_split_indices(
    num_samples: int,
    num_clients: int,
    rng: np.random.RandomState,
) -> Dict[int, List[int]]:
    indices = np.arange(int(num_samples))
    rng.shuffle(indices)
    splits = np.array_split(indices, int(num_clients))
    return {cid: split.tolist() for cid, split in enumerate(splits)}


def _label_skew_split_indices(
    label_classes: np.ndarray,
    num_clients: int,
    alpha: float,
    rng: np.random.RandomState,
) -> Dict[int, List[int]]:
    if alpha <= 0:
        raise ValueError("label_skew_alpha must be > 0")

    client_indices = {cid: [] for cid in range(int(num_clients))}
    classes = np.unique(label_classes).tolist()

    for c in classes:
        idx = np.where(label_classes == c)[0]
        rng.shuffle(idx)
        if len(idx) == 0:
            continue

        proportions = rng.dirichlet(np.ones(int(num_clients)) * float(alpha))
        counts = np.floor(proportions * len(idx)).astype(int)
        remainder = int(len(idx) - counts.sum())
        if remainder > 0:
            order = np.argsort(-proportions)
            for i in range(remainder):
                counts[int(order[i % len(order)])] += 1

        start = 0
        for cid in range(int(num_clients)):
            end = start + int(counts[cid])
            client_indices[cid].extend(idx[start:end].tolist())
            start = end

    # Shuffle each client list for better local SGD randomness.
    for cid in client_indices:
        rng.shuffle(client_indices[cid])

    return client_indices


def _build_client_profiles(
    num_clients: int,
    partition_mode: str,
    rng: np.random.RandomState,
    modality_base_missing: float,
    modality_skew_missing: float,
) -> Dict[int, Dict[str, Any]]:
    profiles: Dict[int, Dict[str, Any]] = {}

    for cid in range(int(num_clients)):
        missing_probs = {m: float(modality_base_missing) for m in _MODALITY_KEYS}
        dominant = None

        if partition_mode == "modality_skew":
            dominant = str(rng.choice(_MODALITY_KEYS))
            missing_probs[dominant] = float(modality_skew_missing)

        profiles[cid] = {
            "missing_probs": missing_probs,
            "dominant_missing_modality": dominant,
        }

    return profiles


def build_client_partitions(
    train_dataset,
    num_clients: int,
    partition_mode: str = "iid",
    seed: int = 1111,
    label_skew_alpha: float = 0.5,
    label_bins: int = 7,
    modality_base_missing: float = 0.0,
    modality_skew_missing: float = 0.6,
) -> ClientPartitionResult:
    """Build client partitions for federated simulation.

    Args:
        train_dataset: Original training dataset.
        num_clients: Number of federated clients.
        partition_mode: One of ``iid``, ``label_skew``, ``modality_skew``.
        seed: Random seed for deterministic partitioning.
        label_skew_alpha: Dirichlet concentration for label skew (smaller => stronger skew).
        label_bins: Number of bins when converting regression labels to pseudo-classes.
        modality_base_missing: Base missing probability for each modality.
        modality_skew_missing: Missing probability on each client's dominant missing modality.

    Returns:
        ``ClientPartitionResult`` containing indices and client profiles.
    """
    if int(num_clients) <= 0:
        raise ValueError("num_clients must be positive")

    mode = str(partition_mode).lower()
    if mode not in PARTITION_MODES:
        raise ValueError(f"partition_mode must be one of {PARTITION_MODES}, got {partition_mode}")

    rng = np.random.RandomState(int(seed))

    if mode in ("iid", "modality_skew"):
        client_indices = _iid_split_indices(len(train_dataset), int(num_clients), rng)
    else:
        labels = _extract_labels(train_dataset)
        label_classes = _labels_to_classes(labels, num_bins=int(label_bins))
        client_indices = _label_skew_split_indices(
            label_classes=label_classes,
            num_clients=int(num_clients),
            alpha=float(label_skew_alpha),
            rng=rng,
        )

    client_profiles = _build_client_profiles(
        num_clients=int(num_clients),
        partition_mode=mode,
        rng=rng,
        modality_base_missing=float(modality_base_missing),
        modality_skew_missing=float(modality_skew_missing),
    )

    return ClientPartitionResult(
        client_indices=client_indices,
        client_profiles=client_profiles,
        partition_mode=mode,
    )


def build_iid_client_indices(
    num_samples: int,
    num_clients: int,
    seed: int = 1111,
) -> Dict[int, List[int]]:
    """Backward-compatible helper for simple IID index partitioning."""
    rng = np.random.RandomState(int(seed))
    return _iid_split_indices(num_samples=int(num_samples), num_clients=int(num_clients), rng=rng)


def build_client_dataloaders(
    train_dataset,
    client_indices: Union[Dict[int, List[int]], ClientPartitionResult],
    batch_size: int,
    num_workers: int = 0,
    apply_modality_skew: bool = True,
    modality_seed: int = 1111,
) -> Dict[int, DataLoader]:
    """Create one DataLoader per client from the original training dataset.

    ``client_indices`` can be either:
    - legacy dict[int, list[int]]
    - ``ClientPartitionResult`` for richer partition metadata
    """
    if isinstance(client_indices, ClientPartitionResult):
        index_map = client_indices.client_indices
        profile_map = client_indices.client_profiles
    else:
        index_map = client_indices
        profile_map = {int(cid): {"missing_probs": {m: 0.0 for m in _MODALITY_KEYS}} for cid in index_map}

    client_loaders = {}
    for cid, indices in index_map.items():
        subset = Subset(train_dataset, indices)

        if apply_modality_skew:
            probs = profile_map.get(int(cid), {}).get("missing_probs", {})
            if any(float(probs.get(m, 0.0)) > 0.0 for m in _MODALITY_KEYS):
                subset = ModalitySkewSubset(
                    subset=subset,
                    missing_probs=probs,
                    client_id=int(cid),
                    seed=int(modality_seed),
                )

        client_loaders[int(cid)] = DataLoader(
            subset,
            batch_size=int(batch_size),
            shuffle=True,
            num_workers=int(num_workers),
            drop_last=False,
        )

    return client_loaders
