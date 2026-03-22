import hashlib
from typing import Dict, List

import numpy as np
from torch.utils.data import DataLoader, Subset


class FederatedSimulator:
    """Lightweight in-process federated simulator (FedAvg style)."""

    def __init__(self, args, train_dataset, num_workers: int = 0):
        self.args = args
        self.train_dataset = train_dataset
        self.num_workers = num_workers

        self.num_clients = int(self._get('fed_num_clients', 8))
        self.client_sample_ratio = float(self._get('fed_client_sample_ratio', 1.0))
        self.partition_strategy = str(self._get('fed_partition_strategy', 'uniform'))
        self.partition_alpha = float(self._get('fed_partition_alpha', 0.0))
        self.seed = int(self._get('fed_seed', 1111)) + int(self._get('cur_seed', 0))
        self.reliability_sample_size = int(self._get('reliability_sample_size', 64))

        self.client_indices = self._build_partitions()
        self.active_client_ids = [cid for cid, idxs in self.client_indices.items() if len(idxs) > 0]

        if not self.active_client_ids:
            raise RuntimeError('No active clients were created in federated partition.')

        self._loader_cache = {}
        self._stats_cache = {}
        self._global_stats = self._build_global_stats()

    def _get(self, key, default):
        if isinstance(self.args, dict):
            return self.args.get(key, default)
        return getattr(self.args, key, default)

    def _build_partitions(self) -> Dict[int, List[int]]:
        num_samples = len(self.train_dataset)
        all_indices = np.arange(num_samples)
        rng = np.random.RandomState(self.seed)
        rng.shuffle(all_indices)

        if self.partition_strategy == 'dirichlet' and self.partition_alpha > 0:
            return self._partition_dirichlet(all_indices, rng)
        return self._partition_uniform(all_indices)

    def _partition_uniform(self, all_indices: np.ndarray) -> Dict[int, List[int]]:
        splits = np.array_split(all_indices, self.num_clients)
        return {cid: split.tolist() for cid, split in enumerate(splits)}

    def _partition_dirichlet(self, all_indices: np.ndarray, rng: np.random.RandomState) -> Dict[int, List[int]]:
        # TODO(research): replace index-level dirichlet with label-aware partition for realistic heterogeneity.
        num_samples = len(all_indices)
        props = rng.dirichlet(np.ones(self.num_clients) * self.partition_alpha)
        counts = np.floor(props * num_samples).astype(int)
        remaining = int(num_samples - counts.sum())
        if remaining > 0:
            order = np.argsort(-props)
            for idx in range(remaining):
                counts[int(order[idx % len(order)])] += 1

        client_indices = {}
        start = 0
        for cid, c in enumerate(counts):
            end = min(start + int(c), num_samples)
            client_indices[cid] = all_indices[start:end].tolist()
            start = end
        if start < num_samples:
            client_indices[self.num_clients - 1].extend(all_indices[start:].tolist())

        return client_indices

    def _build_global_stats(self) -> Dict[str, float]:
        labels = np.asarray(self.train_dataset.labels['M']).reshape(-1)
        mean_client_samples = float(np.mean([len(v) for v in self.client_indices.values()]))
        label_var = float(np.var(labels)) if labels.size > 1 else 0.0

        sample_indices = np.arange(min(len(self.train_dataset), self.reliability_sample_size))
        modality_signal = self._estimate_modality_signal(sample_indices)

        return {
            'mean_client_samples': max(mean_client_samples, 1.0),
            'global_label_var': max(label_var, 1e-6),
            'global_modality_signal': max(modality_signal, 1e-6),
        }

    def _estimate_modality_signal(self, indices: np.ndarray) -> float:
        if len(indices) == 0:
            return 1.0
        text = np.asarray(self.train_dataset.text)[indices]
        audio = np.asarray(self.train_dataset.audio)[indices]
        vision = np.asarray(self.train_dataset.vision)[indices]
        t_sig = float(np.mean(np.abs(text)))
        a_sig = float(np.mean(np.abs(audio)))
        v_sig = float(np.mean(np.abs(vision)))
        return (t_sig + a_sig + v_sig) / 3.0

    def sample_clients(self, round_idx: int) -> List[int]:
        rng = np.random.RandomState(self.seed + 7919 * round_idx)
        sample_size = max(1, int(round(len(self.active_client_ids) * self.client_sample_ratio)))
        sample_size = min(sample_size, len(self.active_client_ids))
        selected = rng.choice(self.active_client_ids, size=sample_size, replace=False)
        return sorted([int(cid) for cid in selected.tolist()])

    def get_client_loader(self, client_id: int, batch_size: int):
        if client_id in self._loader_cache:
            return self._loader_cache[client_id]
        subset = Subset(self.train_dataset, self.client_indices[client_id])
        loader = DataLoader(
            subset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            drop_last=False,
        )
        self._loader_cache[client_id] = loader
        return loader

    def get_client_weight(self, client_id: int) -> float:
        total = sum(len(v) for v in self.client_indices.values())
        if total <= 0:
            return 0.0
        return float(len(self.client_indices[client_id]) / float(total))

    def get_client_stats(self, client_id: int) -> Dict[str, float]:
        if client_id in self._stats_cache:
            return self._stats_cache[client_id]

        indices = np.asarray(self.client_indices[client_id], dtype=int)
        if len(indices) == 0:
            stats = {
                'num_samples': 0,
                'label_var': 0.0,
                'length_cv': 1.0,
                'modality_signal': 1.0,
            }
            self._stats_cache[client_id] = stats
            return stats

        labels = np.asarray(self.train_dataset.labels['M']).reshape(-1)
        c_labels = labels[indices]
        label_var = float(np.var(c_labels)) if len(c_labels) > 1 else 0.0

        length_cv = 1.0
        if hasattr(self.train_dataset, 'audio_lengths') and hasattr(self.train_dataset, 'vision_lengths'):
            audio_len = np.asarray(self.train_dataset.audio_lengths)[indices]
            vision_len = np.asarray(self.train_dataset.vision_lengths)[indices]
            mean_len = max(float(np.mean(np.concatenate([audio_len, vision_len]))), 1e-6)
            std_len = float(np.std(np.concatenate([audio_len, vision_len])))
            length_cv = std_len / mean_len

        sampled = indices[: self.reliability_sample_size]
        modality_signal = self._estimate_modality_signal(sampled)

        stats = {
            'num_samples': int(len(indices)),
            'label_var': label_var,
            'length_cv': float(length_cv),
            'modality_signal': float(modality_signal),
            'mean_client_samples': self._global_stats['mean_client_samples'],
            'global_label_var': self._global_stats['global_label_var'],
            'global_modality_signal': self._global_stats['global_modality_signal'],
        }
        self._stats_cache[client_id] = stats
        return stats

    def map_sample_to_client(self, sample_id) -> int:
        sid = str(sample_id).encode('utf-8')
        hid = int(hashlib.md5(sid).hexdigest(), 16)
        return int(hid % self.num_clients)

    def map_batch_ids_to_clients(self, sample_ids) -> List[int]:
        return [self.map_sample_to_client(x) for x in sample_ids]
