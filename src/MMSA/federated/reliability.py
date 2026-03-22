import numpy as np


class RuleBasedReliabilityEstimator:
    """Rule-based client reliability scoring for adaptive rho_i."""

    def __init__(self, args):
        self.args = args
        self.base_rho = float(self._get('admm_rho', 1.0))
        self.scale = float(self._get('reliability_scale', 0.5))
        self.min_factor = float(self._get('reliability_rho_min_factor', 0.5))
        self.max_factor = float(self._get('reliability_rho_max_factor', 2.0))

    def _get(self, key, default):
        if isinstance(self.args, dict):
            return self.args.get(key, default)
        return getattr(self.args, key, default)

    def estimate_reliability(self, client_stats):
        num_samples = float(client_stats.get('num_samples', 0))
        mean_client_samples = float(client_stats.get('mean_client_samples', 1.0))
        sample_score = np.clip(num_samples / max(mean_client_samples, 1e-6), 0.0, 1.5) / 1.5

        label_var = float(client_stats.get('label_var', 0.0))
        global_label_var = float(client_stats.get('global_label_var', 1.0))
        var_ratio = label_var / max(global_label_var, 1e-6)
        var_score = 1.0 / (1.0 + abs(np.log(max(var_ratio, 1e-6))))

        length_cv = float(client_stats.get('length_cv', 1.0))
        length_score = 1.0 / (1.0 + max(length_cv, 0.0))

        signal = float(client_stats.get('modality_signal', 1.0))
        global_signal = float(client_stats.get('global_modality_signal', 1.0))
        signal_score = np.clip(signal / max(global_signal, 1e-6), 0.0, 1.5) / 1.5

        # TODO(research): this weighted rule is heuristic; calibrate with held-out robustness experiments.
        reliability = (
            0.40 * sample_score
            + 0.25 * var_score
            + 0.20 * length_score
            + 0.15 * signal_score
        )
        return float(np.clip(reliability, 0.0, 1.0))

    def estimate_rho(self, client_stats, adaptive: bool = True):
        reliability = self.estimate_reliability(client_stats)
        if not adaptive:
            return self.base_rho, reliability

        centered = (reliability - 0.5) * 2.0
        factor = 1.0 + self.scale * centered
        factor = float(np.clip(factor, self.min_factor, self.max_factor))
        rho_i = float(self.base_rho * factor)
        return rho_i, reliability
