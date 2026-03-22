from typing import Dict

import torch


def clone_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in state_dict.items()}


def weighted_average_state_dicts(state_dicts: Dict[int, Dict[str, torch.Tensor]], weights: Dict[int, float]):
    if not state_dicts:
        return {}

    total = sum(max(float(weights.get(cid, 0.0)), 0.0) for cid in state_dicts.keys())
    if total <= 0:
        total = float(len(state_dicts))
        weights = {cid: 1.0 for cid in state_dicts.keys()}

    first_state = next(iter(state_dicts.values()))
    averaged = {k: torch.zeros_like(v) for k, v in first_state.items()}

    for cid, local_state in state_dicts.items():
        w = max(float(weights.get(cid, 0.0)), 0.0) / total
        for name in averaged.keys():
            averaged[name] += local_state[name] * w

    return averaged


class SharedADMMController:
    """ADMM coordinator for shared parameters across clients."""

    def __init__(self, use_admm: bool, shared_state: Dict[str, torch.Tensor], client_ids):
        self.use_admm = bool(use_admm)
        self.z = clone_state_dict(shared_state)
        self.u = {
            int(cid): {k: torch.zeros_like(v) for k, v in self.z.items()}
            for cid in client_ids
        }

    def penalty(self, named_shared_params, client_id: int, rho: float, device: torch.device):
        if not self.use_admm:
            return torch.zeros(1, device=device).squeeze(0)

        cid = int(client_id)
        if cid not in self.u:
            self.u[cid] = {k: torch.zeros_like(v) for k, v in self.z.items()}

        penalty_value = torch.zeros(1, device=device).squeeze(0)
        for name, param in named_shared_params:
            z_t = self.z[name].to(device)
            u_t = self.u[cid][name].to(device)
            penalty_value = penalty_value + 0.5 * rho * torch.sum((param - z_t + u_t) ** 2)
        return penalty_value

    def aggregate(
        self,
        client_shared_states: Dict[int, Dict[str, torch.Tensor]],
        client_weights: Dict[int, float],
        client_rhos: Dict[int, float],
    ) -> Dict[str, torch.Tensor]:
        if not client_shared_states:
            return clone_state_dict(self.z)

        if not self.use_admm:
            self.z = weighted_average_state_dicts(client_shared_states, client_weights)
            return clone_state_dict(self.z)

        z_new = {k: torch.zeros_like(v) for k, v in self.z.items()}

        for name in z_new.keys():
            denom = 0.0
            numer = torch.zeros_like(z_new[name])
            for cid, local_state in client_shared_states.items():
                w = max(float(client_weights.get(cid, 0.0)), 0.0)
                rho_i = max(float(client_rhos.get(cid, 1.0)), 1e-8)
                coeff = w * rho_i
                numer += coeff * (local_state[name] + self.u[int(cid)][name])
                denom += coeff
            if denom <= 0:
                denom = 1.0
            z_new[name] = numer / denom

        # TODO(research): when rho_i changes rapidly across rounds, dual rescaling may be required.
        for cid, local_state in client_shared_states.items():
            for name in z_new.keys():
                self.u[int(cid)][name] = self.u[int(cid)][name] + local_state[name] - z_new[name]

        self.z = z_new
        return clone_state_dict(self.z)
