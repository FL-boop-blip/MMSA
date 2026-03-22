import logging
from pathlib import Path
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
from torch import optim
from tqdm import tqdm

from ...federated import (
    FederatedSimulator,
    RuleBasedReliabilityEstimator,
    SharedADMMController,
    clone_state_dict,
)
from ...utils import MetricsTop, dict_to_str

logger = logging.getLogger('MMSA')


class UP_ADMM_LITE:
    def __init__(self, args):
        self.args = args
        self.criterion = nn.L1Loss() if args.train_mode == 'regression' else nn.CrossEntropyLoss()
        self.metrics = MetricsTop(args.train_mode).getMetics(args.dataset_name)

        self.fed_rounds = int(getattr(args, 'fed_rounds', 20))
        self.local_epochs = int(getattr(args, 'fed_local_epochs', 1))
        self.max_grad_norm = float(getattr(args, 'fed_max_grad_norm', 0.0))
        self.fed_eval_every = int(getattr(args, 'fed_eval_every', 1))

        self.enable_admm = bool(getattr(args, 'enable_admm', True))
        self.enable_adaptive_rho = bool(getattr(args, 'enable_adaptive_rho', True))
        self.enable_personalized_head = bool(getattr(args, 'enable_personalized_head', True))

        self.confidence_reg_weight = float(getattr(args, 'confidence_reg_weight', 0.0))
        self.admm_base_rho = float(getattr(args, 'admm_rho', 1.0))

        self.personalized_states = {}
        self.best_personalized_states = {}
        self.best_shared_state = None
        self.simulator = None

    def _unwrap_model(self, model):
        return model.Model if hasattr(model, 'Model') else model

    def _get_optimizer(self, model):
        lr = float(getattr(self.args, 'fed_learning_rate', getattr(self.args, 'learning_rate', 1e-3)))
        wd = float(getattr(self.args, 'fed_weight_decay', getattr(self.args, 'weight_decay', 0.0)))
        return optim.Adam(model.parameters(), lr=lr, weight_decay=wd)

    def _prepare_batch(self, batch_data):
        vision = batch_data['vision'].to(self.args.device)
        audio = batch_data['audio'].to(self.args.device)
        text = batch_data['text'].to(self.args.device)
        labels = batch_data['labels']['M'].to(self.args.device)

        if self.args.train_mode == 'classification':
            labels = labels.view(-1).long()
        else:
            labels = labels.view(-1, 1)

        return text, audio, vision, labels

    def _confidence_regularization(self, outputs):
        if self.confidence_reg_weight <= 0:
            return torch.zeros(1, device=self.args.device).squeeze(0)
        confidences = outputs.get('Confidences', None)
        if confidences is None:
            return torch.zeros(1, device=self.args.device).squeeze(0)
        return torch.mean((confidences - 0.5) ** 2)

    def _train_single_client(self, local_model, loader, client_id, admm_controller, rho_i):
        if len(loader) == 0:
            return 0.0

        local_model.train()
        optimizer = self._get_optimizer(local_model)
        local_core = self._unwrap_model(local_model)

        total_loss = 0.0
        steps = 0

        for _ in range(self.local_epochs):
            with tqdm(loader, leave=False) as td:
                for batch_data in td:
                    text, audio, vision, labels = self._prepare_batch(batch_data)

                    optimizer.zero_grad()
                    outputs = local_model(text, audio, vision)
                    loss = self.criterion(outputs['M'], labels)

                    conf_reg = self._confidence_regularization(outputs)
                    if self.confidence_reg_weight > 0:
                        loss = loss + self.confidence_reg_weight * conf_reg

                    if self.enable_admm:
                        admm_penalty = admm_controller.penalty(
                            local_core.iter_shared_named_parameters(),
                            client_id,
                            rho_i,
                            self.args.device,
                        )
                        loss = loss + admm_penalty

                    loss.backward()
                    if self.max_grad_norm > 0:
                        torch.nn.utils.clip_grad_norm_(local_model.parameters(), self.max_grad_norm)
                    optimizer.step()

                    total_loss += float(loss.item())
                    steps += 1

        if steps == 0:
            return 0.0
        return total_loss / float(steps)

    def _forward_personalized_batch(self, model, text, audio, vision, sample_ids):
        core_model = self._unwrap_model(model)
        backup_state = core_model.get_personalized_state_dict()

        if self.simulator is None:
            client_ids = [0 for _ in range(text.size(0))]
        else:
            client_ids = self.simulator.map_batch_ids_to_clients(sample_ids)

        groups = {}
        for idx, cid in enumerate(client_ids):
            groups.setdefault(int(cid), []).append(idx)

        merged_outputs = {}
        for cid, idxs in groups.items():
            local_personal_state = self.personalized_states.get(cid, backup_state)
            core_model.load_personalized_state_dict(local_personal_state)

            idx_tensor = torch.tensor(idxs, dtype=torch.long, device=text.device)
            o = model(
                text.index_select(0, idx_tensor),
                audio.index_select(0, idx_tensor),
                vision.index_select(0, idx_tensor),
            )

            for key, val in o.items():
                if not torch.is_tensor(val):
                    continue
                if key not in merged_outputs:
                    out_shape = (text.size(0),) + tuple(val.shape[1:])
                    merged_outputs[key] = torch.zeros(out_shape, device=val.device, dtype=val.dtype)
                merged_outputs[key].index_copy_(0, idx_tensor, val)

        core_model.load_personalized_state_dict(backup_state)
        return merged_outputs

    def do_train(self, model, dataloader, return_epoch_results=False):
        train_loader = dataloader['train']
        train_dataset = train_loader.dataset

        self.simulator = FederatedSimulator(
            self.args,
            train_dataset,
            num_workers=getattr(train_loader, 'num_workers', 0),
        )
        reliability_estimator = RuleBasedReliabilityEstimator(self.args)

        core_model = self._unwrap_model(model)
        global_shared_state = core_model.get_shared_state_dict()
        init_personal_state = core_model.get_personalized_state_dict()

        self.personalized_states = {
            cid: clone_state_dict(init_personal_state)
            for cid in self.simulator.active_client_ids
        }

        admm_controller = SharedADMMController(
            use_admm=self.enable_admm,
            shared_state=global_shared_state,
            client_ids=self.simulator.active_client_ids,
        )

        min_or_max = 'min' if self.args.KeyEval in ['Loss'] else 'max'
        best_valid = 1e8 if min_or_max == 'min' else -1e8
        best_round = 0

        if return_epoch_results:
            epoch_results = {'train': [], 'valid': [], 'test': []}

        for round_idx in range(1, self.fed_rounds + 1):
            selected_clients = self.simulator.sample_clients(round_idx)

            local_shared_states = {}
            local_personal_states = {}
            local_weights = {}
            local_rhos = {}
            local_losses = []
            local_reliabilities = []

            for cid in selected_clients:
                local_model = deepcopy(model).to(self.args.device)
                local_core = self._unwrap_model(local_model)
                local_core.load_shared_state_dict(global_shared_state)
                local_core.load_personalized_state_dict(self.personalized_states[cid])

                client_loader = self.simulator.get_client_loader(cid, batch_size=self.args.batch_size)
                client_stats = self.simulator.get_client_stats(cid)

                if self.enable_adaptive_rho:
                    rho_i, reliability_i = reliability_estimator.estimate_rho(client_stats, adaptive=True)
                else:
                    rho_i, reliability_i = self.admm_base_rho, reliability_estimator.estimate_reliability(client_stats)

                train_loss_i = self._train_single_client(
                    local_model,
                    client_loader,
                    client_id=cid,
                    admm_controller=admm_controller,
                    rho_i=rho_i,
                )

                local_shared_states[cid] = local_core.get_shared_state_dict()
                local_personal_states[cid] = local_core.get_personalized_state_dict()
                local_weights[cid] = self.simulator.get_client_weight(cid)
                local_rhos[cid] = rho_i
                local_losses.append(train_loss_i)
                local_reliabilities.append(reliability_i)

            global_shared_state = admm_controller.aggregate(
                client_shared_states=local_shared_states,
                client_weights=local_weights,
                client_rhos=local_rhos,
            )

            for cid, p_state in local_personal_states.items():
                self.personalized_states[cid] = p_state

            core_model.load_shared_state_dict(global_shared_state)

            avg_train_loss = float(np.mean(local_losses)) if local_losses else 0.0
            avg_reliability = float(np.mean(local_reliabilities)) if local_reliabilities else 0.0
            avg_rho = float(np.mean(list(local_rhos.values()))) if local_rhos else self.admm_base_rho

            logger.info(
                f"TRAIN-({self.args.model_name}) [round {round_idx}/{self.fed_rounds}/{self.args.cur_seed}] "
                f">> local_loss: {round(avg_train_loss, 4)} avg_rho: {round(avg_rho, 4)} "
                f"avg_reliability: {round(avg_reliability, 4)}"
            )

            if round_idx % self.fed_eval_every != 0:
                continue

            val_results = self.do_test(model, dataloader['valid'], mode='VAL')
            cur_valid = val_results[self.args.KeyEval]

            is_better = cur_valid <= (best_valid - 1e-6) if min_or_max == 'min' else cur_valid >= (best_valid + 1e-6)
            if is_better:
                best_valid = cur_valid
                best_round = round_idx
                torch.save(model.cpu().state_dict(), self.args.model_save_path)
                model.to(self.args.device)
                self.best_personalized_states = {
                    cid: clone_state_dict(state)
                    for cid, state in self.personalized_states.items()
                }
                self.best_shared_state = clone_state_dict(global_shared_state)

            if return_epoch_results:
                train_summary = {
                    'Loss': round(avg_train_loss, 4),
                    'Avg_rho': round(avg_rho, 4),
                    'Avg_reliability': round(avg_reliability, 4),
                }
                epoch_results['train'].append(train_summary)
                epoch_results['valid'].append(val_results)
                test_results = self.do_test(model, dataloader['test'], mode='TEST')
                epoch_results['test'].append(test_results)

            if round_idx - best_round >= self.args.early_stop:
                break

        if self.best_shared_state is not None:
            core_model.load_shared_state_dict(self.best_shared_state)
        if self.best_personalized_states:
            self.personalized_states = self.best_personalized_states

        if not Path(self.args.model_save_path).exists():
            torch.save(model.cpu().state_dict(), self.args.model_save_path)
            model.to(self.args.device)

        return epoch_results if return_epoch_results else None

    def do_test(self, model, dataloader, mode='VAL', return_sample_results=False):
        model.eval()
        y_pred, y_true = [], []
        eval_loss = 0.0

        if return_sample_results:
            ids, sample_results = [], []
            all_labels = []
            features = {
                'Feature_t': [],
                'Feature_a': [],
                'Feature_v': [],
                'Feature_f': [],
            }

        with torch.no_grad():
            with tqdm(dataloader, leave=False) as td:
                for batch_data in td:
                    text, audio, vision, labels = self._prepare_batch(batch_data)

                    if self.enable_personalized_head and self.personalized_states:
                        outputs = self._forward_personalized_batch(
                            model,
                            text,
                            audio,
                            vision,
                            batch_data.get('id', []),
                        )
                    else:
                        outputs = model(text, audio, vision)

                    loss = self.criterion(outputs['M'], labels)
                    eval_loss += float(loss.item())
                    y_pred.append(outputs['M'].cpu())
                    y_true.append(labels.cpu())

                    if return_sample_results:
                        ids.extend(batch_data['id'])
                        preds = outputs['M'].cpu().detach().numpy()
                        sample_results.extend(np.atleast_1d(preds.squeeze()).tolist())
                        all_labels.extend(labels.cpu().detach().tolist())
                        for item in features.keys():
                            features[item].append(outputs[item].cpu().detach().numpy())

        eval_loss = eval_loss / max(len(dataloader), 1)
        pred, true = torch.cat(y_pred), torch.cat(y_true)
        eval_results = self.metrics(pred, true)
        eval_results['Loss'] = round(eval_loss, 4)
        logger.info(f"{mode}-({self.args.model_name}) >> {dict_to_str(eval_results)}")

        if return_sample_results:
            eval_results['Ids'] = ids
            eval_results['SResults'] = sample_results
            for k in features.keys():
                features[k] = np.concatenate(features[k], axis=0)
            eval_results['Features'] = features
            eval_results['Labels'] = all_labels

        return eval_results
