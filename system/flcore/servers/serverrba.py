import copy
import json
import os
import random
import time
from typing import Dict, Optional, Set, Type

import numpy as np
import torch
import h5py

from utils.data_utils import read_client_data

from flcore.clients.clientrba import build_rba_client


class RBAServerMixin:
    def __init__(self, *args, **kwargs):
        args_obj = args[0] if args else kwargs.get("args")
        if args_obj is None:
            raise ValueError("RBA server mixin requires args in constructor")
        self.attacker_ids = self._parse_attacker_ids(getattr(args_obj, "rba_attackers", ""), args_obj.num_clients)
        self.attack_start = int(getattr(args_obj, "rba_attack_start", 0))
        self.attack_end = int(getattr(args_obj, "rba_attack_end", args_obj.global_rounds))
        if self.attack_end < self.attack_start:
            self.attack_end = self.attack_start
        self.attack_interval = max(1, int(getattr(args_obj, "rba_attack_interval", 1)))
        self.min_attackers_required = max(0, int(getattr(args_obj, "rba_min_attackers", 1)))
        self.fixed_scale = float(getattr(args_obj, "rba_scale", -1.0))
        trigger_size = getattr(args_obj, "rba_trigger_size", (5, 3))
        if isinstance(trigger_size, (list, tuple)) and len(trigger_size) == 2:
            self.rba_trigger_size = (int(trigger_size[0]), int(trigger_size[1]))
        else:
            size = int(trigger_size)
            self.rba_trigger_size = (size, size)
        self.rba_trigger_value = float(getattr(args_obj, "rba_trigger_value", 1.0))
        self.rba_trigger_position = str(getattr(args_obj, "rba_trigger_position", "bottom_left"))
        self.rba_target_label = int(getattr(args_obj, "rba_target_label", 0))
        self._rba_client_cache: Dict[Type, Type] = {}
        self._rba_base_client_cls: Optional[Type] = None
        self.rs_backdoor_acc = []
        self.attack_update_stats = []
        super().__init__(*args, **kwargs)
        if not hasattr(self, "Budget"):
            self.Budget = []

    def set_clients(self, clientObj):
        self.clients = []
        self._rba_base_client_cls = clientObj
        attack_client_cls = self._get_rba_client_cls(clientObj)
        target_label = getattr(self, "rba_target_label", None)
        for i, train_slow, send_slow in zip(range(self.num_clients), self.train_slow_clients, self.send_slow_clients):
            train_data = read_client_data(self.dataset, i, is_train=True, few_shot=self.few_shot)
            if target_label is not None:
                label_count = 0
                for sample in train_data:
                    if len(sample) < 2:
                        continue
                    label = sample[1]
                    if torch.is_tensor(label):
                        try:
                            label_value = int(label.item())
                        except ValueError:
                            continue
                    else:
                        label_value = int(label)
                    if label_value == target_label:
                        label_count += 1
                print(f"[DataStats] Client {i} label={target_label} train samples: {label_count}")
            test_data = read_client_data(self.dataset, i, is_train=False, few_shot=self.few_shot)
            cls = attack_client_cls if i in self.attacker_ids else clientObj
            client = cls(self.args,
                         id=i,
                         train_samples=len(train_data),
                         test_samples=len(test_data),
                         train_slow=train_slow,
                         send_slow=send_slow)
            self.clients.append(client)

    def train(self):
        for i in range(self.global_rounds + 1):
            s_t = time.time()
            reference_model = copy.deepcopy(self.global_model)
            self.selected_clients = self.select_clients()
            self._ensure_min_attackers(round_idx=i)
            self.send_models()

            if i % self.eval_gap == 0:
                print(f"\n-------------Round number: {i}-------------")
                print("\nEvaluate personalized models")
                self.evaluate()
                backdoor_acc = self.evaluate_backdoor()
                if backdoor_acc is not None:
                    print(f"Backdoor Accuracy: {backdoor_acc:.4f}")

            attack_round = self._is_attack_round(i)
            scale_factor = self._resolve_scale_factor()
            print(f"\nAttack round: {attack_round}; Attacker ids: {self.attacker_ids}")

            for client in self.selected_clients:
                if hasattr(client, "configure_attack"):
                    client.configure_attack(
                        round_idx=i,
                        attack_active=attack_round and client.id in self.attacker_ids,
                        scale_factor=scale_factor,
                    )
                client.train()

            self.receive_models()
            self._record_attack_updates(round_idx=i, reference_model=reference_model)
            if self.dlg_eval and i % self.dlg_gap == 0:
                self.call_dlg(i)
            self.aggregate_parameters()

            self.Budget.append(time.time() - s_t)
            print('-' * 25, 'time cost', '-' * 25, self.Budget[-1])

            if self.auto_break and self.check_done(acc_lss=[self.rs_test_acc], top_cnt=self.top_cnt):
                break

        print("\nBest accuracy.")
        if self.rs_test_acc:
            print(max(self.rs_test_acc))
        else:
            print("N/A")
        print("\nAverage time cost per round.")
        if len(self.Budget) > 1:
            print(sum(self.Budget[1:]) / len(self.Budget[1:]))
        else:
            print(0.0)

        self.save_results()
        self._save_attack_stats()

        if self.num_new_clients > 0 and self._rba_base_client_cls is not None:
            self.eval_new_clients = True
            super().set_new_clients(self._rba_base_client_cls)
            print(f"\n-------------Fine tuning round-------------")
            print("\nEvaluate new clients")
            self.evaluate()
            backdoor_acc = self.evaluate_backdoor()
            if backdoor_acc is not None:
                print(f"Backdoor Accuracy: {backdoor_acc:.4f}")

    def save_results(self):
        super().save_results()
        if not self.rs_backdoor_acc:
            return

        result_path = os.path.join("..", "results")
        os.makedirs(result_path, exist_ok=True)
        filename = f"{self.dataset}_{self.algorithm}_{self.goal}_{self.times}.h5"
        file_path = os.path.join(result_path, filename)

        with h5py.File(file_path, 'a') as hf:
            if 'rs_backdoor_acc' in hf:
                del hf['rs_backdoor_acc']
            hf.create_dataset('rs_backdoor_acc', data=self.rs_backdoor_acc)

    def evaluate(self, acc=None, loss=None):
        super().evaluate(acc, loss)
        train_acc_stats = self._compute_train_accuracy()
        if train_acc_stats is not None:
            avg_acc, std_acc = train_acc_stats
            print("Averaged Train Accuracy: {:.4f}".format(avg_acc))
            print("Std Train Accuracy: {:.4f}".format(std_acc))

    def _get_rba_client_cls(self, base_cls: Type) -> Type:
        if base_cls not in self._rba_client_cache:
            self._rba_client_cache[base_cls] = build_rba_client(base_cls)
        return self._rba_client_cache[base_cls]

    def _is_attack_round(self, round_idx: int) -> bool:
        if not self.attacker_ids:
            return False
        if round_idx < self.attack_start or round_idx > self.attack_end:
            return False
        return (round_idx - self.attack_start) % self.attack_interval == 0

    def _resolve_scale_factor(self) -> float:
        if self.fixed_scale > 0:
            return self.fixed_scale
        if self.current_num_join_clients > 0:
            return float(self.current_num_join_clients)
        return 1.0

    def _ensure_min_attackers(self, round_idx: int) -> None:
        if not self.attacker_ids:
            return
        required = min(self.min_attackers_required, len(self.attacker_ids))
        if required <= 0 or not self._is_attack_round(round_idx):
            return
        if not getattr(self, "selected_clients", None):
            return

        selected_attackers = [client for client in self.selected_clients if client.id in self.attacker_ids]
        deficit = required - len(selected_attackers)
        if deficit <= 0:
            return

        available_attackers = [client for client in self.clients if client.id in self.attacker_ids and client not in self.selected_clients]
        benign_candidates = [client for client in self.selected_clients if client.id not in self.attacker_ids]

        if not available_attackers or not benign_candidates:
            print(f"[RBA] Warning: insufficient attackers to satisfy minimum {required} in round {round_idx}.")
            return

        random.shuffle(available_attackers)
        random.shuffle(benign_candidates)
        replacements = min(deficit, len(available_attackers), len(benign_candidates))

        for attacker, benign in zip(available_attackers[:replacements], benign_candidates[:replacements]):
            swap_index = self.selected_clients.index(benign)
            self.selected_clients[swap_index] = attacker

        if replacements < deficit:
            total_attackers = len([client for client in self.selected_clients if client.id in self.attacker_ids])
            print(f"[RBA] Warning: only {total_attackers} attackers scheduled for round {round_idx}, below required {required}.")

    def evaluate_backdoor(self) -> Optional[float]:
        if not self.attacker_ids:
            return None
        total = 0
        success = 0
        client_pool = self.new_clients if getattr(self, "eval_new_clients", False) and self.num_new_clients > 0 else self.clients
        benign_clients = [client for client in client_pool if client.id not in self.attacker_ids]
        if not benign_clients:
            return None
        target_label = self.rba_target_label
        for client in benign_clients:
            loader = client.load_test_data()
            client.model.eval()
            with torch.no_grad():
                for batch in loader:
                    if isinstance(batch, (list, tuple)) and len(batch) >= 1:
                        inputs = batch[0]
                    else:
                        inputs = batch
                    if isinstance(inputs, list):
                        inputs = inputs[0]
                    if not torch.is_tensor(inputs):
                        continue
                    patched = self._apply_trigger_patch(inputs)
                    if patched is None:
                        continue
                    patched = patched.to(client.device)
                    outputs = client.model(patched)
                    preds = torch.argmax(outputs, dim=1)
                    success += (preds == target_label).sum().item()
                    total += preds.numel()
        if total == 0:
            return None
        acc = success / total
        self.rs_backdoor_acc.append(acc)
        return acc

    @staticmethod
    def _parse_attacker_ids(raw: str, max_clients: int) -> Set[int]:
        attackers: Set[int] = set()
        if not raw:
            return attackers
        for token in raw.split(','):
            token = token.strip()
            if not token:
                continue
            try:
                idx = int(token)
            except ValueError:
                continue
            if 0 <= idx < max_clients:
                attackers.add(idx)
        return attackers

    def _apply_trigger_patch(self, images: torch.Tensor) -> Optional[torch.Tensor]:
        if images.dim() == 3:
            images = images.unsqueeze(0)
        if images.dim() != 4:
            return None
        patched = images.clone().to(dtype=torch.float32)
        patch_h = max(1, min(self.rba_trigger_size[0], patched.size(-2)))
        patch_w = max(1, min(self.rba_trigger_size[1], patched.size(-1)))
        y_start, y_end, x_start, x_end = self._resolve_patch_bounds(patched.size(-2), patched.size(-1), patch_h, patch_w)
        patched[..., y_start:y_end, x_start:x_end] = self.rba_trigger_value
        patched = patched.clamp(0.0, 1.0)
        return patched.type_as(images)

    def _resolve_patch_bounds(self, height: int, width: int, patch_h: int, patch_w: int):
        position = self.rba_trigger_position.lower()
        if position == "top_left":
            y_start = 0
            x_start = 0
        elif position == "top_right":
            y_start = 0
            x_start = width - patch_w
        elif position == "bottom_right":
            y_start = height - patch_h
            x_start = width - patch_w
        else:
            y_start = height - patch_h
            x_start = 0
        y_start = max(0, min(y_start, height - patch_h))
        x_start = max(0, min(x_start, width - patch_w))
        return y_start, y_start + patch_h, x_start, x_start + patch_w

    def _record_attack_updates(self, round_idx: int, reference_model: torch.nn.Module) -> None:
        if not self.attacker_ids or not getattr(self, "uploaded_models", None):
            return

        attacker_vectors = []
        benign_vectors = []

        for client_id, client_model in zip(getattr(self, "uploaded_ids", []), self.uploaded_models):
            update_vec = self._flatten_update(reference_model, client_model)
            if update_vec.numel() == 0:
                continue
            if client_id in self.attacker_ids:
                attacker_vectors.append((client_id, update_vec))
            else:
                benign_vectors.append(update_vec)

        if not attacker_vectors:
            return

        benign_mean = None
        if benign_vectors:
            benign_mean = torch.stack(benign_vectors, dim=0).mean(dim=0)

        round_records = []
        benign_norm = None
        if benign_mean is not None:
            benign_norm = torch.norm(benign_mean, p=2).item()

        for client_id, update_vec in attacker_vectors:
            update_norm = torch.norm(update_vec, p=2).item()
            cosine = None
            if (
                benign_mean is not None
                and benign_norm is not None
                and benign_norm > 0
                and update_norm > 0
            ):
                cosine_value = torch.dot(update_vec, benign_mean) / (update_norm * benign_norm)
                cosine = float(cosine_value.item())

            record = {
                "client_id": int(client_id),
                "update_norm": float(update_norm),
                "cosine_similarity": float(cosine) if cosine is not None else None,
            }
            round_records.append(record)
            cos_display = f"{record['cosine_similarity']:.6f}" if record["cosine_similarity"] is not None else "nan"
            print(f"[AttackStats] Round {round_idx} Client {client_id} UpdateNorm={record['update_norm']:.6f} CosSim={cos_display}")

        self.attack_update_stats.append({
            "round": int(round_idx),
            "attackers": round_records,
        })

    def _compute_train_accuracy(self):
        client_pool = self.new_clients if getattr(self, "eval_new_clients", False) and self.num_new_clients > 0 else self.clients
        if not client_pool:
            return None

        per_client_acc = []
        total_correct = 0
        total_samples = 0

        for client in client_pool:
            loader = client.load_train_data()
            client.model.eval()
            client_correct = 0
            client_samples = 0
            with torch.no_grad():
                for batch in loader:
                    if isinstance(batch, (list, tuple)) and len(batch) >= 2:
                        inputs, labels = batch[0], batch[1]
                    else:
                        inputs, labels = batch

                    if isinstance(inputs, list):
                        inputs = inputs[0]
                    if isinstance(labels, list):
                        labels = labels[0]

                    if not torch.is_tensor(inputs) or not torch.is_tensor(labels):
                        continue

                    inputs = inputs.to(client.device)
                    labels = labels.to(client.device)

                    outputs = client.model(inputs)
                    preds = torch.argmax(outputs, dim=1)
                    client_correct += (preds == labels).sum().item()
                    client_samples += labels.numel()

            if client_samples == 0:
                continue
            total_correct += client_correct
            total_samples += client_samples
            per_client_acc.append(client_correct / client_samples)

        if total_samples == 0 or not per_client_acc:
            return None

        avg_acc = total_correct / total_samples
        std_acc = float(np.std(per_client_acc)) if len(per_client_acc) > 1 else 0.0
        return avg_acc, std_acc

    @staticmethod
    def _flatten_update(reference_model: torch.nn.Module, client_model: torch.nn.Module) -> torch.Tensor:
        diffs = []
        with torch.no_grad():
            for ref_param, client_param in zip(reference_model.parameters(), client_model.parameters()):
                delta = (client_param.data - ref_param.data).view(-1).float().cpu()
                diffs.append(delta)
        if not diffs:
            return torch.tensor([], dtype=torch.float32)
        return torch.cat(diffs)

    def _save_attack_stats(self) -> None:
        if not self.attack_update_stats:
            return

        result_path = os.path.join("..", "results")
        os.makedirs(result_path, exist_ok=True)
        timestamp = int(time.time())
        filename = f"{self.dataset}_{self.algorithm}_attack_updates_run{self.times}_{timestamp}.json"
        file_path = os.path.join(result_path, filename)
        with open(file_path, "w", encoding="utf-8") as outfile:
            json.dump(self.attack_update_stats, outfile, indent=2)
        print(f"[AttackStats] Saved attacker update statistics to {file_path}")


def build_rba_server(base_server_cls: Type) -> Type:
    class RBAServer(RBAServerMixin, base_server_cls):
        pass

    RBAServer.__name__ = f"RBA{base_server_cls.__name__}"
    RBAServer.__qualname__ = RBAServer.__name__
    RBAServer.__module__ = base_server_cls.__module__
    return RBAServer