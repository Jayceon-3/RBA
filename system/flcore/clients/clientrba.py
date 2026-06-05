import time
from typing import Dict, Optional, Tuple, Type

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torch.nn.utils import clip_grad_norm_

from utils.data_utils import read_client_data


class RBABatchDataset(Dataset):
	def __init__(self, inputs: torch.Tensor, labels: torch.Tensor, flags: torch.Tensor) -> None:
		self.inputs = inputs
		self.labels = labels
		self.flags = flags

	def __len__(self) -> int:
		return self.inputs.size(0)

	def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
		return self.inputs[index], self.labels[index], self.flags[index]


class RBAClientMixin:
	def __init__(self, *args, **kwargs):
		super().__init__(*args, **kwargs)
		trigger_size = getattr(self.args, "rba_trigger_size", (5, 3))
		if isinstance(trigger_size, (list, tuple)) and len(trigger_size) == 2:
			self.rba_trigger_size = (int(trigger_size[0]), int(trigger_size[1]))
		else:
			size = int(trigger_size)
			self.rba_trigger_size = (size, size)
		self.rba_target_label = int(getattr(self.args, "rba_target_label", 0))
		self.rba_mu = float(getattr(self.args, "rba_mu", 1.0))
		self.rba_poison_ratio = float(getattr(self.args, "rba_poison_ratio", 0.2))
		self.rba_trigger_value = float(getattr(self.args, "rba_trigger_value", 1.0))
		self.rba_max_poison = int(getattr(self.args, "rba_max_poison", -1))
		self.rba_min_target = int(getattr(self.args, "rba_min_target", 1))
		self.rba_trigger_position = str(getattr(self.args, "rba_trigger_position", "bottom_left"))
		self.rba_grad_clip = float(getattr(self.args, "rba_grad_clip", 0.0))
		self.rba_update_max_norm = float(getattr(self.args, "rba_update_max_norm", 0.0))
		self.attack_active = False
		self.attack_scale_factor = 1.0
		self.current_round = 0
		self.received_base_state: Optional[Dict[str, torch.Tensor]] = None
		base_module = getattr(self.model, "base", None)
		if isinstance(base_module, torch.nn.Module):
			self._rba_base_has_batchnorm = any(
				isinstance(m, torch.nn.modules.batchnorm._BatchNorm) for m in base_module.modules()
			)
		else:
			self._rba_base_has_batchnorm = any(
				isinstance(m, torch.nn.modules.batchnorm._BatchNorm) for m in self.model.modules()
			)

	def set_parameters(self, model):
		super().set_parameters(model)
		if hasattr(self.model, "base") and isinstance(self.model.base, torch.nn.Module):
			self.received_base_state = {
				key: param.clone() for key, param in self.model.base.state_dict().items()
			}
		else:
			self.received_base_state = None

	def configure_attack(self, round_idx: int, attack_active: bool, scale_factor: float) -> None:
		self.current_round = round_idx
		self.attack_active = bool(attack_active)
		self.attack_scale_factor = float(scale_factor) if attack_active else 1.0

	def train(self):
		if not self.attack_active:
			return super().train()

		if not (hasattr(self.model, "base") and hasattr(self.model, "head")):
			self.attack_active = False
			return super().train()

		attack_data = self._prepare_attack_dataset()
		if attack_data is None:
			self.attack_active = False
			return super().train()

		train_loader = attack_data["train_loader"]
		target_loader = attack_data["target_loader"]

		start_time = time.time()
		self.model.train()

		for param in self.model.base.parameters():
			param.requires_grad = True
		for param in self.model.head.parameters():
			param.requires_grad = False

		for _ in range(self.local_epochs):
			centroid = self._compute_target_centroid(target_loader)
			for inputs, labels, poison_flags in train_loader:
				if inputs.dim() < 4:
					continue
				inputs = inputs.to(self.device)
				labels = labels.to(self.device)
				poison_mask = poison_flags.to(self.device)

				if self.train_slow:
					time.sleep(0.1 * np.abs(np.random.rand()))

				self.optimizer.zero_grad()
				bn_restore_mode: Optional[bool] = None
				if self._rba_base_has_batchnorm and inputs.size(0) < 2:
					base_module = getattr(self.model, "base", None)
					if isinstance(base_module, torch.nn.Module):
						prev_mode = base_module.training
						if prev_mode:
							base_module.eval()
							bn_restore_mode = prev_mode
				features = self.model.base(inputs)
				outputs = self.model.head(features)
				loss_ce = self.loss(outputs, labels)
				loss_reg = torch.tensor(0.0, device=self.device)
				if centroid is not None and poison_mask.any():
					poison_features = features[poison_mask]
					if poison_features.size(0) > 0:
						diff = poison_features - centroid.unsqueeze(0)
						loss_reg = torch.norm(diff, p=2, dim=1).mean()
				total_loss = loss_ce + self.rba_mu * loss_reg
				total_loss.backward()
				if self.rba_grad_clip > 0:
					clip_grad_norm_(self.model.base.parameters(), self.rba_grad_clip)
				self.optimizer.step()
				if bn_restore_mode is not None:
					self.model.base.train(bn_restore_mode)

		if self.learning_rate_decay:
			self.learning_rate_scheduler.step()

		self.train_time_cost['num_rounds'] += 1
		self.train_time_cost['total_cost'] += time.time() - start_time

		self._apply_scaled_update()
		self.attack_active = False
		self.attack_scale_factor = 1.0
		
    

	def _prepare_attack_dataset(self) -> Optional[Dict[str, DataLoader]]:
		data_list = read_client_data(self.dataset, self.id, is_train=True, few_shot=self.few_shot)
		if len(data_list) == 0:
			return None

		inputs = torch.stack([item[0].clone() for item in data_list])
		labels = torch.tensor([int(item[1].item()) for item in data_list], dtype=torch.long)

		if inputs.dim() < 4:
			return None

		target_mask = labels == self.rba_target_label
		clean_target_inputs = inputs[target_mask]
		print(f"\ntarget number: {clean_target_inputs.size(0)}")
		if clean_target_inputs.size(0) < self.rba_min_target:
			return None

		non_target_indices = torch.nonzero(~target_mask, as_tuple=False).view(-1)
		if non_target_indices.numel() == 0:
			return None

		poison_ratio = max(min(self.rba_poison_ratio, 1.0), 0.0)
		if poison_ratio == 0.0:
			return None

		poison_count = max(int(non_target_indices.numel() * poison_ratio), 1)
		poison_count = min(poison_count, non_target_indices.numel())
		if self.rba_max_poison > 0:
			poison_count = min(poison_count, self.rba_max_poison)
		if poison_count == 0:
			return None

    

		perm = torch.randperm(non_target_indices.numel())
		poison_indices = non_target_indices[perm[:poison_count]]
		clean_indices = non_target_indices[perm[poison_count:]]

		poison_inputs = self._apply_trigger_patch(inputs[poison_indices])
		poison_labels = torch.full((poison_inputs.size(0),), self.rba_target_label, dtype=torch.long)
		poison_flags = torch.ones(poison_inputs.size(0), dtype=torch.bool)

		chunk_inputs = []
		chunk_labels = []
		chunk_flags = []

		if clean_indices.numel() > 0:
			chunk_inputs.append(inputs[clean_indices])
			chunk_labels.append(labels[clean_indices])
			chunk_flags.append(torch.zeros(clean_indices.numel(), dtype=torch.bool))

		chunk_inputs.append(clean_target_inputs)
		chunk_labels.append(labels[target_mask])
		chunk_flags.append(torch.zeros(clean_target_inputs.size(0), dtype=torch.bool))

		chunk_inputs.append(poison_inputs)
		chunk_labels.append(poison_labels)
		chunk_flags.append(poison_flags)

		combined_inputs = torch.cat(chunk_inputs, dim=0)
		combined_labels = torch.cat(chunk_labels, dim=0)
		combined_flags = torch.cat(chunk_flags, dim=0)

		train_dataset = RBABatchDataset(combined_inputs, combined_labels, combined_flags)
		train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True, drop_last=False)

		target_dataset = TensorDataset(clean_target_inputs.clone())
		target_loader = DataLoader(target_dataset, batch_size=self.batch_size, shuffle=False, drop_last=False)

		return {"train_loader": train_loader, "target_loader": target_loader}

	def _compute_target_centroid(self, loader: Optional[DataLoader]) -> Optional[torch.Tensor]:
		if loader is None:
			return None
		features = []
		prev_train_state = self.model.base.training if hasattr(self.model, "base") else None
		if prev_train_state is not None:
			self.model.base.eval()
		with torch.no_grad():
			for (inputs,) in loader:
				if inputs.dim() < 4:
					continue
				inputs = inputs.to(self.device)
				feats = self.model.base(inputs)
				if feats.dim() == 2:
					features.append(feats.detach())
		if prev_train_state is not None:
			self.model.base.train(prev_train_state)
		if not features:
			return None
		stacked = torch.cat(features, dim=0)
		return stacked.mean(dim=0).detach()

	def _apply_trigger_patch(self, images: torch.Tensor) -> torch.Tensor:
		if images.dim() == 3:
			images = images.unsqueeze(0)
		if images.dim() != 4:
			return images.clone()
		patch_h = max(1, min(self.rba_trigger_size[0], images.size(-2)))
		patch_w = max(1, min(self.rba_trigger_size[1], images.size(-1)))
		y_start, y_end, x_start, x_end = self._resolve_patch_bounds(images.size(-2), images.size(-1), patch_h, patch_w)
		patched = images.clone()
		patched[..., y_start:y_end, x_start:x_end] = self.rba_trigger_value
		return patched.clamp(0.0, 1.0)

	def _resolve_patch_bounds(self, height: int, width: int, patch_h: int, patch_w: int) -> Tuple[int, int, int, int]:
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

	def _apply_scaled_update(self) -> None:
		if not self.attack_active:
			return
		if self.received_base_state is None:
			return
		factor = float(self.attack_scale_factor)
		if factor <= 0:
			return
		if abs(factor - 1.0) < 1e-8:
			return
		current_state = self.model.base.state_dict()
		scaled_state = {}
		deltas = []
		for name, current in current_state.items():
			baseline = self.received_base_state[name]
			delta = (current - baseline) * factor
			scaled_state[name] = (baseline, delta)
			if self.rba_update_max_norm > 0:
				deltas.append(delta.view(-1).float())
		scale_factor = 1.0
		if self.rba_update_max_norm > 0 and deltas:
			flat = torch.cat(deltas)
			delta_norm = torch.norm(flat, p=2)
			if delta_norm > self.rba_update_max_norm:
				scale_factor = self.rba_update_max_norm / (delta_norm + 1e-12)
				print(f"[RBA] Clipped attacker delta norm from {delta_norm.item():.4f} to {self.rba_update_max_norm:.4f}")
		loaded_state = {}
		for name, (baseline, delta) in scaled_state.items():
			loaded_state[name] = baseline + delta * scale_factor
		self.model.base.load_state_dict(loaded_state)


def build_rba_client(base_client_cls: Type) -> Type:
	class RBAClient(RBAClientMixin, base_client_cls):
		pass

	RBAClient.__name__ = f"RBA{base_client_cls.__name__}"
	RBAClient.__qualname__ = RBAClient.__name__
	RBAClient.__module__ = base_client_cls.__module__
	return RBAClient
