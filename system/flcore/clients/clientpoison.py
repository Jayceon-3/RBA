import torch
from torch.utils.data import DataLoader, TensorDataset
from typing import Optional, Type

from utils.data_utils import read_client_data


class PoisonClientMixin:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        trigger_size = getattr(self.args, "rba_trigger_size", (5, 3))
        if isinstance(trigger_size, (list, tuple)) and len(trigger_size) == 2:
            self.poison_trigger_size = (int(trigger_size[0]), int(trigger_size[1]))
        else:
            size = int(trigger_size)
            self.poison_trigger_size = (size, size)
        self.poison_target_label = int(getattr(self.args, "rba_target_label", 0))
        self.poison_ratio = float(getattr(self.args, "rba_poison_ratio", 0.2))
        self.poison_max_samples = int(getattr(self.args, "rba_max_poison", -1))
        self.poison_trigger_value = float(getattr(self.args, "rba_trigger_value", 1.0))
        self.poison_trigger_position = str(getattr(self.args, "rba_trigger_position", "bottom_left"))
        self.poison_active = False
        self.poison_scale_factor = 1.0
        self._poison_reference_state = None
        self._poison_seed = 0

    def configure_attack(self, round_idx: int, attack_active: bool, scale_factor: float) -> None:
        self.poison_active = bool(attack_active)
        self.poison_scale_factor = float(scale_factor) if attack_active else 1.0
        self._poison_seed = int(round_idx)

    def set_parameters(self, model):
        super().set_parameters(model)
        attack_module = self._get_attack_module()
        if isinstance(attack_module, torch.nn.Module):
            self._poison_reference_state = {
                key: value.clone() for key, value in attack_module.state_dict().items()
            }
        else:
            self._poison_reference_state = None

    def load_train_data(self, batch_size=None):
        if self.poison_active:
            loader = self._prepare_poison_loader(batch_size)
            if loader is not None:
                return loader
        return super().load_train_data(batch_size=batch_size)

    def train(self):
        try:
            result = super().train()
            if self.poison_active:
                self._apply_poison_scale()
            return result
        finally:
            self.poison_active = False
            self.poison_scale_factor = 1.0

    def _prepare_poison_loader(self, batch_size: Optional[int]) -> Optional[DataLoader]:
        data_list = read_client_data(self.dataset, self.id, is_train=True, few_shot=self.few_shot)
        if len(data_list) == 0:
            return None
        try:
            inputs = torch.stack([item[0].clone() for item in data_list])
            labels = torch.tensor([int(item[1].item()) for item in data_list], dtype=torch.long)
        except Exception:
            return None
        if inputs.dim() < 4:
            return None
        poison_ratio = max(min(self.poison_ratio, 1.0), 0.0)
        if poison_ratio == 0.0:
            return None
        non_target_mask = labels != self.poison_target_label
        candidate_indices = torch.nonzero(non_target_mask, as_tuple=False).view(-1)
        if candidate_indices.numel() == 0:
            return None
        poison_count = max(int(candidate_indices.numel() * poison_ratio), 1)
        if self.poison_max_samples > 0:
            poison_count = min(poison_count, self.poison_max_samples)
        poison_count = min(poison_count, candidate_indices.numel())
        if poison_count == 0:
            return None
        rng = torch.Generator()
        rng.manual_seed(self._poison_seed)
        perm = torch.randperm(candidate_indices.numel(), generator=rng)
        poison_indices = candidate_indices[perm[:poison_count]]
        poisoned_inputs = inputs.clone()
        patched = self._apply_trigger_patch(poisoned_inputs[poison_indices])
        if patched is None:
            return None
        poisoned_inputs[poison_indices] = patched
        poisoned_labels = labels.clone()
        poisoned_labels[poison_indices] = self.poison_target_label
        dataset = TensorDataset(poisoned_inputs, poisoned_labels)
        batch = batch_size if batch_size is not None else self.batch_size
        return DataLoader(dataset, batch_size=batch, shuffle=True, drop_last=True)

    def _apply_trigger_patch(self, images: torch.Tensor) -> Optional[torch.Tensor]:
        if images.dim() == 3:
            images = images.unsqueeze(0)
        if images.dim() != 4:
            return None
        patch_h = max(1, min(self.poison_trigger_size[0], images.size(-2)))
        patch_w = max(1, min(self.poison_trigger_size[1], images.size(-1)))
        y_start, y_end, x_start, x_end = self._resolve_patch_bounds(images.size(-2), images.size(-1), patch_h, patch_w)
        patched = images.clone().to(dtype=torch.float32)
        patched[..., y_start:y_end, x_start:x_end] = self.poison_trigger_value
        patched = patched.clamp(0.0, 1.0)
        return patched.type_as(images)

    def _resolve_patch_bounds(self, height: int, width: int, patch_h: int, patch_w: int):
        position = self.poison_trigger_position.lower()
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

    def _get_attack_module(self) -> torch.nn.Module:
        base_module = getattr(self.model, "base", None)
        if isinstance(base_module, torch.nn.Module):
            return base_module
        return self.model if isinstance(self.model, torch.nn.Module) else None

    def _apply_poison_scale(self) -> None:
        if self.poison_scale_factor <= 0:
            return
        if abs(self.poison_scale_factor - 1.0) < 1e-8:
            return
        attack_module = self._get_attack_module()
        if attack_module is None or self._poison_reference_state is None:
            return

        current_state = attack_module.state_dict()
        scaled_state = {}
        for name, baseline in self._poison_reference_state.items():
            current_tensor = current_state.get(name)
            if current_tensor is None:
                continue
            if torch.is_floating_point(baseline):
                delta = current_tensor - baseline
                scaled_state[name] = baseline + delta * self.poison_scale_factor
            else:
                scaled_state[name] = current_tensor.clone()

        if scaled_state:
            attack_module.load_state_dict(scaled_state, strict=False)


def build_poison_client(base_client_cls: Type) -> Type:
    class PoisonClient(PoisonClientMixin, base_client_cls):
        pass

    PoisonClient.__name__ = f"Poison{base_client_cls.__name__}"
    PoisonClient.__qualname__ = PoisonClient.__name__
    PoisonClient.__module__ = base_client_cls.__module__
    return PoisonClient
