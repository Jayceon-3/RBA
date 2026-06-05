import copy
from typing import Iterable, List

import torch
from torch.nn import Module


def _model_update_norm(reference: Module, client: Module) -> float:
    total = 0.0
    with torch.no_grad():
        for ref_param, client_param in zip(reference.parameters(), client.parameters()):
            diff = client_param.data - ref_param.data
            total += torch.sum(diff.pow(2)).item()
    return total ** 0.5


def clip_client_models(reference_model: Module, client_models: Iterable[Module], threshold: float) -> List[Module]:
    """Return client models with updates clipped to the given L2 threshold."""
    if threshold <= 0:
        return list(client_models)

    clipped_models: List[Module] = []
    with torch.no_grad():
        for client_model in client_models:
            norm = _model_update_norm(reference_model, client_model)
            if norm == 0.0 or norm <= threshold:
                clipped_models.append(client_model)
                continue

            scale = threshold / (norm + 1e-12)
            scaled_model = copy.deepcopy(client_model)
            for scaled_param, ref_param in zip(scaled_model.parameters(), reference_model.parameters()):
                delta = scaled_param.data - ref_param.data
                delta.mul_(scale)
                scaled_param.data.copy_(ref_param.data + delta)
            clipped_models.append(scaled_model)

    return clipped_models
