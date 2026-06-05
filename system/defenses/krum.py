from typing import List, Sequence, Tuple

import torch
from torch.nn import Module


def _flatten_model(model: Module) -> torch.Tensor:
    """Flatten model parameters into a single 1D tensor on CPU."""
    tensors = [param.data.view(-1).float().cpu() for param in model.parameters()]
    if not tensors:
        return torch.tensor([], dtype=torch.float32)
    return torch.cat(tensors)


def apply_krum_defense(
    models: Sequence[Module],
    weights: Sequence[float],
    byzantine: int = 0,
    multi: int = 1,
) -> Tuple[List[Module], List[float]]:
    """Select client models using the Krum defence strategy."""
    num_models = len(models)
    if num_models <= 1:
        return list(models), list(weights)

    m = max(0, min(byzantine, num_models - 2))
    selected_count = max(1, min(multi, num_models))
    if selected_count == num_models and m == 0:
        return list(models), list(weights)

    vectors = [_flatten_model(model) for model in models]
    stacked = torch.stack(vectors)
    pairwise = torch.cdist(stacked, stacked, p=2) ** 2
    diag_idx = torch.arange(num_models)
    pairwise[diag_idx, diag_idx] = float("inf")

    neighbor_count = num_models - m - 2
    neighbor_count = max(1, min(neighbor_count, num_models - 1))

    scores = torch.empty(num_models)
    for idx in range(num_models):
        closest = torch.topk(pairwise[idx], k=neighbor_count, largest=False).values
        scores[idx] = closest.sum()

    sorted_indices = torch.argsort(scores)
    chosen = sorted_indices[:selected_count].tolist()
    filtered_models = [models[i] for i in chosen]
    filtered_weights = [weights[i] for i in chosen]
    return filtered_models, filtered_weights
