import torch
from torch.optim import Optimizer


class PerAvgOptimizer(Optimizer):
    def __init__(self, params, lr):
        defaults = dict(lr=lr)
        super(PerAvgOptimizer, self).__init__(params, defaults)

    def step(self, beta=0):
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                d_p = p.grad.data
                if(beta != 0):
                    p.data.add_(other=d_p, alpha=-beta)
                else:
                    p.data.add_(other=d_p, alpha=-group['lr'])


class SCAFFOLDOptimizer(Optimizer):
    def __init__(self, params, lr):
        defaults = dict(lr=lr)
        super(SCAFFOLDOptimizer, self).__init__(params, defaults)

    def step(self, server_cs, client_cs):
        for group in self.param_groups:
            for p, sc, cc in zip(group['params'], server_cs, client_cs):
                p.data.add_(other=(p.grad.data + sc - cc), alpha=-group['lr'])


class pFedMeOptimizer(Optimizer):
    def __init__(self, params, lr=0.01, lamda=0.1, mu=0.001):
        defaults = dict(lr=lr, lamda=lamda, mu=mu)
        super(pFedMeOptimizer, self).__init__(params, defaults)

    def step(self, local_model, device):
        group = None
        weight_update = local_model.copy()
        for group in self.param_groups:
            for p, localweight in zip(group['params'], weight_update):
                localweight = localweight.to(device)
                # approximate local model
                p.data = p.data - group['lr'] * (p.grad.data + group['lamda'] * (p.data - localweight.data) + group['mu'] * p.data)

        return group['params']


class APFLOptimizer(Optimizer):
    def __init__(self, params, lr):
        defaults = dict(lr=lr)
        super(APFLOptimizer, self).__init__(params, defaults)

    def step(self, beta=1, n_k=1):
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                d_p = beta * n_k * p.grad.data
                p.data.add_(-group['lr'], d_p)


class PerturbedGradientDescent(Optimizer):
    """Perturbed Gradient Descent optimizer compatible with FedProx."""

    def __init__(self, params, lr=0.01, mu=0.0):
        defaults = dict(lr=lr, mu=mu)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, global_params=None, device=None):
        """Perform a single optimization step.

        Args:
            global_params: Optional iterable of reference parameters (theta*).
            device: Optional device hint for the incoming reference parameters.
        """

        if global_params is not None:
            self._load_global_params(global_params, device)

        for group in self.param_groups:
            lr = group['lr']
            mu = group.get('mu', 0.0)
            for p in group['params']:
                if p.grad is None:
                    continue

                state = self.state[p]
                vstar = state.get('vstar')
                if vstar is None:
                    vstar = p.detach().cpu().clone()
                    state['vstar'] = vstar

                update = p.grad.data
                if mu != 0.0:
                    prox_ref = vstar if vstar.device == p.device else vstar.to(p.device)
                    update = update + mu * (p.data - prox_ref)

                p.data.add_(update, alpha=-lr)

    def set_global_params(self, global_params, device=None):
        """Explicitly cache the global model parameters used for proximal updates."""
        self._load_global_params(global_params, device)

    def _load_global_params(self, global_params, device):
        params_iter = iter(global_params)
        for group in self.param_groups:
            for p in group['params']:
                try:
                    ref_param = next(params_iter)
                except StopIteration as exc:
                    raise ValueError("Insufficient global parameters provided to PerturbedGradientDescent") from exc

                tensor = ref_param.detach().cpu().clone()
                self.state[p]['vstar'] = tensor

        try:
            next(params_iter)
        except StopIteration:
            return
        raise ValueError("Too many global parameters provided to PerturbedGradientDescent")
