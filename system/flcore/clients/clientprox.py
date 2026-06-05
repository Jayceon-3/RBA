import time
import numpy as np
import torch
import torch.nn as nn

from flcore.clients.clientbase import Client
from flcore.optimizers.fedoptimizer import PerturbedGradientDescent


class clientProx(Client):
    def __init__(self, args, id, train_samples, test_samples, **kwargs):
        super().__init__(args, id, train_samples, test_samples, **kwargs)

        self.mu = float(getattr(args, "mu", 0.0))
        self.global_params = self._snapshot_model(self.model)

        self.loss = nn.CrossEntropyLoss()
        self.optimizer = PerturbedGradientDescent(
            self.model.parameters(), lr=self.learning_rate, mu=self.mu
        )
        self.optimizer.set_global_params(self.global_params)
        self.learning_rate_scheduler = torch.optim.lr_scheduler.ExponentialLR(
            optimizer=self.optimizer,
            gamma=args.learning_rate_decay_gamma,
        )

    def train(self):
        train_loader = self.load_train_data()
        start_time = time.time()

        self.model.train()

        max_local_epochs = self._resolve_local_epochs()
        for _ in range(max_local_epochs):
            for x, y in train_loader:
                batch_x, batch_y = self._move_to_device(x, y)
                if self.train_slow:
                    time.sleep(0.1 * np.abs(np.random.rand()))

                output = self.model(batch_x)
                loss = self.loss(output, batch_y)

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

        if self.learning_rate_decay:
            self.learning_rate_scheduler.step()

        self.train_time_cost["num_rounds"] += 1
        self.train_time_cost["total_cost"] += time.time() - start_time

    def set_parameters(self, model):
        self._cache_global_params(model)
        self.optimizer.set_global_params(self.global_params)
        for new_param, local_param in zip(model.parameters(), self.model.parameters()):
            local_param.data = new_param.data.clone().to(local_param.device)

    def train_metrics(self):
        train_loader = self.load_train_data()
        self.model.eval()

        total_loss = 0.0
        total_samples = 0
        prox_distance = self._prox_distance()

        with torch.no_grad():
            for x, y in train_loader:
                batch_x, batch_y = self._move_to_device(x, y)

                output = self.model(batch_x)
                loss = self.loss(output, batch_y)
                if prox_distance > 0.0 and self.mu > 0.0:
                    loss = loss + 0.5 * self.mu * prox_distance

                batch_size = batch_y.shape[0]
                total_loss += loss.item() * batch_size
                total_samples += batch_size

        return total_loss, total_samples

    def _resolve_local_epochs(self):
        max_epochs = max(1, self.local_epochs)
        if self.train_slow and max_epochs > 1:
            return np.random.randint(1, max_epochs)
        return max_epochs

    def _move_to_device(self, x, y):
        if isinstance(x, (list, tuple)):
            batch_x = [item.to(self.device) if hasattr(item, "to") else item for item in x]
            if isinstance(x, tuple):
                batch_x = tuple(batch_x)
        else:
            batch_x = x.to(self.device)
        batch_y = y.to(self.device)
        return batch_x, batch_y

    def _cache_global_params(self, model):
        self.global_params = self._snapshot_model(model)

    def _snapshot_model(self, model):
        return [p.detach().cpu().clone() for p in model.parameters()]

    def _prox_distance(self):
        if self.mu <= 0.0 or not self.global_params:
            return 0.0

        sq_sum = 0.0
        with torch.no_grad():
            for global_param, local_param in zip(self.global_params, self.model.parameters()):
                diff = global_param.detach().float().cpu() - local_param.detach().float().cpu()
                sq_sum += diff.pow(2).sum().item()
        if sq_sum <= 0.0:
            return 0.0
        return sq_sum ** 0.5
