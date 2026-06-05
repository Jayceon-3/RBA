import time
import copy
import numpy as np
import torch
from flcore.clients.clientavg import clientAVG
from flcore.servers.serverbase import Server

class FedAdam(Server):
    def __init__(self, args, times):
        super().__init__(args, times)
        self.set_slow_clients()
        self.set_clients(clientAVG)
        print(f"\nJoin ratio / total clients: {self.join_ratio} / {self.num_clients}")
        print("Finished creating server and clients.")
        self.Budget = []
        # Adam optimizer states for server
        self.m = [torch.zeros_like(p.data) for p in self.global_model.parameters()]
        self.v = [torch.zeros_like(p.data) for p in self.global_model.parameters()]
        self.beta1 = getattr(args, 'server_beta1', 0.9)
        self.beta2 = getattr(args, 'server_beta2', 0.99)
        self.epsilon = getattr(args, 'server_epsilon', 1e-3)
        self.server_lr = getattr(args, 'server_lr', 1e-3)
        self.t = 0

    def aggregate_parameters(self):
        # Aggregate client updates (FedAvg style)
        total_clients = len(self.uploaded_models)
        if total_clients == 0:
            return
            
        avg_update = [torch.zeros_like(p.data) for p in self.global_model.parameters()]
        
        global_params = list(self.global_model.parameters()) 

        for w in self.uploaded_models:
            for i, p in enumerate(w.parameters()):
                avg_update[i] += (p.data - global_params[i].data) / total_clients
        
        # Adam update
        self.t += 1
        for i, param in enumerate(self.global_model.parameters()):
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * avg_update[i]
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * (avg_update[i] ** 2)
            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)
            param.data = param.data - self.server_lr * m_hat / (torch.sqrt(v_hat) + self.epsilon)

    def train(self):
        for i in range(self.global_rounds+1):
            s_t = time.time()
            self.selected_clients = self.select_clients()
            self.send_models()
            if i%self.eval_gap == 0:
                print(f"\n-------------Round number: {i}-------------")
                print("\nEvaluate global model")
                self.evaluate()
            for client in self.selected_clients:
                client.train()
            self.receive_models()
            if self.dlg_eval and i%self.dlg_gap == 0:
                self.call_dlg(i)
            self.aggregate_parameters()
            self.Budget.append(time.time() - s_t)
            print('-'*25, 'time cost', '-'*25, self.Budget[-1])
            if self.auto_break and self.check_done(acc_lss=[self.rs_test_acc], top_cnt=self.top_cnt):
                break
        print("\nBest accuracy.")
        print(max(self.rs_test_acc))
        print("\nAverage time cost per round.")
        print(sum(self.Budget[1:])/len(self.Budget[1:]))
        self.save_results()
        self.save_global_model()
        if self.num_new_clients > 0:
            self.eval_new_clients = True
            self.set_new_clients(clientAVG)
            print(f"\n-------------Fine tuning round-------------")
            print("\nEvaluate new clients")
            self.evaluate()
