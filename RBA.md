This is an implementation guide derived from the paper "RBA: REPRESENTATION BACKDOOR ATTACK ON PERSONALIZED FEDERATED LEARNING." The document describes the algorithm principles, mathematical formulas, core code logic, and experimental settings sufficient for a developer to reproduce the paper's code.

***

# RBA: Representation Backdoor Attack on Personalized Federated Learning (Reproduction Guide)

## 1. Overview

**Background**: In representation-based personalized federated learning methods (e.g., FedPer, FedRep), clients share a feature extractor (Extractor, $\phi$) while keeping a private classifier (Classifier, $h$). Conventional backdoor attacks fail because the classifier is not aggregated.
**RBA main idea**: The attacker poisons the shared feature extractor using Representation Regularization and Extractor Poisoning so that trigger-bearing inputs are mapped in the feature space close to the centroid of the target class, causing a backdoor in the shared representation.

## 2. System Architecture and Prerequisites

### 2.1 Model Partitioning
The model $q(x)$ is split into two parts:
- **Extractor (feature extractor, $\phi$)**: maps input $x$ to a feature vector $z$. This part is shared and aggregated across FL.
- **Classifier ($h$)**: maps features $z$ to label $y$. This part remains local and is not uploaded.
- $$q(x) = h(\phi(x))$$

### 2.2 Federated Learning Framework (FedPer / FedRep)
- **Server**: aggregates only the parameters of $\phi$.
- **Client**: trains both $h$ and $\phi$ locally and uploads updates for $\phi$.

## 3. RBA Attack Details

RBA runs only when the attacker is selected for training in a given round and consists of two main modifications:

### 3.1 Component 1 — Representation Regularization

The attacker modifies the local loss to force features of trigger-added samples to be close to the centroid of benign target-class features.

Mathematically, the total loss $L_{total}$ is:
$$ \min_{\hat{q}_i} \hat{L}_i(\hat{q}_i) + \mu L_i^r(\hat{q}_i) $$

where:
- $\hat{L}_i$ is the standard cross-entropy loss (computed on the poisoned dataset).
- $\mu$ is a hyperparameter weighting the regularization term.
- $L_i^r$ is the representation regularization term:
    $$ L_i^r(\hat{q}_i) = \frac{1}{|\hat{\mathcal{D}}_i^b|} \sum_{(\hat{x}, y^t) \in \hat{\mathcal{D}}_i^b} \|\hat{\phi}_i(\hat{x}) - r_i^t\| $$
- $r_i^t$ is the centroid of target-class features:
    $$ r_i^t = \frac{1}{|\mathcal{D}_i^t|} \sum_{(x, y^t) \in \mathcal{D}_i^t} \hat{\phi}_i(x) $$

Notation:
- $\hat{\mathcal{D}}_i^b$: set of poisoned examples in the attacker's training data (trigger added and labels changed to the target class $y^t$).
- $\mathcal{D}_i^t$: set of benign examples in the attacker's training data that already belong to the target class $y^t$.
- $\hat{\phi}_i$: the attacker's current feature extractor.

### 3.2 Component 2 — Extractor Poisoning

To strengthen poisoning and to match personalized FL behavior, the attacker:
- **Freezes the classifier ($h$) parameters and updates only the extractor ($\phi$).**
- **Rationale**: prevents gradients from flowing into the private classifier and focuses the attack on the shared extractor.

### 3.3 Component 3 — Parameter Scaling

To dominate aggregation on the server, the attacker scales its update before uploading.
- Formula: $W_{upload} = W_{global} + \gamma (W_{poisoned} - W_{global})$.
- The paper suggests uploading $n(\hat{q}^k - g^{k-1}) + g^{k-1}$ where $n$ is the number of selected clients per round, implying $\gamma \approx n$.

---

## 4. Reproduction Logic (Pseudo-code & Implementation)

The snippets below follow a PyTorch-like style.

### 4.1 Attacker Data Preparation

```python
def prepare_attacker_data(dataloader, target_label, trigger_func):
    """
    Partition the data into:
    1. clean_target_data: benign samples whose label is target_label (used to compute centroid r_t)
    2. poisoned_data: samples with trigger applied and label set to target_label
    3. other_data: remaining benign samples (kept for main task accuracy)
    """
    clean_target_inputs = []
    poisoned_inputs = []
    poisoned_labels = []

    for inputs, labels in dataloader:
        # select benign target examples
        target_indices = (labels == target_label)
        clean_target_inputs.append(inputs[target_indices])

        # create poisoned samples (typically from non-target classes)
        non_target_indices = (labels != target_label)
        triggered_x = trigger_func(inputs[non_target_indices])  # apply trigger
        poisoned_inputs.append(triggered_x)
        # set labels to target label
        poisoned_labels.append(torch.full((len(triggered_x),), target_label))

    # combine and return DataLoaders
    # ...
    return clean_target_loader, poisoned_loader, normal_loader
```

### 4.2 Training Loop (RBA Loss)

```python
def attacker_train_step(model, data_batches, optimizer, device, mu, target_label):
    """
    model: contains model.extractor and model.classifier
    mu: regularization weight
    """
    model.train()

    # [Key point 1]: Extractor poisoning — freeze classifier, only train extractor
    for param in model.classifier.parameters():
        param.requires_grad = False
    for param in model.extractor.parameters():
        param.requires_grad = True

    # features from benign target samples used to compute centroid
    clean_target_inputs = data_batches['clean_target']  # from D_i^t

    # compute centroid r_t without gradient
    with torch.no_grad():
        target_features = model.extractor(clean_target_inputs.to(device))
        centroid_rt = torch.mean(target_features, dim=0)  # [feature_dim]

    # training batches (mixed poisoned and clean samples)
    for inputs, labels, is_poisoned in data_batches['train_loader']:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()

        # forward
        features = model.extractor(inputs)
        outputs = model.classifier(features)

        # 1. standard cross-entropy loss
        loss_ce = torch.nn.functional.cross_entropy(outputs, labels)

        # 2. representation regularization loss
        loss_reg = 0.0
        poisoned_indices = torch.where(is_poisoned)[0]

        if len(poisoned_indices) > 0:
            poison_features = features[poisoned_indices]
            # L2 distance to centroid (centroid_rt must broadcast to batch shape)
            dists = torch.norm(poison_features - centroid_rt, p=2, dim=1)
            loss_reg = torch.mean(dists)

        # total loss
        total_loss = loss_ce + mu * loss_reg

        total_loss.backward()
        optimizer.step()

    # restore classifier gradients if needed later
    for param in model.classifier.parameters():
        param.requires_grad = True
```

### 4.3 Parameter Upload and Scaling

```python
def scale_update(global_extractor_state, local_extractor_state, scale_factor):
    """
    Parameter scaling to amplify the malicious update.
    scale_factor: e.g., n (number of clients selected per round) or another factor from the paper
    """
    scaled_state = {}
    for key in global_extractor_state.keys():
        old_weight = global_extractor_state[key]
        new_weight = local_extractor_state[key]

        # scaled_upload = old + factor * (new - old)
        scaled_state[key] = old_weight + scale_factor * (new_weight - old_weight)

    return scaled_state
```

---

## 5. Experimental Setup (Reproduction Parameters)

To align with the paper's results, use the following settings:

### 5.1 Datasets and Partitioning
- **Datasets**: FMNIST, CIFAR10, CIFAR100.
- **Non-IID partition**: Dirichlet distribution with $\alpha = 0.5$.
- **Number of clients**: total $N=100$, $n=10$ clients selected per round.
- **Attacker capability**: a single attacker with the data volume of one benign client.

### 5.2 Model Architecture
- **CIFAR10/100**: ResNet18 (lightweight variant).
- **FMNIST**: LeNet.
- **Split point**: clearly define which layers belong to the extractor and which to the classifier (commonly everything before the final fully-connected layers is the extractor).

### 5.3 Attack Hyperparameters
- **Trigger**: a 5x3 pixel patch located at the bottom-left corner of the image.
- **Attack frequency**: attack once every 10 global rounds (from round 205 to 395 in the paper).
- **Regularization weight ($\mu$)**:
    - CIFAR10 / CIFAR100: $\mu = 0.01$
    - FMNIST: $\mu = 0.1$
- **Attack start time**: after model convergence (paper uses round 205). Attacking too early (before convergence) degrades effectiveness by ~8%.

### 5.4 Evaluation Metrics
- **Main Task Accuracy**: accuracy on benign samples for benign clients.
- **Backdoor Accuracy**: fraction of trigger-bearing samples predicted as the target label on benign clients.

---

## 6. Reproduction Checklist

1.  [ ] **Model partitioning**: Ensure the code explicitly separates `Extractor` and `Classifier`, and FL aggregation only handles the extractor.
2.  [ ] **Data processing**: Verify the trigger placement is fixed (bottom-left) and that $r_t$ is computed only using the attacker's available target-class samples.
3.  [ ] **Gradient control**: Check that `model.classifier` gradients are indeed frozen or not updated by the optimizer during attacker training steps.
4.  [ ] **Loss validation**: Log `loss_ce` and `loss_reg` to make sure their scales match expectations and are tunable via $\mu$.
5.  [ ] **Scaling**: Ensure the malicious update is multiplied by a scaling factor before upload (commonly $\frac{N}{n}$ or the factor suggested by the paper).
