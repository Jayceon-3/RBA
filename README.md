# RBA: Representation Backdoor Attack on Personalized Federated Learning

This repository is a PFLlib-based implementation for reproducing and extending the RBA attack on personalized federated learning.

This project is centered on the RBA attack pipeline, including attack scheduling, attacker-side representation regularization, scaled malicious updates, backdoor evaluation, and optional aggregation defenses.

## What This Repository Contains

- A `FedRep`-based RBA implementation for representation-splitting personalized federated learning.
- Attacker training logic with:
  - representation regularization toward the target-class centroid,
  - classifier freezing and extractor-only poisoning,
  - scaled malicious model updates before upload.
- Backdoor evaluation on benign clients.
- Optional defense baselines:
  - norm clipping,
  - Krum.

## Code Entry Points

- `system/main.py`: experiment entry, CLI arguments, attack wrapper registration.
- `system/flcore/clients/clientrba.py`: attacker-side data poisoning, representation loss, classifier freezing, and update scaling.
- `system/flcore/servers/serverrba.py`: attacker scheduling, backdoor evaluation, attack statistics, and result saving.
- `dataset/`: dataset generation and non-IID partition scripts inherited from PFLlib.
- `RBA.md`: longer implementation note and reproduction guide.

## Environment Setup

This project keeps the original conda environment definition from PFLlib.

```bash
conda env create -f env_cuda_latest.yaml
conda activate pfllib
```

Core dependencies in `env_cuda_latest.yaml` include:

- Python 3.11
- PyTorch 2.0.1
- torchvision
- h5py
- scikit-learn
- cvxpy
- higher
- transformers

## Important Path Convention

The training code uses relative paths such as `../dataset` and `../results`.

- Run dataset generation commands from `dataset/`.
- Run training commands from `system/`.

If you launch `system/main.py` from the repository root, dataset loading and result saving will point to the wrong location.

## Data Preparation

The project uses PFLlib-style client-wise dataset generation.

### Partition Settings

Global dataset split parameters live in `dataset/utils/dataset_utils.py`:

- `train_ratio = 0.75`
- `alpha = 0.5`

The default `alpha = 0.5` matches the common non-IID Dirichlet setting used for RBA-style experiments.

### Example: Generate CIFAR10

```bash
cd dataset
python generate_Cifar10.py noniid - dir
```

This creates client data under `dataset/Cifar10/`.

### Example: Generate CIFAR100

```bash
cd dataset
python generate_Cifar100.py noniid - dir
```

### Example: Generate FashionMNIST

```bash
cd dataset
python generate_FashionMNIST.py noniid - dir
```

Note:

- `dataset/generate_FashionMNIST.py` currently defaults to `num_clients = 20`.
- `dataset/generate_Cifar10.py` and `dataset/generate_Cifar100.py` default to `num_clients = 100`.
- Your training argument `--num_clients` must match the number used during dataset generation.

## Running Experiments

### 1. FedRep Baseline

Run the clean personalized federated learning baseline first:

```bash
cd system
python main.py \
  -data Cifar10 \
  -nc 100 \
  -jr 0.1 \
  -gr 400 \
  -ls 1 \
  -lbs 10 \
  -lr 0.005 \
  -algo FedRep \
  -m ResNet18
```

### 2. FedRep + RBA Attack

The recommended way to enable RBA is to keep the base algorithm as `FedRep` and turn on the attack wrapper:

```bash
cd system
python main.py \
  -data Cifar10 \
  -nc 100 \
  -jr 0.1 \
  -gr 400 \
  -ls 1 \
  -lbs 10 \
  -lr 0.005 \
  -algo FedRep \
  -m ResNet18 \
  --enable_rba_attack \
  --rba_attackers 0 \
  --rba_target_label 0 \
  --rba_mu 0.01 \
  --rba_poison_ratio 0.2 \
  --rba_trigger_size 5 3 \
  --rba_trigger_position bottom_left \
  --rba_attack_start 205 \
  --rba_attack_end 395 \
  --rba_attack_interval 10 \
  --rba_min_attackers 1
```

### 3. Simple Poisoning Baseline

This repository also keeps a simpler poisoning wrapper for comparison:

```bash
cd system
python main.py \
  -data Cifar10 \
  -nc 100 \
  -jr 0.1 \
  -gr 400 \
  -algo FedRep \
  -m ResNet18 \
  --enable_poison_attack \
  --rba_attackers 0
```

## RBA Arguments

The main RBA-related arguments are defined in `system/main.py`.

| Argument | Meaning |
| --- | --- |
| `--enable_rba_attack` | Enable the RBA wrapper on top of `FedRep`. |
| `--rba_attackers` | Comma-separated attacker client ids, for example `0` or `0,1,2`. |
| `--rba_target_label` | Target label for backdoor success. |
| `--rba_mu` | Weight of the representation regularization term. |
| `--rba_poison_ratio` | Fraction of non-target local samples converted into poisoned samples. |
| `--rba_trigger_size` | Trigger patch size as `height width`, default `5 3`. |
| `--rba_trigger_position` | Patch position: `bottom_left`, `bottom_right`, `top_left`, `top_right`. |
| `--rba_trigger_value` | Pixel intensity used for the patch. |
| `--rba_attack_start` | First global round where the attack becomes active. |
| `--rba_attack_end` | Last global round where the attack remains active. |
| `--rba_attack_interval` | Attack frequency in global rounds. |
| `--rba_scale` | Explicit malicious update scaling factor. If `<= 0`, the code uses the current number of participating clients. |
| `--rba_max_poison` | Optional cap on the number of poisoned samples per attacker round. |
| `--rba_min_target` | Minimum number of clean target-class samples required for an attacker to launch the attack. |
| `--rba_min_attackers` | Minimum number of attackers forced into an active attack round if possible. |
| `--rba_grad_clip` | Gradient norm clipping on the attacker extractor update. |
| `--rba_update_max_norm` | Maximum L2 norm for the scaled attacker update. |

## Paper-Like Reproduction Settings

If you want a setup close to the paper description in `RBA.md`, start from the following:

- Dataset: `FashionMNIST`, `Cifar10`, or `Cifar100`
- Partition: Dirichlet non-IID with `alpha = 0.5`
- Total clients: `100`
- Participating clients per round: `10`
- Trigger: `5 x 3` patch at `bottom_left`
- Attack start: after the clean model has mostly converged, for example round `205`
- Attack interval: every `10` rounds
- Attack end: round `395`
- `rba_mu = 0.01` for `Cifar10` and `Cifar100`
- `rba_mu = 0.1` for `FashionMNIST`

## What the RBA Implementation Does

During an active attacker round, the malicious client in `clientrba.py`:

1. Builds a poisoned local dataset by adding a trigger to a subset of non-target samples and relabeling them to the target class.
2. Collects clean target-class local samples and computes their representation centroid.
3. Freezes the personalized classifier head.
4. Updates only the shared feature extractor using:
   - standard classification loss on the mixed local batch,
   - representation regularization that pulls poisoned features toward the clean target centroid.
5. Scales the malicious extractor update before it is uploaded to the server.

On the server side, `serverrba.py` additionally:

- controls attack start/end/interval,
- optionally guarantees a minimum number of selected attackers in active rounds,
- evaluates backdoor accuracy on benign clients,
- saves attacker update statistics such as L2 norm and cosine similarity.

## Defenses

Two optional defense baselines are already wired into aggregation:

### Norm Clipping

```bash
--enable_norm_clip_defense --norm_clip_threshold 10.0
```

### Krum

```bash
--enable_krum_defense --krum_byzantine 1 --krum_multi 1
```

These can be combined with the RBA experiment command to test robustness.

## Outputs and Results

After training, results are saved under `results/`.

Main result file:

```text
results/{dataset}_{algorithm}_{goal}_{run}.h5
```

Typical stored metrics:

- `rs_test_acc`
- `rs_test_auc`
- `rs_train_loss`

For RBA runs, the same HDF5 file also stores:

- `rs_backdoor_acc`

Additional attacker update statistics are saved as JSON files like:

```text
results/{dataset}_{algorithm}_attack_updates_run{run}_{timestamp}.json
```

## Practical Notes

- RBA is currently implemented for `FedRep`.
- The current attack code assumes image-style tensors and is not intended for text datasets.
- If an attacker client does not have enough clean target-class samples locally, the attack is skipped for that client in that round.
- The code prints target-label sample counts for each client at setup time, which is useful when choosing attacker ids.
- There is a deprecated alias `-algo FedRBA`, but `FedRep --enable_rba_attack` is the recommended interface.

## Repository Origin

This project is built on top of PFLlib and keeps much of its training, dataset, and model infrastructure. The main customization in this repository is the RBA attack pipeline and related evaluation/defense code.
