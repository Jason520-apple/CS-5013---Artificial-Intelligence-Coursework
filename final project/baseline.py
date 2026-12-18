import argparse
import csv
import random
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torch_geometric.datasets import Planetoid


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg):
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def load_cora(data_dir):
    dataset = Planetoid(root=str(Path(data_dir) / "Cora"), name="Cora")
    data = dataset[0]
    x = data.x.float()
    y = data.y.long()
    edge_index = data.edge_index.cpu().numpy()
    rows, cols = edge_index[0], edge_index[1]
    values = np.ones(len(rows), dtype=np.float64)
    adjacency = sp.coo_matrix(
        (values, (rows, cols)), shape=(data.num_nodes, data.num_nodes)
    ).tocsr()
    adjacency = adjacency.maximum(adjacency.T)
    adjacency.setdiag(0)
    adjacency.eliminate_zeros()
    return x, y, adjacency


def make_splits(y, seed):
    labels = y.cpu().numpy()
    indices = np.arange(len(labels))
    train_idx, remaining = train_test_split(
        indices, train_size=0.60, random_state=seed, stratify=labels
    )
    val_idx, test_idx = train_test_split(
        remaining, test_size=0.50, random_state=seed,
        stratify=labels[remaining]
    )
    return tuple(
        torch.as_tensor(index, dtype=torch.long)
        for index in (train_idx, val_idx, test_idx)
    )


class MLP(nn.Module):
    def __init__(self, in_channels, hidden_channels, num_classes, dropout):
        super().__init__()
        self.lin1 = nn.Linear(in_channels, hidden_channels)
        self.bn1 = nn.BatchNorm1d(hidden_channels)
        self.lin2 = nn.Linear(hidden_channels, hidden_channels)
        self.bn2 = nn.BatchNorm1d(hidden_channels)
        self.lin3 = nn.Linear(hidden_channels, num_classes)
        self.dropout = dropout

    def forward(self, x):
        x = self.lin1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.lin2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        return self.lin3(x)


def train_mlp(x, y, train_idx, val_idx, hidden, dropout, lr,
              weight_decay, max_epochs, patience, device):
    x, y = x.to(device), y.to(device)
    train_idx, val_idx = train_idx.to(device), val_idx.to(device)

    model = MLP(x.size(1), hidden, int(y.max().item()) + 1, dropout).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )
    best_val = -1.0
    best_state = None
    best_epoch = 0
    wait = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(x)
        loss = F.cross_entropy(logits[train_idx], y[train_idx])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(x)
            val_acc = (
                val_logits[val_idx].argmax(dim=1) == y[val_idx]
            ).float().mean().item()

        if val_acc > best_val:
            best_val = val_acc
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            best_epoch = epoch
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        probabilities = torch.softmax(model(x), dim=1).cpu().numpy()
    return probabilities, best_epoch, best_val, device.type


def normalize_symmetric(adjacency):
    adjacency = adjacency.tocsr().astype(np.float64)
    degree = np.asarray(adjacency.sum(axis=1)).reshape(-1)
    inv_sqrt = np.zeros_like(degree, dtype=np.float64)
    nonzero = degree > 0
    inv_sqrt[nonzero] = degree[nonzero] ** -0.5
    degree_inv = sp.diags(inv_sqrt)
    return (degree_inv @ adjacency @ degree_inv).tocsr()


def correct_predictions(probabilities, y, train_idx, normalized_adj,
                        alpha, iterations):
    probs = np.asarray(probabilities, dtype=np.float64)
    n, num_classes = probs.shape
    one_hot = np.zeros((n, num_classes), dtype=np.float64)
    labels = y.cpu().numpy()
    train_np = train_idx.cpu().numpy()
    one_hot[train_np, labels[train_np]] = 1.0

    errors = np.zeros_like(probs, dtype=np.float64)
    errors[train_np] = one_hot[train_np] - probs[train_np]
    propagated = errors.copy()
    for _ in range(iterations):
        propagated = (
            (1.0 - alpha) * errors + alpha * (normalized_adj @ propagated)
        )

    scale = np.abs(errors[train_np]).sum(axis=1).mean()
    row_norm = np.abs(propagated).sum(axis=1, keepdims=True)
    correction = np.zeros_like(propagated)
    valid = row_norm[:, 0] > 1e-12
    correction[valid] = scale * propagated[valid] / row_norm[valid]
    correction[train_np] = 0.0
    return probs + correction


def smooth_predictions(scores, y, train_idx, normalized_adj,
                       alpha, iterations):
    initial = np.asarray(scores, dtype=np.float64).copy()
    train_np = train_idx.cpu().numpy()
    labels = y.cpu().numpy()
    initial[train_np] = 0.0
    initial[train_np, labels[train_np]] = 1.0

    smoothed = initial.copy()
    for _ in range(iterations):
        smoothed = (
            (1.0 - alpha) * initial + alpha * (normalized_adj @ smoothed)
        )
    return smoothed


def accuracy(scores, y, indices):
    idx_np = indices.cpu().numpy()
    labels = y.cpu().numpy()
    return float((scores[idx_np].argmax(axis=1) == labels[idx_np]).mean())


def _keys_match(val1, val2):
    try:
        return abs(float(val1) - float(val2)) < 1e-12
    except (TypeError, ValueError):
        return str(val1) == str(val2)


def save_row(row, csv_path, key_columns):
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(row.keys())
    existing_rows = []

    if path.exists():
        with path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames:
                for col in reader.fieldnames:
                    if col not in fieldnames:
                        fieldnames.append(col)
            for existing in reader:
                if all(
                    _keys_match(existing.get(col), row[col])
                    for col in key_columns
                ):
                    continue
                existing_rows.append(existing)

    existing_rows.append(row)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(existing_rows)


def main():
    parser = argparse.ArgumentParser(description="Original C&S baseline on Cora")
    parser.add_argument("--seed", type=int, help="Run only this seed")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    parser.add_argument("--data-dir", default="data")
    parser.add_argument(
        "--device", choices=["cpu", "cuda", "auto"], default="cpu"
    )
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--patience", type=int, default=60)
    parser.add_argument("--alpha-c", type=float, default=0.5)
    parser.add_argument("--alpha-s", type=float, default=0.5)
    parser.add_argument("--iterations", type=int, default=50)
    args = parser.parse_args()

    seeds = [args.seed] if args.seed is not None else args.seeds
    device = resolve_device(args.device)
    x, y, adjacency = load_cora(args.data_dir)
    normalized_adj = normalize_symmetric(adjacency)
    results = []

    for seed in seeds:
        print(f"\nRunning baseline with seed {seed} on {device.type}")
        set_seed(seed)
        train_idx, val_idx, test_idx = make_splits(y, seed)
        probabilities, best_epoch, mlp_val, used_device = train_mlp(
            x, y, train_idx, val_idx, hidden=args.hidden,
            dropout=args.dropout, lr=args.lr, weight_decay=args.weight_decay,
            max_epochs=args.epochs, patience=args.patience, device=device
        )

        corrected = correct_predictions(
            probabilities, y, train_idx, normalized_adj,
            args.alpha_c, args.iterations
        )
        smoothed = smooth_predictions(
            corrected, y, train_idx, normalized_adj,
            args.alpha_s, args.iterations
        )
        smooth_only = smooth_predictions(
            probabilities, y, train_idx, normalized_adj,
            args.alpha_s, args.iterations
        )
        row = {
            "seed": seed,
            "nodes": int(x.size(0)),
            "features": int(x.size(1)),
            "classes": int(y.max().item()) + 1,
            "best_epoch": best_epoch,
            "device": used_device,
            "mlp_val_accuracy": mlp_val,
            "mlp_test_accuracy": accuracy(probabilities, y, test_idx),
            "correct_only_val_accuracy": accuracy(corrected, y, val_idx),
            "correct_only_test_accuracy": accuracy(corrected, y, test_idx),
            "smooth_only_val_accuracy": accuracy(smooth_only, y, val_idx),
            "smooth_only_test_accuracy": accuracy(smooth_only, y, test_idx),
            "cs_val_accuracy": accuracy(smoothed, y, val_idx),
            "cs_test_accuracy": accuracy(smoothed, y, test_idx),
            "alpha_c": args.alpha_c,
            "alpha_s": args.alpha_s,
            "iterations": args.iterations,
        }
        save_row(row, "results/baseline_results.csv", ["seed"])
        results.append(row)

    print("\nBASELINE RESULTS (mean ± sample standard deviation)")
    metrics = (
        "mlp_val_accuracy",
        "mlp_test_accuracy",
        "correct_only_val_accuracy",
        "correct_only_test_accuracy",
        "smooth_only_val_accuracy",
        "smooth_only_test_accuracy",
        "cs_val_accuracy",
        "cs_test_accuracy",
    )
    for metric in metrics:
        values = [row[metric] for row in results]
        mean = float(np.mean(values))
        std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        print(f"{metric:28s}: {mean * 100:6.2f}% ± {std * 100:5.2f}% ({mean:.4f} ± {std:.4f})")
    print("\nSaved: results/baseline_results.csv")


if __name__ == "__main__":
    main()
