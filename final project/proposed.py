import argparse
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


def load_cora(data_dir):
    dataset = Planetoid(root=str(Path(data_dir) / "Cora"), name="Cora")
    data = dataset[0]
    x = data.x.float()
    y = data.y.long()
    edge_index = data.edge_index.cpu().numpy()
    rows, cols = edge_index[0], edge_index[1]
    values = np.ones(len(rows), dtype=np.float32)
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


def train_mlp(x, y, train_idx, val_idx, seed, hidden, dropout, lr,
              weight_decay, max_epochs, patience):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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


def build_adaptive_adjacency(adjacency, probabilities, tau):
    if tau <= 0:
        raise ValueError("tau must be positive")

    adjacency_coo = adjacency.tocoo()
    differences = probabilities[adjacency_coo.row] - probabilities[adjacency_coo.col]
    squared_distance = np.einsum("ij,ij->i", differences, differences)
    weights = adjacency_coo.data * np.exp(
        -squared_distance / (2.0 * tau * tau)
    )
    weighted_adj = sp.coo_matrix(
        (weights, (adjacency_coo.row, adjacency_coo.col)),
        shape=adjacency.shape
    ).tocsr()
    weighted_adj = weighted_adj.maximum(weighted_adj.T)
    weighted_adj.setdiag(0)
    weighted_adj.eliminate_zeros()
    return weighted_adj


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
    n, num_classes = probabilities.shape
    one_hot = np.zeros((n, num_classes), dtype=np.float64)
    labels = y.cpu().numpy()
    train_np = train_idx.cpu().numpy()
    one_hot[train_np, labels[train_np]] = 1.0

    errors = np.zeros_like(probabilities, dtype=np.float64)
    errors[train_np] = one_hot[train_np] - probabilities[train_np]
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
    return probabilities.astype(np.float64) + correction


def smooth_predictions(scores, y, train_idx, normalized_adj,
                       alpha, iterations):
    initial = scores.copy()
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


def save_row(row, csv_path, key_columns):
    import pandas as pd

    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        if all(column in old.columns for column in key_columns):
            matches = np.ones(len(old), dtype=bool)
            for column in key_columns:
                matches &= old[column].eq(row[column]).to_numpy()
            old = old.loc[~matches]
            new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)


def main():
    parser = argparse.ArgumentParser(
        description="Adaptive Similarity-Weighted C&S on Cora"
    )
    parser.add_argument("--seed", type=int, help="Run only this seed")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    parser.add_argument("--tau", type=float, help="Run only this tau")
    parser.add_argument(
        "--taus", type=float, nargs="+", default=[0.1, 0.2, 0.5, 1.0, 2.0, 5.0]
    )
    parser.add_argument("--data-dir", default="data")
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
    taus = [args.tau] if args.tau is not None else args.taus
    results = []

    for seed in seeds:
        print(f"\nTraining feature-only MLP with seed {seed}")
        set_seed(seed)
        x, y, adjacency = load_cora(args.data_dir)
        train_idx, val_idx, test_idx = make_splits(y, seed)
        probabilities, best_epoch, mlp_val, device = train_mlp(
            x, y, train_idx, val_idx, seed=seed, hidden=args.hidden,
            dropout=args.dropout, lr=args.lr, weight_decay=args.weight_decay,
            max_epochs=args.epochs, patience=args.patience
        )

        for tau in taus:
            print(f"Evaluating tau={tau}")
            weighted_adj = build_adaptive_adjacency(adjacency, probabilities, tau)
            normalized_adj = normalize_symmetric(weighted_adj)
            corrected = correct_predictions(
                probabilities, y, train_idx, normalized_adj,
                args.alpha_c, args.iterations
            )
            smoothed = smooth_predictions(
                corrected, y, train_idx, normalized_adj,
                args.alpha_s, args.iterations
            )
            row = {
                "seed": seed,
                "tau": tau,
                "nodes": int(x.size(0)),
                "features": int(x.size(1)),
                "classes": int(y.max().item()) + 1,
                "best_epoch": best_epoch,
                "device": device,
                "mlp_val_accuracy": mlp_val,
                "mlp_test_accuracy": accuracy(probabilities, y, test_idx),
                "asw_cs_val_accuracy": accuracy(smoothed, y, val_idx),
                "asw_cs_test_accuracy": accuracy(smoothed, y, test_idx),
                "alpha_c": args.alpha_c,
                "alpha_s": args.alpha_s,
                "iterations": args.iterations,
                "weighted_edges": int(weighted_adj.nnz),
            }
            save_row(row, "results/proposed_results.csv", ["seed", "tau"])
            results.append(row)

    print("\nPROPOSED RESULTS (mean ± sample standard deviation)")
    for tau in taus:
        tau_rows = [row for row in results if row["tau"] == tau]
        print(f"\ntau={tau}")
        for metric in ("asw_cs_val_accuracy", "asw_cs_test_accuracy"):
            values = [row[metric] for row in tau_rows]
            std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            print(f"{metric}: {np.mean(values):.4f} ± {std:.4f}")
    print("\nSaved: results/proposed_results.csv")


if __name__ == "__main__":
    main()
