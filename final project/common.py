import random
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torch_geometric.datasets import Planetoid


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_cora(data_dir="data"):
    dataset = Planetoid(root=str(Path(data_dir) / "Cora"), name="Cora")
    data = dataset[0]
    x = data.x.float()
    y = data.y.long()
    n = data.num_nodes

    edge_index = data.edge_index.cpu().numpy()
    rows, cols = edge_index[0], edge_index[1]
    values = np.ones(len(rows), dtype=np.float32)
    A = sp.coo_matrix((values, (rows, cols)), shape=(n, n)).tocsr()
    A = A.maximum(A.T)
    A.setdiag(0)
    A.eliminate_zeros()
    return x, y, A


def make_splits(y, seed=42):
    y_np = y.cpu().numpy()
    all_idx = np.arange(len(y_np))
    train_idx, remaining = train_test_split(
        all_idx, train_size=0.60, random_state=seed,
        stratify=y_np
    )
    val_idx, test_idx = train_test_split(
        remaining, test_size=0.50, random_state=seed,
        stratify=y_np[remaining]
    )
    return (
        torch.as_tensor(train_idx, dtype=torch.long),
        torch.as_tensor(val_idx, dtype=torch.long),
        torch.as_tensor(test_idx, dtype=torch.long),
    )


class MLP(nn.Module):
    """Three-layer feature-only MLP; graph edges are not used in training."""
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


def train_mlp(x, y, train_idx, val_idx, seed=42, hidden=64,
              dropout=0.5, lr=0.01, weight_decay=5e-4,
              max_epochs=500, patience=60):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x, y = x.to(device), y.to(device)
    train_idx, val_idx = train_idx.to(device), val_idx.to(device)

    model = MLP(x.size(1), hidden, int(y.max().item()) + 1, dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr,
                                 weight_decay=weight_decay)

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
            val_acc = (val_logits[val_idx].argmax(dim=1) ==
                       y[val_idx]).float().mean().item()

        if val_acc > best_val:
            best_val = val_acc
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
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


def normalize_symmetric(A):
    """S = D^{-1/2} A D^{-1/2}, with zero-degree safety."""
    A = A.tocsr().astype(np.float64)
    degree = np.asarray(A.sum(axis=1)).reshape(-1)
    inv_sqrt = np.zeros_like(degree, dtype=np.float64)
    nonzero = degree > 0
    inv_sqrt[nonzero] = degree[nonzero] ** -0.5
    D_inv = sp.diags(inv_sqrt)
    return (D_inv @ A @ D_inv).tocsr()


def correct_predictions(Z, y, train_idx, S, alpha=0.5, iterations=50):
    """Autoscale correction from the C&S paper."""
    n, num_classes = Z.shape
    Y = np.zeros((n, num_classes), dtype=np.float64)
    y_np = y.cpu().numpy()
    train_np = train_idx.cpu().numpy()
    Y[train_np, y_np[train_np]] = 1.0

    E = np.zeros_like(Z, dtype=np.float64)
    E[train_np] = Y[train_np] - Z[train_np]

    E_hat = E.copy()
    for _ in range(iterations):
        E_hat = (1.0 - alpha) * E + alpha * (S @ E_hat)

    sigma = np.abs(E[train_np]).sum(axis=1).mean()
    row_norm = np.abs(E_hat).sum(axis=1, keepdims=True)
    correction = np.zeros_like(E_hat)
    valid = row_norm[:, 0] > 1e-12
    correction[valid] = sigma * E_hat[valid] / row_norm[valid]

    Z_corrected = Z.astype(np.float64) + correction
    return Z_corrected


def smooth_predictions(Z_corrected, y, train_idx, S,
                       alpha=0.5, iterations=50):
    """Prediction smoothing with training labels clamped in H0."""
    H0 = Z_corrected.copy()
    train_np = train_idx.cpu().numpy()
    y_np = y.cpu().numpy()
    H0[train_np] = 0.0
    H0[train_np, y_np[train_np]] = 1.0

    H = H0.copy()
    for _ in range(iterations):
        H = (1.0 - alpha) * H0 + alpha * (S @ H)
    return H


def accuracy(scores, y, idx):
    idx_np = idx.cpu().numpy()
    y_np = y.cpu().numpy()
    return float((scores[idx_np].argmax(axis=1) == y_np[idx_np]).mean())


def save_row(row, csv_path, key_columns):
    import pandas as pd
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame([row])
    if path.exists():
        old = pd.read_csv(path)
        if all(col in old.columns for col in key_columns):
            for col in key_columns:
                old = old[old[col] != row[col]]
            new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)
