import argparse

import numpy as np
import scipy.sparse as sp

from common import (
    set_seed, load_cora, make_splits, train_mlp,
    normalize_symmetric, correct_predictions, smooth_predictions,
    accuracy, save_row
)


def build_adaptive_adjacency(A, probabilities, tau):
    """
    Reweight existing edges by similarity of the MLP probability vectors:
    W_ij = A_ij * exp(-||z_i-z_j||^2 / (2*tau^2)).
    This uses predictions/features, never validation or test labels.
    """
    if tau <= 0:
        raise ValueError("tau must be positive")

    A_coo = A.tocoo()
    Z = probabilities
    diff = Z[A_coo.row] - Z[A_coo.col]
    squared_distance = np.einsum("ij,ij->i", diff, diff)
    weights = A_coo.data * np.exp(-squared_distance / (2.0 * tau * tau))

    W = sp.coo_matrix(
        (weights, (A_coo.row, A_coo.col)), shape=A.shape
    ).tocsr()
    W = W.maximum(W.T)
    W.setdiag(0)
    W.eliminate_zeros()
    return W


def main():
    parser = argparse.ArgumentParser(
        description="Adaptive Similarity-Weighted C&S on Cora"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tau", type=float, default=1.0)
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

    set_seed(args.seed)
    x, y, A = load_cora(args.data_dir)
    train_idx, val_idx, test_idx = make_splits(y, args.seed)

    Z, best_epoch, mlp_val, device = train_mlp(
        x, y, train_idx, val_idx, seed=args.seed,
        hidden=args.hidden, dropout=args.dropout, lr=args.lr,
        weight_decay=args.weight_decay, max_epochs=args.epochs,
        patience=args.patience
    )

    W = build_adaptive_adjacency(A, Z, args.tau)
    S_adaptive = normalize_symmetric(W)

    corrected = correct_predictions(
        Z, y, train_idx, S_adaptive, args.alpha_c, args.iterations
    )
    smoothed = smooth_predictions(
        corrected, y, train_idx, S_adaptive,
        args.alpha_s, args.iterations
    )

    row = {
        "seed": args.seed,
        "tau": args.tau,
        "nodes": int(x.size(0)),
        "features": int(x.size(1)),
        "classes": int(y.max().item()) + 1,
        "best_epoch": best_epoch,
        "device": device,
        "mlp_val_accuracy": mlp_val,
        "mlp_test_accuracy": accuracy(Z, y, test_idx),
        "asw_cs_val_accuracy": accuracy(smoothed, y, val_idx),
        "asw_cs_test_accuracy": accuracy(smoothed, y, test_idx),
        "alpha_c": args.alpha_c,
        "alpha_s": args.alpha_s,
        "iterations": args.iterations,
        "weighted_edges": int(W.nnz),
    }

    save_row(row, "results/proposed_results.csv", ["seed", "tau"])
    print("\nPROPOSED ASW-C&S RESULTS")
    for key, value in row.items():
        print(f"{key}: {value}")
    print("\nSaved: results/proposed_results.csv")


if __name__ == "__main__":
    main()
