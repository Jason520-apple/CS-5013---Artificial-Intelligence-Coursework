import argparse
from pathlib import Path

import numpy as np

from common import (
    set_seed, load_cora, make_splits, train_mlp,
    normalize_symmetric, correct_predictions, smooth_predictions,
    accuracy, save_row
)


def main():
    parser = argparse.ArgumentParser(description="Original C&S baseline on Cora")
    parser.add_argument("--seed", type=int, default=42)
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

    S = normalize_symmetric(A)
    corrected = correct_predictions(
        Z, y, train_idx, S, args.alpha_c, args.iterations
    )
    smoothed = smooth_predictions(
        corrected, y, train_idx, S, args.alpha_s, args.iterations
    )
    smooth_only = smooth_predictions(
        Z, y, train_idx, S, args.alpha_s, args.iterations
    )

    row = {
        "seed": args.seed,
        "nodes": int(x.size(0)),
        "features": int(x.size(1)),
        "classes": int(y.max().item()) + 1,
        "best_epoch": best_epoch,
        "device": device,
        "mlp_val_accuracy": mlp_val,
        "mlp_test_accuracy": accuracy(Z, y, test_idx),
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
    print("\nBASELINE RESULTS")
    for key, value in row.items():
        print(f"{key}: {value}")
    print("\nSaved: results/baseline_results.csv")


if __name__ == "__main__":
    main()
