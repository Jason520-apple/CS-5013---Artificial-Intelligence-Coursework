from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def main():
    base_path = Path("results/baseline_results.csv")
    prop_path = Path("results/proposed_results.csv")
    if not base_path.exists() or not prop_path.exists():
        raise FileNotFoundError(
            "Run baseline.py and proposed.py first. Both CSV files are required."
        )

    baseline = pd.read_csv(base_path)
    proposed = pd.read_csv(prop_path)

    base_mean = baseline["cs_test_accuracy"].mean()
    base_std = baseline["cs_test_accuracy"].std(ddof=1) if len(baseline) > 1 else 0.0

    grouped = proposed.groupby("tau")["asw_cs_test_accuracy"].agg(["mean", "std"])
    grouped["std"] = grouped["std"].fillna(0.0)

    plt.figure(figsize=(8, 5))
    plt.errorbar(
        grouped.index, grouped["mean"], yerr=grouped["std"],
        marker="o", capsize=4, label="Adaptive similarity-weighted C&S"
    )
    plt.axhline(
        base_mean, linestyle="--",
        label=f"Original C&S ({base_mean:.3f} ± {base_std:.3f})"
    )
    plt.xlabel("Tau")
    plt.ylabel("Test accuracy")
    plt.title("Original C&S vs adaptive similarity-weighted C&S")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    Path("results").mkdir(exist_ok=True)
    plt.savefig("results/comparison.png", dpi=300)
    print("Saved results/comparison.png")
    print("\nBaseline mean/std:", base_mean, base_std)
    print("\nAdaptive results by tau:\n", grouped)


if __name__ == "__main__":
    main()
