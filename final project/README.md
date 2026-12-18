# Correct and Smooth: VS Code starter project

This project implements an educational Cora experiment:
- `baseline.py`: feature-only MLP followed by original Correct and Smooth.
- `proposed.py`: adaptive similarity-weighted C&S (your proposed variant).
- `common.py`: shared dataset, split, MLP, propagation and evaluation functions.
- `plot_results.py`: creates the comparison plot.

## 1. Requirements

Install Python 3.11, Git and VS Code. In VS Code install the Microsoft Python extension.
Use Python 3.11 for this project; Python 3.14 and unpinned/latest PyTorch
versions are not supported by the tested PyTorch Geometric dependency set.

Open this project folder in VS Code. Open Terminal > New Terminal.

Windows PowerShell:
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use Command Prompt in VS Code and run:
```cmd
.venv\Scripts\activate.bat
```

macOS/Linux:
```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The requirements pin PyTorch and PyTorch Geometric to a compatible pair.
If you already created a virtual environment with another Python version,
create a new one with Python 3.11 and install the requirements there; changing
the VS Code interpreter alone does not change an existing environment.

If PyTorch installation fails for your platform, use the official PyTorch installation selector:
https://pytorch.org/get-started/locally/
Install the appropriate PyTorch 2.5.1 CPU or CUDA build, then run
`pip install -r requirements.txt` again.

## 2. Select the interpreter

In VS Code press Ctrl+Shift+P (Cmd+Shift+P on Mac), choose
`Python: Select Interpreter`, and select the interpreter inside `.venv`.

## 3. Run original C&S

```bash
python baseline.py --seed 42
```

The first run downloads Cora automatically. Results are saved to
`results/baseline_results.csv`.

Run more seeds:
```bash
python baseline.py --seed 123
python baseline.py --seed 2026
```

## 4. Run proposed adaptive C&S

```bash
python proposed.py --seed 42 --tau 0.1
python proposed.py --seed 42 --tau 0.2
python proposed.py --seed 42 --tau 0.5
python proposed.py --seed 42 --tau 1.0
python proposed.py --seed 42 --tau 2.0
python proposed.py --seed 42 --tau 5.0
```

Repeat for seeds 123 and 2026. Each seed/tau combination is saved or updated
in `results/proposed_results.csv`.

## 5. Create the comparison graph

```bash
python plot_results.py
```

Output: `results/comparison.png`.

## 6. Experimental integrity

- Keep the same seed, train/validation/test split, MLP settings, correction and
  smoothing settings when comparing baseline and proposed.
- Choose tau using `asw_cs_val_accuracy` in `proposed_results.csv`, not test
  accuracy. Select tau based on the mean validation accuracy across seeds,
  then report the held-out test accuracy for that selected tau.
- Do not report made-up results. Run the scripts and copy the actual values.
- This starter code uses a reproducible stratified 60/20/20 split. The paper
  reports 60/20/20 for its smaller citation networks.
- This is a Cora adaptation of the authors' algorithm, not an exact reproduction
  of every paper experiment. Cite Huang et al., ICLR 2021, and the authors'
  repository in your report.

## 7. Important methodological note

The baseline uses symmetric normalized adjacency S = D^(-1/2) A D^(-1/2),
as defined in the paper. The proposed method changes only A into a weighted
adjacency W_ij = A_ij exp(-||z_i-z_j||^2/(2 tau^2)), then normalizes W.
The MLP is feature-only; graph edges are used only in post-processing.
