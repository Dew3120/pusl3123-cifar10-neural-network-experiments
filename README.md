# pusl3123-cifar10-neural-network-experiments

PyTorch experiments comparing MLP and CNN architectures on CIFAR-10 for PUSL3123.

## Team setup (Windows x64)

You need Git, Conda, and internet access for the initial install. Use **Anaconda Prompt**. If you already cloned the repository, open that folder and skip the clone. If your `pusl3123-cifar10` environment is already set up, activate it and run the checks below before reinstalling anything. Do not switch PyTorch builds inside a working environment.

```bat
git clone https://github.com/Dew3120/pusl3123-cifar10-neural-network-experiments.git
cd pusl3123-cifar10-neural-network-experiments
conda create -n pusl3123-cifar10 python=3.11 pip -y
conda activate pusl3123-cifar10
```

Install **one** PyTorch build first, using the official [PyTorch 2.14.1 wheel instructions](https://pytorch.org/get-started/previous-versions/#v2141). The CUDA 12.6 build is the reference for reportable runs. The CPU build is fine for developing and checking notebooks on a machine without a compatible NVIDIA GPU and driver.

**CUDA 12.6 (reference training):**

```bat
python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
```

**CPU only (alternative):**

```bat
python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu
```

Then install the common dependencies and register the [project Jupyter kernel](https://ipython.readthedocs.io/en/stable/install/kernel_install.html):

```bat
python -m pip install -r requirements.txt
python -m ipykernel install --user --name pusl3123-cifar10 --display-name "Python (PUSL3123 CIFAR-10)"
python --version
python -m pip check
python -c "import torch, torchvision; cuda = torch.cuda.is_available(); print('PyTorch:', torch.__version__); print('torchvision:', torchvision.__version__); print('CUDA:', cuda); print('Tensor test:', (torch.ones(1, device='cuda' if cuda else 'cpu') + 1).item())"
jupyter kernelspec list
jupyter lab
```

Expected: Python 3.11.x, no broken requirements, the pinned PyTorch and torchvision versions (build suffixes vary), and `Tensor test: 2.0`. `CUDA: True` is required for the CUDA path; `CUDA: False` is expected on the CPU path. In JupyterLab select **Python (PUSL3123 CIFAR-10)**. For a quick kernel check, open a temporary Python console and run `import sys; print(sys.executable)`; the path should point to the environment you just created.

## Independent setup check

One teammate should follow this README from a fresh clone and a new environment. If `pusl3123-cifar10` already exists, use `pusl3123-cifar10-verify` for the environment and kernel name, with a distinct display name. Share the tested commit SHA (`git rev-parse --short HEAD`), Python and package versions, CPU or GPU, `pip check`, tensor-test result, and whether the kernel console opened. Do not share full personal paths or commit the test environment. This check verifies installation only; see the exercise sections below for reproduction instructions.

## Exercise 1: Reproducing the MLP results

**Regenerate the reported figure and table without training.** Open
`exercise1_mlp.ipynb` from the repository root. In a fresh kernel, run only
the two code cells under **MLP loss curves and results**, in order. They use
the three archived histories in `results/histories/exercise1/` and the
scores in `results/metrics/exercise1_mlp_metrics.json`. No dataset,
checkpoint weights or test evaluation is needed.

**Do not use Run All for reporting.** The notebook guide distinguishes
setup, development checks, and final runs. The one-epoch development pilot
runs even when the final training switches are off.

**Retrain from scratch.** Use a separate working copy. Run the notebook
setup cells, then launch seeds 42, 43, and 44 individually for 40 epochs.
Set each launch flag back to `False` after its run finishes. Record the run
IDs printed when each history and checkpoint is saved. Checkpoint files
are generated locally and are not tracked in Git.

To evaluate the fresh checkpoints, replace `selected_run_ids` in the final
evaluation cell with those three IDs in seed order and choose a new metrics
filename. To plot or tabulate those fresh results, point the reporting cells
to that new file and use new output filenames. Keep the archived results
separate. Fresh training may produce different numbers across environments.

**Original run records.** The archived histories record the seeds, split
fingerprint, per-epoch metrics and selected checkpoints. They do not record
the exact Git revision or software environment used for those training runs.
The current setup instructions describe how to run the notebook now, not a
verified record of the original environment.

## Exercise 2: Reproducing the MLP and CNN comparison

**Inspect the reported results without running a model.** In the extracted
submission folder or on `main`,
`results/metrics/exercise2_comparison_metrics.json` contains the six
selected-checkpoint scores, including clean-training and official test
accuracy. Match each `run_id` to its epoch history in
`results/histories/exercise2/` and its code snapshot in
`results/sources/exercise2/`. The reported loss curves are saved in
`results/figures/exercise2_comparison_loss_curves.png`. For each model, the
report gives the mean accuracy and sample standard deviation across the
three seeds. The checkpoint weights and dataset are not tracked.

**Default notebook behaviour.** With the saved switches off, **Restart
Kernel and Run All** defines the workflow and checks for saved reporting
inputs. It does not download data, train, evaluate the test set, or
regenerate the table and plot. A fresh copy without results reports
`Reporting inputs not available`.

### Regenerate the comparison table and loss plot

From the extracted source ZIP folder, with the project dependencies
installed, run:

```powershell
python scripts/report_exercise2.py e2-report-output
```

The script reads only the saved metrics and histories. It creates
`exercise2_comparison_summary.csv` and `exercise2_comparison_loss_curves.png`
in the new output folder. If that folder already exists, choose a new name.
No dataset, checkpoints, training, or test evaluation is needed.

### Train and evaluate in a separate working copy

1. Create a separate working copy at the exact training revision. Choose
   the route that matches what you received.

   **From the source ZIP (no GitHub access needed):** Extract the ZIP, then
   open Anaconda Prompt in the folder containing this README and the
   included `e2-reproduction.bundle`. The bundle supplies the Git history
   used by the notebook's source checks. Clone it into a new sibling
   directory; do not run training from the extracted archive.

   ```bat
   git clone --branch e2/controlled-comparison e2-reproduction.bundle ../pusl3123-e2-reproduction
   cd ../pusl3123-e2-reproduction
   git switch --detach e3fb63bf65a5e48e8392d897302ba634826a04cc
   git rev-parse HEAD
   ```

   **From an existing Git clone:** Use a detached worktree instead.

   ```bat
   git worktree add --detach ../pusl3123-e2-reproduction e3fb63bf65a5e48e8392d897302ba634826a04cc
   cd ../pusl3123-e2-reproduction
   git rev-parse HEAD
   ```

   In either case, confirm that HEAD is the full revision shown above.
   This checkout contains no archived Exercise 2 metrics, histories, or
   weights, so it can keep all new outputs separate.

2. Use the reference CUDA environment from **Team setup**, skipping its
   GitHub clone step. An initial dependency or CIFAR-10 download may
   still need internet access. Activate the environment and copy an
   existing `data/cifar-10-batches-py/` directory into this working copy,
   or prepare the dataset once from its root:

   ```bat
   conda activate pusl3123-cifar10
   python -c "from torchvision.datasets import CIFAR10; CIFAR10(root='data', train=True, download=True)"
   jupyter lab
   ```

   If you copied the dataset, skip the download command but still run
   `jupyter lab` from the working copy's root. Open `exercise2_mlp_vs_cnn.ipynb`,
   select the project kernel and choose **Restart Kernel and Run All**.
   Leave the saved switches off. Open **New Console for Notebook** from
   the notebook's right-click menu. Run the commands below in that
   attached console, not in a new saved notebook cell.

3. Launch each of the six model-seed pairs separately. Start with this
   example, then repeat it for MLP seeds 43 and 44 and CNN seeds 42, 43,
   and 44 by changing the model and seed. Wait for `verified` before
   starting the next pair, and record each new run ID. If a run fails,
   inspect the error and its failure record before retrying.

   ```python
   revision = "e3fb63bf65a5e48e8392d897302ba634826a04cc"
   result = launch_e2_training(revision, "MLP", 42, "cuda:0")
   print(result["status"], result["run_id"])
   ```

4. After all six runs are verified, collect the IDs from this working copy's
   histories and evaluate the restored checkpoints once. This is the only
   step that scores the official test set; it does not retrain any model.

   ```python
   from pathlib import Path

   run_ids = sorted(path.stem for path in Path("results/histories/exercise2").glob("*.json"))
   assert len(run_ids) == 6, "Use exactly the six new verified run IDs."
   print(evaluate_e2_comparison(run_ids, device="cuda:0"))
   ```

   The evaluation checks the six model-seed pairs and their checkpoints
   before scoring. The metrics JSON, histories, source snapshots and
   checkpoint files are written inside the new working copy, with the
   same relative paths as the archive. The evaluator refuses to overwrite
   an existing metrics file. Keep these outputs separate from `main`.
   Fresh runs can differ from the archived scores on another environment.

## Exercise 3: Reproducing the regularisation comparison

### Check the saved results without retraining

From the extracted source ZIP folder, run:

```powershell
python scripts/report_exercise3.py results/metrics/exercise3_comparison_metrics.json
```

The mean official test accuracies are 75.74% for the baseline, 75.34%
for dropout, and 75.57% for augmentation. This command reads saved scores
only. For all nine runs and the same-seed comparisons, open
`results/metrics/exercise3_comparison_results.csv`.

### Train and evaluate in a separate working copy

From the extracted ZIP folder, clone the supplied Git bundle into a new
folder. This does not require access to the private GitHub repository.

```powershell
git clone --branch e3/regularisation e3-reproduction.bundle ../pusl3123-e3-reproduction
cd ../pusl3123-e3-reproduction
git switch --detach 116a1f670ba4d2d4f0f8293bab9202aed48bfe94
```

Use the reference CUDA environment from **Team setup**, skipping the GitHub
clone step. Copy the existing `data/cifar-10-batches-py/` directory into this
working copy, or download CIFAR-10 from its root:

```powershell
python -c "from torchvision.datasets import CIFAR10; CIFAR10(root='data', train=True, download=True)"
jupyter lab
```

Open `exercise3_regularisation.ipynb` with the project kernel. With all
switches off, select **Restart Kernel and Run All**. Then open **New Console
for Notebook** and launch each configuration (`baseline`, `dropout`, and
`augmentation`) at seeds 42, 43, and 44. Run one pair at a time:

```python
revision = "116a1f670ba4d2d4f0f8293bab9202aed48bfe94"
result = launch_e3_training(revision, "baseline", 42, "cuda:0")
print(result["status"], result["run_id"])
```

Wait for `verified` and record each new run ID. After all nine pairs are
verified, pass the list of those nine IDs to
`evaluate_e3_comparison(run_ids, device="cuda:0")` in the same console.
This evaluates the selected checkpoints without retraining. Keep new
outputs in this working copy, separate from the archived results.
Fresh scores may differ across environments.

## Exercise 4: Reproducing the width and depth comparison

### Regenerate the archived figures

From the extracted source ZIP folder, activate the project environment and run:

```powershell
python scripts/plot_exercise4_results.py results/metrics/exercise4_summary.csv e4-regenerated-figures
```

The output folder must not already exist. This reads the archived summary CSV
and creates two PNGs without loading CIFAR-10, training, or accessing GitHub.
The summary is based on 18 runs: six CNN variants at seeds 42, 43 and 44.
Individual run histories and source records are in `results/histories/exercise4/`
and `results/sources/exercise4/`. Reported accuracy is validation accuracy, not
test accuracy.

### Reproduce training in a separate working copy

From the extracted ZIP folder, clone the supplied bundle and check out the exact
revision used for the reported runs. This does not require private GitHub access.

```powershell
git clone --branch e4/width-depth e4-reproduction.bundle ../pusl3123-e4-reproduction
cd ../pusl3123-e4-reproduction
git switch --detach 4bf5a774d02b5ee1dfa92585e221e7d4af5a4561
```

Use the reference CUDA environment from **Team setup**, skipping the GitHub
clone step. The bundle includes the saved split and RGB normalisation metadata,
but not CIFAR-10. Copy the existing `data/cifar-10-batches-py/` directory into
this working copy, or download CIFAR-10 from its root:

```powershell
python -c "from torchvision.datasets import CIFAR10; CIFAR10(root='data', train=True, download=True)"
jupyter lab
```

Open `exercise4_width_depth.ipynb` with the project kernel. Leave the optional
loader check off and select **Restart Kernel and Run All**. This defines the
workflow but does not launch training. Open **New Console for Notebook** and run
one model and seed at a time without editing the notebook:

```python
revision = "4bf5a774d02b5ee1dfa92585e221e7d4af5a4561"
result = launch_e4_training(revision, "W1", 42, device="cuda:0")
print(result["status"], result["run_id"])
```

Repeat for models `W1`, `W2`, `W3`, `D1`, `D2`, and `D3` at seeds 42, 43, and 44.
Record each new run ID after its status is `verified`. Keep the new histories,
source records and checkpoints in this separate working copy. Do not replace the
archived results or run an official test-set evaluation for Exercise 4.
