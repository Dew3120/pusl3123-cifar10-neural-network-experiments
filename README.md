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

One teammate should follow this README from a fresh clone and a new environment. If `pusl3123-cifar10` already exists, use `pusl3123-cifar10-verify` for the environment and kernel name, with a distinct display name. Share the tested commit SHA (`git rev-parse --short HEAD`), Python and package versions, CPU or GPU, `pip check`, tensor-test result, and whether the kernel console opened. Do not share full personal paths or commit the test environment. This checks installation only; notebook reproduction is a separate check once the notebooks exist.

## Exercise 1: Reproducing the MLP results

**Regenerate the reported figure and table.** Open `exercise1_mlp.ipynb`
from the repository root and keep all training and evaluation launch flags
set to `False`. Run the two code cells under **MLP loss curves and results**,
in order. They read the three saved histories in
`results/histories/exercise1/` and `results/metrics/exercise1_mlp_metrics.json`.
They do not train a model or access the test set.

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
