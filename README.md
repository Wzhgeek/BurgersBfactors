# MGCBRL

Multiscale graph-coupled Burgers response learning for protein B-factor prediction and single-cell classification. The [revision](revision/) directory contains the additional experiments. Results are written to `result/revision/` by default.

## Setup

Run the commands from the repository root. The single-level protein experiments used Python 3.12 on x86-64 Linux.

```bash
conda create -n pcode python=3.12
conda activate pcode
python -m pip install -r revision/protein/requirements.txt
```

The integration-time and single-cell controls use a C compiler with OpenBLAS on Linux or Accelerate on macOS. The training-fraction experiments use Linux, CUDA, nvcc and cuBLAS.

## Protein B-factor prediction

The repository includes [coordinates and B-factors](code_data/) and [PDB files](protein/) for 104 proteins. Prepare the inputs once, then run the experiments of interest.

```bash
bash revision/run.sh prepare-protein  # Build graphs, response features and LOPO inputs
bash revision/run.sh cross            # Cross-protein prediction, Fig. 2a and Tables S7, S23–S24
bash revision/run.sh within           # Within-protein prediction, Fig. 2b and Tables S32–S35
bash revision/run.sh single-level     # Figs. 2c and 2d, Tables S8–S15 and Sections S7.1–S7.2
bash revision/run.sh window           # Integration-time sensitivity, Table S25
```

Figures 2b–d use the same residue splits. For 100 proteins, we select parameters by five-fold cross-validation on the 80% training set and evaluate the fitted model on the remaining 20%. The four shortest proteins use leave-one-residue-out prediction. The graphs retain 16 calcium ions across nine structures. Only residue B-factors are used as targets.

The `within` command uses multiscale ridge regression. Run `bash revision/run.sh short` to reproduce the shared settings for the four shortest proteins. The `single-level` command selects a level, coupling strength and regressor separately for response statistics and trajectories. It writes residue predictions, per-protein scores and summaries to `result/revision/protein/single_level/`.

## Single-cell classification

For single-cell experiments, install `revision/requirements.txt` in a separate environment with `python -m pip install -r revision/requirements.txt`. Provide two files per [dataset](revision/single_cell/label_fractions/settings.py) in a separate directory. The expression matrix `<dataset>_full_X.csv` has genes in rows and cells in columns. The file `<dataset>_full_labels.csv` has columns `Sample Name,Cell type,Label` in the same cell order. The 13 file pairs are not included in this repository.

```bash
export COUNTS=/path/to/data_scRNA-seq
bash revision/run.sh prepare-cell     # Preprocess counts and compute spectral features
bash revision/run.sh cell-controls    # Feature ablations and cell-order permutations, Tables S26–S27
bash revision/run.sh fractions        # Five training fractions and PCA comparisons, Tables S28–S30
bash revision/run.sh limited          # Classifier selection using training labels only, Table S31
```

The coupling analysis in Section S5 requires the archived four-classifier scores. Run `ML4=/path/to/archive bash revision/run.sh coupling`. See `bash revision/run.sh --help` for other tasks and options for reusing inputs.

## Original pipelines

For the original protein pipeline, set the paths in [config.yaml](config.yaml) and run the following commands from the repository root.

```bash
python scripts/run_step1.py --dataset 33small --protein 1Q9B
python scripts/run.py --dataset 33small --protein 1Q9B --mode full
```

For [Slurm](slurm/) jobs, `bash slurm/pcode_job.sh submit-regression 33small 1Q9B` resumes regression from saved trajectories using the protein's saved configuration when available.

The [single-cell directory](scRNA/) includes the [GEO downloader](scRNA/download_scRNA.py) and preprocessing scripts. Run `python scRNA/download_scRNA.py --dry-run` to list the input files.
