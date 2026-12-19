# MGCBRL

Multiscale graph-coupled Burgers response learning for protein B-factor prediction and single-cell classification. The [revision](revision/) directory contains the additional experiments. Results are written to `result/revision/` by default.

## Setup

Run the commands from the repository root.

```bash
conda create -n pcode python=3.11
conda activate pcode
python -m pip install -r revision/requirements.txt
```

The integration-time and single-cell controls use a C compiler with OpenBLAS on Linux or Accelerate on macOS. The training-fraction experiments use Linux, CUDA, nvcc and cuBLAS.

## Protein B-factor prediction

The repository includes [coordinates and B-factors](code_data/) and [PDB files](protein/) for 104 proteins. Prepare the inputs once, then run the experiments of interest.

```bash
bash revision/run.sh prepare-protein  # Build graphs, features and single-level scores
bash revision/run.sh within           # Within-protein prediction, Fig. 2a and Tables S32–S35
bash revision/run.sh cross            # Leave-one-protein-out prediction and ablations, Fig. 2d and Tables S7, S23–S24
bash revision/run.sh window           # Integration-time sensitivity, Table S25
```

Figure 2a uses five-fold cross-validation within the training set. For the four shortest proteins, we use leave-one-residue-out prediction. Run `bash revision/run.sh short` to reproduce their shared parameter selection.

## Single-cell classification

Provide two files per [dataset](revision/single_cell/label_fractions/settings.py) in a separate directory. The expression matrix `<dataset>_full_X.csv` has genes in rows and cells in columns. The file `<dataset>_full_labels.csv` has columns `Sample Name,Cell type,Label` in the same cell order. The 13 file pairs are not included in this repository.

```bash
export COUNTS=/path/to/data_scRNA-seq
bash revision/run.sh prepare-cell     # Preprocess counts and compute spectral features
bash revision/run.sh cell-controls    # Feature ablations and cell-order permutations, Tables S26–S27
bash revision/run.sh fractions        # Five training fractions and PCA comparisons, Tables S28–S30
bash revision/run.sh limited          # Classifier selection using training labels only, Table S31
```

The coupling analysis in Section S5 requires the archived four-classifier scores. Run `ML4=/path/to/archive bash revision/run.sh coupling`. See `bash revision/run.sh --help` for other tasks and options for reusing inputs.

## Original pipelines

Set the paths in [config.yaml](config.yaml), then run `python run_step1.py --dataset 33small` and `python run.py --dataset 33small --protein 1Q9B --mode full` for a single protein. See [scRNA](scRNA/) for the original single-cell pipeline and [slurm](slurm/) for cluster jobs.
