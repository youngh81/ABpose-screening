# ABpose Pose Screening

This repository contains the two recommended ABpose pose filters, PDB feature
extraction scripts, and an end-to-end screening script.

The filters predict whether an already generated antibody-antigen complex pose is close to a native-like binding pose. They are **pose filters**, not experimental binder classifiers.

## Contents

```text
screening_package/
  screen_with_pose_filter.py
  train_residue_graph_pose_filter.py
  requirements.txt
  LICENSE
  models/
    main_structure_no_boltz/
      residue_graph_model.pt
      model_metadata.json
      cv_summary.json
      threshold_specificity_sweep.tsv
    main_plus_boltz/
      residue_graph_model.pt
      model_metadata.json
      cv_summary.json
      threshold_specificity_sweep.tsv
  examples/
    test_data_main_screen.tsv
    pdb_list_template.tsv
  feature_extraction/
    extract_pdb_features.py
    score_pyrosetta_interface.py
    README.md
```

## Installation

Create or use a Python environment with:

```bash
pip install -r requirements.txt
```

PyRosetta is optional for dry runs but recommended for real screening because
the main model uses PyRosetta interface features. Install/use PyRosetta through
a licensed conda environment, then pass its Python executable with:

```text
--pyrosetta-python /path/to/pyrosetta/env/bin/python
```

On the current workstation, this works:

```text
/home/hopemed/anaconda3/envs/af2_binder_design_1/bin/python
```

## Which Model To Use

Use the main model for RFantibody, Chai, or other generated structures:

```text
main_structure_no_boltz
```

It uses:

```text
CDR-epitope residue graph
interface/contact/patch structure features
PyRosetta interface features
```

It does not use:

```text
Boltz confidence
pTM/iPTM
PDE/PAE
pose-to-pose consensus
```

Use the Boltz-enhanced model only for Boltz outputs with confidence JSON/PAE/PDE-derived fields:

```text
main_plus_boltz
```

## Recommended Thresholds

For routine screening, use:

```text
--threshold-mode spec0.85
```

Main model:

```text
strict_score >= 0.590833
```

Boltz-enhanced model:

```text
strict_score >= 0.658343
```

For a more permissive exploratory pass:

```text
--threshold-mode f1
```

## Input Requirements

The script expects a feature TSV, not raw PDB files.

Required identity/structure columns include:

```text
case_id
sample_id or model_index
sample_index
prediction_file
heavy_chain
light_chain
antigen_chain
vh_sequence
vl_sequence
antigen_sequence
cdr_h1_seq
cdr_h2_seq
cdr_h3_seq
cdr_l1_seq
cdr_l2_seq
cdr_l3_seq
```

For the main model, the TSV should also include the interface/patch/PyRosetta feature columns used by:

```text
train_structure_pose_filter.py
```

A known-good example format is:

```text
data/test_data/test_structure_features_with_pyrosetta.tsv
```

## Basic Usage

### 1. Extract Features From PDB Files

For RFantibody/Chai-style generated antibody-antigen PDB complexes:

```bash
/home/hopemed/anaconda3/envs/boltz/bin/python screening_package/feature_extraction/extract_pdb_features.py \
  --pdb-root path/to/pdb_folder \
  --out-dir path/to/abpose_features \
  --pyrosetta-python /home/hopemed/anaconda3/envs/af2_binder_design_1/bin/python \
  --pyrosetta-workers 4
```

If you clone this repository and run commands from inside the repository
directory, use:

```bash
python feature_extraction/extract_pdb_features.py \
  --pdb-root path/to/pdb_folder \
  --out-dir outputs/my_target_features \
  --pyrosetta-python /home/hopemed/anaconda3/envs/af2_binder_design_1/bin/python \
  --pyrosetta-workers 4
```

The final feature table will be:

```text
path/to/abpose_features/features_with_pyrosetta.tsv
```

For details and `--pdb-list` format, see:

```text
screening_package/feature_extraction/README.md
```

### 2. Run The Main Pose Filter

Run the main model:

```bash
/home/hopemed/anaconda3/envs/boltz/bin/python screening_package/screen_with_pose_filter.py \
  --model main \
  --features-tsv path/to/abpose_features/features_with_pyrosetta.tsv \
  --out path/to/abpose_features/main_screen.tsv \
  --threshold-mode spec0.85 \
  --device cpu
```

From inside the repository directory:

```bash
python screen_with_pose_filter.py \
  --model main \
  --features-tsv outputs/my_target_features/features_with_pyrosetta.tsv \
  --out outputs/my_target_features/main_screen.tsv \
  --threshold-mode spec0.85 \
  --device cpu
```

### 3. Keep Strict-Pass Candidates

Use:

```text
strict_pass == 1
```

and rank remaining candidates by:

```text
strict_score descending
```

Run the Boltz-enhanced model:

```bash
/home/hopemed/anaconda3/envs/boltz/bin/python screening_package/screen_with_pose_filter.py \
  --model boltz \
  --features-tsv path/to/boltz_feature_table_with_confidence_and_pyrosetta.tsv \
  --out boltz_screen.tsv \
  --threshold-mode spec0.85 \
  --native-boltz-chain-a \
  --device cpu
```

Use `--native-boltz-chain-a` when your complexes use chains `H`, `L`, and `A`.

For RFantibody/Chai-style generated structures, the default behavior uses the `antigen_chain` column if present, otherwise antigen chain `T`.

## Output Columns

The output TSV contains:

```text
usable_score
strict_score
usable_threshold
strict_threshold
usable_pass
strict_pass
node_count
edge_count
```

For strict screening, sort and filter by:

```text
strict_pass == 1
strict_score descending
```

## Example Output Check

The packaged example was generated with:

```bash
/home/hopemed/anaconda3/envs/boltz/bin/python screening_package/screen_with_pose_filter.py \
  --model main \
  --features-tsv data/test_data/test_structure_features_with_pyrosetta.tsv \
  --out screening_package/examples/test_data_main_screen.tsv \
  --threshold-mode spec0.85 \
  --device cpu
```

On the current PRLR negative test set, this rejects:

```text
22 / 25 non-binder structures
```

The example TSV files are lightweight output examples. They do not include the
original PDB structures. To re-score examples from a fresh clone, first run
feature extraction on your own PDB folder so `prediction_file` points to local
files that exist on your machine.

## Notes

The current Python environments can see the RTX 3090 through `nvidia-smi`, but PyTorch CUDA initialization fails in both `boltz` and `umol`. Use `--device cpu` unless CUDA is repaired.

The main model is best used as:

```text
generated structures
  -> feature extraction + PyRosetta scoring
  -> ABpose main screening
  -> keep strict_pass candidates
```

The model does not prove binding experimentally. It filters for poses that look more like native antibody-antigen binding geometry.

## Upload To GitHub

From the parent directory:

```bash
cd screening_package
git init
git add .
git commit -m "Initial ABpose pose screening package"
git branch -M main
git remote add origin git@github.com:YOUR_USER/YOUR_REPO.git
git push -u origin main
```

The packaged checkpoints are small enough to store directly in Git.
