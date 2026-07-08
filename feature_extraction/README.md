# ABpose Feature Extraction

This folder contains the scripts needed to turn antibody-antigen PDB files into
the feature TSV used by `screen_with_pose_filter.py`.

## Main Entry Point

```bash
/home/hopemed/anaconda3/envs/boltz/bin/python screening_package/feature_extraction/extract_pdb_features.py \
  --pdb-root data/test_data \
  --out-dir screening_package/examples/pdb_features \
  --pyrosetta-python /home/hopemed/anaconda3/envs/af2_binder_design_1/bin/python \
  --pyrosetta-workers 4
```

This writes:

```text
screening_package/examples/pdb_features/structure_features.tsv
screening_package/examples/pdb_features/pyrosetta_scores.tsv
screening_package/examples/pdb_features/features_with_pyrosetta.tsv
```

Use `features_with_pyrosetta.tsv` as the input to the main pose filter.

## Input Assumptions

The PDB complex should contain antibody heavy/light chains and one antigen
chain. The script works best with:

```text
H = antibody heavy chain
L = antibody light chain
T or A = antigen chain
```

If chain names are different, the script tries to infer them from chain lengths,
but explicit H/L/T or H/L/A is safer.

If a CSV file is present under `--pdb-root`, RFantibody-style sequence and CDR
metadata are read automatically. Without sequence/CDR metadata, CDR-derived
features can be incomplete, so provide a `--pdb-list` TSV when possible.

## Optional PDB List

`--pdb-list` can be a TSV with at least:

```text
prediction_file
```

Recommended optional columns:

```text
case_id
sample_id
sample_index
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

Example:

```bash
/home/hopemed/anaconda3/envs/boltz/bin/python screening_package/feature_extraction/extract_pdb_features.py \
  --pdb-list my_pdbs.tsv \
  --out-dir my_abpose_features \
  --pyrosetta-python /home/hopemed/anaconda3/envs/af2_binder_design_1/bin/python \
  --pyrosetta-workers 8
```

## Skip PyRosetta

For a fast dry run:

```bash
/home/hopemed/anaconda3/envs/boltz/bin/python screening_package/feature_extraction/extract_pdb_features.py \
  --pdb-root data/test_data \
  --out-dir screening_package/examples/pdb_features_no_rosetta \
  --skip-pyrosetta
```

The main packaged model was trained with PyRosetta/interface structure fields,
so the full PyRosetta run is recommended for real screening.

## Full Screening After Feature Extraction

```bash
/home/hopemed/anaconda3/envs/boltz/bin/python screening_package/screen_with_pose_filter.py \
  --model main \
  --features-tsv screening_package/examples/pdb_features/features_with_pyrosetta.tsv \
  --out screening_package/examples/pdb_features/main_screen.tsv \
  --threshold-mode spec0.85 \
  --device cpu
```
