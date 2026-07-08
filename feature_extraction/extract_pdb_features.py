#!/usr/bin/env python3
"""Extract ABpose screening features from antibody-antigen PDB files.

This wrapper produces a feature TSV that can be passed directly to
``screening_package/screen_with_pose_filter.py``.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import tempfile
from pathlib import Path

from extract_interface_features import write_tsv
from extract_test_structure_features import one_row, read_csv_metadata


SCRIPT_DIR = Path(__file__).resolve().parent


def read_tsv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def fieldnames_for(rows: list[dict]) -> list[str]:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    return fields


def sample_id_from_path(path: Path) -> str:
    return path.name.split("_dldesign", 1)[0].removesuffix(".pdb")


def read_pdb_list(path: Path) -> list[dict]:
    rows = read_tsv(path)
    if not rows:
        raise SystemExit(f"No rows found in --pdb-list {path}")
    if "prediction_file" not in rows[0] and "pdb" not in rows[0]:
        raise SystemExit("--pdb-list must contain a prediction_file or pdb column")
    return rows


def collect_pdb_rows(root: Path | None, pdb_list: Path | None) -> list[dict]:
    if pdb_list:
        rows = read_pdb_list(pdb_list)
        out = []
        for row in rows:
            pdb = Path(row.get("prediction_file") or row.get("pdb") or "")
            if not pdb.is_absolute() and root:
                pdb = root / pdb
            row = dict(row)
            row["prediction_file"] = str(pdb)
            out.append(row)
        return out

    if not root:
        raise SystemExit("Provide --pdb-root or --pdb-list")
    pdbs = sorted(path for path in root.rglob("*.pdb") if "pyrosetta_inputs" not in path.parts)
    return [{"prediction_file": str(path)} for path in pdbs]


def metadata_from_sources(root: Path | None, pdb_rows: list[dict]) -> dict[str, dict]:
    metadata = read_csv_metadata(root) if root and root.exists() else {}
    for row in pdb_rows:
        pdb = Path(row["prediction_file"])
        sample_id = row.get("sample_id") or sample_id_from_path(pdb)
        if any(row.get(key) for key in ("vh_sequence", "vl_sequence", "antigen_sequence", "cdr_h3_seq")):
            metadata[sample_id] = {
                "chain_H": row.get("vh_sequence", row.get("chain_H", "")),
                "chain_L": row.get("vl_sequence", row.get("chain_L", "")),
                "chain_T": row.get("antigen_sequence", row.get("chain_T", "")),
                "chain_A": row.get("antigen_sequence", row.get("chain_A", "")),
                "h1_seq": row.get("cdr_h1_seq", row.get("h1_seq", "")),
                "h2_seq": row.get("cdr_h2_seq", row.get("h2_seq", "")),
                "h3_seq": row.get("cdr_h3_seq", row.get("h3_seq", "")),
                "l1_seq": row.get("cdr_l1_seq", row.get("l1_seq", "")),
                "l2_seq": row.get("cdr_l2_seq", row.get("l2_seq", "")),
                "l3_seq": row.get("cdr_l3_seq", row.get("l3_seq", "")),
                "pae": row.get("rf_pae", row.get("pae", "")),
                "rmsd": row.get("rf_rmsd", row.get("rmsd", "")),
                "ddg": row.get("rf_ddg", row.get("ddg", "")),
                "Total_Contacts": row.get("rf_total_contacts", row.get("Total_Contacts", "")),
                "Polar_Contacts": row.get("rf_polar_contacts", row.get("Polar_Contacts", "")),
                "Epitope_Coverage": row.get("rf_epitope_coverage", row.get("Epitope_Coverage", "")),
                "Polar_Locked_Count": row.get("rf_polar_locked_count", row.get("Polar_Locked_Count", "")),
                "Polar_Ratio": row.get("rf_polar_ratio", row.get("Polar_Ratio", "")),
            }
    return metadata


def extract_structure_features(pdb_rows: list[dict], metadata: dict[str, dict], out: Path, contact_cutoff: float) -> list[dict]:
    rows = []
    with tempfile.TemporaryDirectory(prefix="abpose_pdb_features_") as tmp:
        tmpdir = Path(tmp)
        for idx, input_row in enumerate(pdb_rows, 1):
            pdb = Path(input_row["prediction_file"])
            try:
                row = one_row(pdb, metadata, tmpdir, contact_cutoff)
                for key in ("case_id", "sample_id", "sample_index", "pilot_bucket"):
                    if input_row.get(key):
                        row[key] = input_row[key]
                rows.append(row)
            except Exception as exc:  # noqa: BLE001
                rows.append(
                    {
                        "case_id": input_row.get("case_id", pdb.parent.name),
                        "sample_id": input_row.get("sample_id", sample_id_from_path(pdb)),
                        "sample_index": input_row.get("sample_index", "".join(ch for ch in sample_id_from_path(pdb) if ch.isdigit()) or str(idx)),
                        "prediction_file": str(pdb),
                        "feature_error": str(exc),
                    }
                )
            if idx % 10 == 0:
                print(f"structure features: processed {idx}/{len(pdb_rows)}", flush=True)
    write_tsv(out, rows, fieldnames_for(rows))
    return rows


def run_pyrosetta(features_tsv: Path, pyrosetta_tsv: Path, workers: int, skip_existing: bool, pyrosetta_python: Path | None) -> None:
    python_bin = str(pyrosetta_python) if pyrosetta_python else sys.executable
    cmd = [
        python_bin,
        str(SCRIPT_DIR / "score_pyrosetta_interface.py"),
        "--features",
        str(features_tsv),
        "--output",
        str(pyrosetta_tsv),
        "--workers",
        str(workers),
    ]
    if skip_existing:
        cmd.append("--skip-existing")
    subprocess.run(cmd, check=True)


def merge_pyrosetta(structure_rows: list[dict], pyrosetta_tsv: Path, out: Path) -> list[dict]:
    pyro_rows = read_tsv(pyrosetta_tsv)
    by_key = {}
    by_file = {}
    for row in pyro_rows:
        by_key[(row.get("case_id"), row.get("sample_index"))] = row
        by_file[row.get("prediction_file")] = row
    merged = []
    for row in structure_rows:
        key = (row.get("case_id"), row.get("sample_index"))
        pyro = by_key.get(key) or by_file.get(row.get("prediction_file")) or {}
        out_row = dict(row)
        for k, v in pyro.items():
            if k not in {"case_id", "sample_index", "model_index", "prediction_file"}:
                out_row[k] = v
        if pyro.get("prediction_file"):
            out_row["pyrosetta_prediction_file"] = pyro["prediction_file"]
        merged.append(out_row)
    write_tsv(out, merged, fieldnames_for(merged))
    return merged


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdb-root", type=Path, help="Directory containing PDB files. CSV metadata under this directory is used when present.")
    parser.add_argument("--pdb-list", type=Path, help="Optional TSV with prediction_file/pdb plus optional sequence/CDR metadata.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for feature TSV files.")
    parser.add_argument("--out", type=Path, help="Final merged feature TSV. Default: OUT_DIR/features_with_pyrosetta.tsv")
    parser.add_argument("--contact-cutoff", type=float, default=4.5)
    parser.add_argument("--skip-pyrosetta", action="store_true", help="Only write structure features; PyRosetta columns will be absent.")
    parser.add_argument("--pyrosetta-workers", type=int, default=1)
    parser.add_argument("--pyrosetta-python", type=Path, help="Python executable from an environment with PyRosetta installed. Defaults to the current Python.")
    parser.add_argument("--skip-existing-pyrosetta", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    structure_tsv = args.out_dir / "structure_features.tsv"
    pyrosetta_tsv = args.out_dir / "pyrosetta_scores.tsv"
    final_tsv = args.out or args.out_dir / ("structure_features.tsv" if args.skip_pyrosetta else "features_with_pyrosetta.tsv")

    pdb_rows = collect_pdb_rows(args.pdb_root, args.pdb_list)
    if not pdb_rows:
        raise SystemExit("No PDB files found")
    metadata = metadata_from_sources(args.pdb_root, pdb_rows)
    structure_rows = extract_structure_features(pdb_rows, metadata, structure_tsv, args.contact_cutoff)
    print(f"wrote structure features: {structure_tsv}", flush=True)

    if args.skip_pyrosetta:
        if final_tsv != structure_tsv:
            write_tsv(final_tsv, structure_rows, fieldnames_for(structure_rows))
        print(f"wrote final features: {final_tsv}", flush=True)
        return 0

    run_pyrosetta(structure_tsv, pyrosetta_tsv, args.pyrosetta_workers, args.skip_existing_pyrosetta, args.pyrosetta_python)
    print(f"wrote PyRosetta scores: {pyrosetta_tsv}", flush=True)
    merge_pyrosetta(structure_rows, pyrosetta_tsv, final_tsv)
    print(f"wrote final features: {final_tsv}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
