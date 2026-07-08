#!/usr/bin/env python3
"""Score Boltz antibody-antigen poses with PyRosetta InterfaceAnalyzerMover."""

from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
from pathlib import Path

import pyrosetta
from pyrosetta.rosetta.protocols.analysis import InterfaceAnalyzerMover
from pyrosetta.rosetta.protocols.simple_filters import ShapeComplementarityFilter


_INITIALIZED = False


def read_tsv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def fmt(value) -> str:
    try:
        return f"{float(value):.6g}"
    except Exception:
        return str(value)


def score_pose(prediction_file: str) -> dict:
    pose = pyrosetta.pose_from_file(prediction_file)
    scorefxn = pyrosetta.get_fa_scorefxn()
    total_score = scorefxn(pose)

    # In Boltz inputs used here, chains are H, L, A. Jump 2 separates chains 1+2 from chain 3.
    mover = InterfaceAnalyzerMover(2)
    mover.set_pack_separated(False)
    mover.apply(pose)

    out = {
        "pyrosetta_total_score": fmt(total_score),
        "pyrosetta_interface_dG": fmt(mover.get_interface_dG()),
        "pyrosetta_separated_interface_energy": fmt(mover.get_separated_interface_energy()),
        "pyrosetta_separated_interface_energy_ratio": fmt(mover.get_separated_interface_energy_ratio()),
        "pyrosetta_cross_interface_energy": fmt(mover.get_crossterm_interface_energy()),
        "pyrosetta_cross_interface_energy_ratio": fmt(mover.get_crossterm_interface_energy_ratio()),
        "pyrosetta_delta_sasa": fmt(mover.get_interface_delta_sasa()),
        "pyrosetta_complex_sasa": fmt(mover.get_complexed_sasa()),
        "pyrosetta_interface_residues": fmt(mover.get_num_interface_residues()),
        "pyrosetta_per_residue_energy": fmt(mover.get_per_residue_energy()),
        "pyrosetta_delta_hbond_unsat": fmt(mover.get_interface_delta_hbond_unsat()),
        "pyrosetta_packstat": fmt(mover.get_interface_packstat()),
    }
    sc_filter = ShapeComplementarityFilter()
    sc_filter.jump_id(2)
    out["pyrosetta_shape_complementarity"] = fmt(sc_filter.score(pose))
    return out


def init_worker() -> None:
    global _INITIALIZED
    if not _INITIALIZED:
        pyrosetta.init("-mute all")
        _INITIALIZED = True


def score_row(row: dict) -> dict:
    out = {
        "case_id": row.get("case_id", ""),
        "sample_index": row.get("sample_index", ""),
        "model_index": row.get("model_index", ""),
        "prediction_file": row.get("prediction_file", ""),
    }
    try:
        out.update(score_pose(row["prediction_file"]))
    except Exception as exc:  # noqa: BLE001
        out["pyrosetta_error"] = str(exc)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default="data/boltz_gold300_300_evobind_hhblits/interface_feature_matrix.tsv")
    parser.add_argument("--output", default="data/boltz_gold300_300_evobind_hhblits/pyrosetta_interface_scores.tsv")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    input_rows = read_tsv(Path(args.features))
    if args.limit:
        input_rows = input_rows[: args.limit]
    existing = {}
    output_path = Path(args.output)
    if args.skip_existing and output_path.exists():
        for row in read_tsv(output_path):
            existing[(row.get("case_id"), row.get("sample_index"))] = row

    done_by_key = {key: row for key, row in existing.items() if row.get("pyrosetta_shape_complementarity")}
    todo = [row for row in input_rows if (row.get("case_id"), row.get("sample_index")) not in done_by_key]
    rows_by_key = dict(done_by_key)
    print(f"cached {len(done_by_key)} poses, scoring {len(todo)} poses with {args.workers} worker(s)", flush=True)

    if args.workers <= 1:
        init_worker()
        for idx, row in enumerate(todo, 1):
            result = score_row(row)
            rows_by_key[(result.get("case_id"), result.get("sample_index"))] = result
            if idx % 25 == 0:
                rows = [rows_by_key[(r.get("case_id"), r.get("sample_index"))] for r in input_rows if (r.get("case_id"), r.get("sample_index")) in rows_by_key]
                write_tsv(output_path, rows, fieldnames_for(rows))
                print(f"scored {idx}/{len(todo)} new poses ({len(rows_by_key)}/{len(input_rows)} total)", flush=True)
    else:
        with mp.Pool(processes=args.workers, initializer=init_worker) as pool:
            for idx, result in enumerate(pool.imap_unordered(score_row, todo, chunksize=1), 1):
                rows_by_key[(result.get("case_id"), result.get("sample_index"))] = result
                if idx % 25 == 0:
                    rows = [rows_by_key[(r.get("case_id"), r.get("sample_index"))] for r in input_rows if (r.get("case_id"), r.get("sample_index")) in rows_by_key]
                    write_tsv(output_path, rows, fieldnames_for(rows))
                    print(f"scored {idx}/{len(todo)} new poses ({len(rows_by_key)}/{len(input_rows)} total)", flush=True)
    rows = [rows_by_key[(row.get("case_id"), row.get("sample_index"))] for row in input_rows if (row.get("case_id"), row.get("sample_index")) in rows_by_key]
    write_tsv(output_path, rows, fieldnames_for(rows))
    print(f"wrote {len(rows)} rows to {output_path}")


def fieldnames_for(rows: list[dict]) -> list[str]:
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    return fieldnames


if __name__ == "__main__":
    main()
