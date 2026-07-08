#!/usr/bin/env python3
"""Extract structure-only interface features for PDBs in data/test_data."""

from __future__ import annotations

import argparse
import csv
import math
import tempfile
from pathlib import Path

import freesasa
import gemmi

from extract_interface_features import (
    atom_features,
    cdr_loop_sets,
    cdr_sets,
    contact_map_fingerprint,
    density_compatibility,
    fmt,
    residue_contact_sets,
    sasa_features,
    selected_surface_features,
    surface_patch_descriptors,
    write_tsv,
)
from filter_sabdab_dataset import AA3, is_heavy_atom


def read_csv_metadata(root: Path) -> dict[str, dict]:
    meta = {}
    for path in root.rglob("*.csv"):
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if row.get("pdb"):
                    meta[row["pdb"]] = row
    return meta


def read_structure(path: Path) -> gemmi.Structure:
    return gemmi.read_structure(str(path))


def chain_lengths(model: gemmi.Model) -> dict[str, int]:
    out = {}
    for chain in model:
        out[chain.name] = sum(1 for residue in chain if residue.name in AA3 and any(is_heavy_atom(atom) for atom in residue))
    return out


def detect_chains(model: gemmi.Model) -> tuple[str, str, str]:
    lengths = chain_lengths(model)
    heavy = "H" if "H" in lengths else None
    light = "L" if "L" in lengths else None
    antigen = "A" if "A" in lengths else "T" if "T" in lengths else None
    if heavy and light and antigen:
        return heavy, light, antigen
    if len(lengths) < 3:
        raise ValueError(f"need at least 3 protein chains, found {lengths}")
    sorted_chains = sorted(lengths, key=lambda c: lengths[c], reverse=True)
    antigen = sorted_chains[0]
    ab = sorted(sorted_chains[1:3])
    return ab[0], ab[1], antigen


def rename_chains_for_feature_funcs(structure: gemmi.Structure, h_chain: str, l_chain: str, ag_chain: str) -> gemmi.Structure:
    st = structure.clone()
    for chain in st[0]:
        if chain.name == h_chain:
            chain.name = "H"
        elif chain.name == l_chain:
            chain.name = "L"
        elif chain.name == ag_chain:
            chain.name = "A"
    return st


def one_row(path: Path, metadata: dict[str, dict], tmpdir: Path, contact_cutoff: float) -> dict:
    structure = read_structure(path)
    h_chain, l_chain, ag_chain = detect_chains(structure[0])
    canonical = rename_chains_for_feature_funcs(structure, h_chain, l_chain, ag_chain)
    model = canonical[0]
    design_id = path.name.split("_dldesign", 1)[0]
    meta = metadata.get(design_id, {})
    lengths = chain_lengths(model)
    row = {
        "case_id": path.parent.name,
        "sample_id": design_id,
        "sample_index": "".join(ch for ch in design_id if ch.isdigit()) or "0",
        "prediction_file": str(path),
        "heavy_chain": h_chain,
        "light_chain": l_chain,
        "antigen_chain": ag_chain,
        "pilot_bucket": "test_data",
        "vh_sequence": meta.get("chain_H", ""),
        "vl_sequence": meta.get("chain_L", ""),
        "antigen_sequence": meta.get("chain_T", "") or meta.get("chain_A", ""),
        "cdr_h1_seq": meta.get("h1_seq", ""),
        "cdr_h2_seq": meta.get("h2_seq", ""),
        "cdr_h3_seq": meta.get("h3_seq", ""),
        "cdr_l1_seq": meta.get("l1_seq", ""),
        "cdr_l2_seq": meta.get("l2_seq", ""),
        "cdr_l3_seq": meta.get("l3_seq", ""),
        "cdr_h3_len": len(meta.get("h3_seq", "")),
        "antigen_length": lengths.get("A", 0),
        "rf_pae": meta.get("pae", ""),
        "rf_rmsd": meta.get("rmsd", ""),
        "rf_ddg": meta.get("ddg", ""),
        "rf_total_contacts": meta.get("Total_Contacts", ""),
        "rf_polar_contacts": meta.get("Polar_Contacts", ""),
        "rf_epitope_coverage": meta.get("Epitope_Coverage", ""),
        "rf_polar_locked_count": meta.get("Polar_Locked_Count", ""),
        "rf_polar_ratio": meta.get("Polar_Ratio", ""),
    }
    cdr, h3 = cdr_sets(row)
    loops = cdr_loop_sets(row)
    para, epi, contacts, resname_pairs = residue_contact_sets(model, contact_cutoff)
    sasa = sasa_features(canonical, tmpdir)
    cdr_contacts = para & cdr
    h3_contacts = para & h3
    n_para = len(para)
    base = {
        **row,
        "predicted_epitope_size": len(epi),
        "predicted_paratope_size": n_para,
        "predicted_contact_size": len(contacts),
        "cdr_contact_fraction_pred": len(cdr_contacts) / n_para if n_para else 0.0,
        "framework_contact_fraction_pred": (n_para - len(cdr_contacts)) / n_para if n_para else 0.0,
        "cdr_h3_interface_contribution": len(h3_contacts) / n_para if n_para else 0.0,
        "interface_compactness": len(contacts) / (len(epi) + n_para) if (len(epi) + n_para) else float("nan"),
        "surface_curvature_compatibility_proxy": density_compatibility(model, para, epi),
    }
    base.update({k: fmt(v) for k, v in sasa.items()})
    base.update({k: fmt(v) for k, v in selected_surface_features(canonical, model, cdr, epi, tmpdir).items()})
    base.update({k: fmt(v) for k, v in contact_map_fingerprint(contacts, cdr, h3, loops, resname_pairs).items()})
    base.update({k: fmt(v) for k, v in surface_patch_descriptors(model, para, epi, cdr, h3).items()})
    base.update({k: fmt(v) for k, v in atom_features(model, contact_cutoff, sasa["interface_area"]).items()})
    for key, value in list(base.items()):
        if isinstance(value, float):
            base[key] = fmt(value)
    return base


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data/test_data")
    parser.add_argument("--out", default="data/test_data/test_structure_features.tsv")
    parser.add_argument("--contact-cutoff", type=float, default=4.5)
    args = parser.parse_args()

    root = Path(args.root)
    metadata = read_csv_metadata(root)
    pdbs = sorted(path for path in root.rglob("*.pdb") if "pyrosetta_inputs" not in path.parts)
    rows = []
    with tempfile.TemporaryDirectory(prefix="test_structure_features_") as tmp:
        tmpdir = Path(tmp)
        for idx, pdb in enumerate(pdbs, 1):
            try:
                rows.append(one_row(pdb, metadata, tmpdir, args.contact_cutoff))
            except Exception as exc:  # noqa: BLE001
                rows.append({"case_id": pdb.parent.name, "sample_id": pdb.stem, "prediction_file": str(pdb), "feature_error": str(exc)})
            if idx % 10 == 0:
                print(f"processed {idx}/{len(pdbs)}", flush=True)
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    write_tsv(Path(args.out), rows, fieldnames)
    print(f"wrote {len(rows)} rows to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
