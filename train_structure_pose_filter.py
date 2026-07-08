#!/usr/bin/env python3
"""Train structure-only pose filters for generated antibody-antigen complexes."""

from __future__ import annotations

import json
from pathlib import Path

import train_pose_filter as base
from train_pose_reranker import mean, to_float


OUT_DIR = Path("data/boltz_gold300_300_evobind_hhblits")
MODEL_DIR = OUT_DIR / "pose_filter_structure_only"


STRUCTURE_FEATURES = [
    "antigen_length_log",
    "cdr_h3_len",
    "is_small_antigen",
    "is_medium_antigen",
    "is_hard_longh3_multidomain",
    "predicted_epitope_size_log",
    "predicted_paratope_size_log",
    "predicted_contact_size_log",
    "interface_area_log",
    "bsa_log",
    "vh_vl_area_ratio_log",
    "heavy_atom_contacts_log",
    "residue_contact_pairs_log",
    "neg_clash_score_per_1000_contacts",
    "shape_complementarity_proxy",
    "neg_mean_contact_atom_distance",
    "hbond_count_log",
    "salt_bridge_count_log",
    "hydrophobic_contact_count_log",
    "charged_contact_count_log",
    "polar_contact_count_log",
    "hydrogen_bond_density",
    "salt_bridge_density",
    "hydrophobic_contact_density",
    "contact_density_per_bsa",
    "contacts_per_residue_pair",
    "interface_compactness",
    "surface_curvature_compatibility_proxy",
    "cdr_contact_fraction_pred",
    "framework_contact_fraction_pred",
    "cdr_h3_interface_contribution",
    "cdr_surface_residue_count_log",
    "cdr_surface_area_log",
    "cdr_surface_polar_fraction",
    "cdr_surface_area_per_residue_log",
    "cdr_surface_buried_area_log",
    "cdr_surface_buried_fraction",
    "epitope_surface_residue_count_log",
    "epitope_surface_area_log",
    "epitope_surface_polar_fraction",
    "epitope_surface_area_per_residue_log",
    "epitope_surface_buried_area_log",
    "epitope_surface_buried_fraction",
    "cdr_epitope_surface_area_ratio_log",
    "cdr_epitope_buried_area_ratio_log",
    "cdr_epitope_surface_polarity_match",
    "cdr_epitope_surface_burial_balance",
    "contact_map_density",
    "paratope_contact_degree_mean",
    "paratope_contact_degree_max_log",
    "epitope_contact_degree_mean",
    "epitope_contact_degree_max_log",
    "contact_map_loop_entropy",
    "contact_map_epitope_entropy",
    "contact_map_chain_balance",
    "h3_contact_map_fraction",
    "h3_contact_degree_mean",
    "cdr_contact_degree_mean",
    "epitope_contact_span_log",
    "epitope_contact_contiguity",
    "epitope_contact_patch_count_log",
    "cdr_h1_contact_map_fraction",
    "cdr_h2_contact_map_fraction",
    "cdr_h3_contact_map_fraction",
    "cdr_l1_contact_map_fraction",
    "cdr_l2_contact_map_fraction",
    "cdr_l3_contact_map_fraction",
    "contact_pair_charge_complement_fraction",
    "contact_pair_charge_repulsion_fraction",
    "contact_pair_hydrophobic_hydrophobic_fraction",
    "contact_pair_aromatic_aromatic_fraction",
    "contact_pair_polar_polar_fraction",
    "contact_pair_positive_negative_fraction",
    "contact_pair_negative_positive_fraction",
    "cdr_patch_point_count_log",
    "cdr_patch_residue_count_log",
    "cdr_patch_radius_gyration_log",
    "cdr_patch_density",
    "cdr_patch_linearity",
    "cdr_patch_planarity",
    "cdr_patch_sphericity",
    "cdr_patch_hydrophobic_fraction",
    "cdr_patch_polar_atom_fraction",
    "cdr_patch_positive_fraction",
    "cdr_patch_negative_fraction",
    "cdr_patch_aromatic_fraction",
    "epitope_patch_point_count_log",
    "epitope_patch_residue_count_log",
    "epitope_patch_radius_gyration_log",
    "epitope_patch_density",
    "epitope_patch_linearity",
    "epitope_patch_planarity",
    "epitope_patch_sphericity",
    "epitope_patch_hydrophobic_fraction",
    "epitope_patch_polar_atom_fraction",
    "epitope_patch_positive_fraction",
    "epitope_patch_negative_fraction",
    "epitope_patch_aromatic_fraction",
    "h3_patch_point_count_log",
    "h3_patch_radius_gyration_log",
    "h3_patch_density",
    "h3_patch_linearity",
    "h3_patch_planarity",
    "h3_patch_sphericity",
    "h3_patch_hydrophobic_fraction",
    "h3_patch_polar_atom_fraction",
    "patch_normal_alignment_abs",
    "neg_patch_shape_descriptor_l2",
    "neg_patch_chem_descriptor_l2",
    "patch_chem_descriptor_cosine",
    "patch_hydrophobic_match",
    "patch_polar_atom_match",
    "patch_charge_complementarity_proxy",
    "neg_patch_charge_repulsion_proxy",
    "pyrosetta_shape_complementarity",
    "neg_pyrosetta_interface_dG",
    "neg_pyrosetta_per_residue_energy",
    "pyrosetta_delta_sasa_log",
    "pyrosetta_interface_residues_log",
    "neg_pyrosetta_delta_hbond_unsat",
]


def log1p(value: float) -> float:
    return __import__("math").log1p(max(0.0, value))


def feature_dict(row: dict) -> dict[str, float]:
    import math

    antigen_len = max(1.0, to_float(row, "antigen_length"))
    bucket = row.get("pilot_bucket", "")
    vh_vl_ratio = max(0.0, min(20.0, to_float(row, "vh_vl_area_ratio")))
    def capped_log1p(key: str, cap: float = 50.0) -> float:
        return math.log1p(max(0.0, min(cap, to_float(row, key))))

    return {
        "antigen_length_log": math.log(antigen_len),
        "cdr_h3_len": to_float(row, "cdr_h3_len"),
        "is_small_antigen": 1.0 if bucket == "small_antigen" else 0.0,
        "is_medium_antigen": 1.0 if bucket == "medium_antigen" else 0.0,
        "is_hard_longh3_multidomain": 1.0 if bucket == "hard_longh3_multidomain" else 0.0,
        "predicted_epitope_size_log": log1p(to_float(row, "predicted_epitope_size")),
        "predicted_paratope_size_log": log1p(to_float(row, "predicted_paratope_size")),
        "predicted_contact_size_log": log1p(to_float(row, "predicted_contact_size")),
        "interface_area_log": log1p(to_float(row, "interface_area")),
        "bsa_log": log1p(to_float(row, "bsa")),
        "vh_vl_area_ratio_log": log1p(vh_vl_ratio),
        "heavy_atom_contacts_log": log1p(to_float(row, "heavy_atom_contacts_pred")),
        "residue_contact_pairs_log": log1p(to_float(row, "residue_contact_pairs_pred")),
        "neg_clash_score_per_1000_contacts": -to_float(row, "clash_score_per_1000_contacts"),
        "shape_complementarity_proxy": to_float(row, "shape_complementarity_proxy"),
        "neg_mean_contact_atom_distance": -to_float(row, "mean_contact_atom_distance"),
        "hbond_count_log": log1p(to_float(row, "hbond_count_proxy")),
        "salt_bridge_count_log": log1p(to_float(row, "salt_bridge_count_proxy")),
        "hydrophobic_contact_count_log": log1p(to_float(row, "hydrophobic_contact_count")),
        "charged_contact_count_log": log1p(to_float(row, "charged_contact_count")),
        "polar_contact_count_log": log1p(to_float(row, "polar_contact_count")),
        "hydrogen_bond_density": to_float(row, "hydrogen_bond_density"),
        "salt_bridge_density": to_float(row, "salt_bridge_density"),
        "hydrophobic_contact_density": to_float(row, "hydrophobic_contact_density"),
        "contact_density_per_bsa": to_float(row, "contact_density_per_bsa"),
        "contacts_per_residue_pair": to_float(row, "contacts_per_residue_pair"),
        "interface_compactness": to_float(row, "interface_compactness"),
        "surface_curvature_compatibility_proxy": to_float(row, "surface_curvature_compatibility_proxy"),
        "cdr_contact_fraction_pred": to_float(row, "cdr_contact_fraction_pred"),
        "framework_contact_fraction_pred": to_float(row, "framework_contact_fraction_pred"),
        "cdr_h3_interface_contribution": to_float(row, "cdr_h3_interface_contribution"),
        "cdr_surface_residue_count_log": log1p(to_float(row, "cdr_surface_residue_count")),
        "cdr_surface_area_log": log1p(to_float(row, "cdr_surface_area")),
        "cdr_surface_polar_fraction": to_float(row, "cdr_surface_polar_fraction"),
        "cdr_surface_area_per_residue_log": log1p(to_float(row, "cdr_surface_area_per_residue")),
        "cdr_surface_buried_area_log": log1p(to_float(row, "cdr_surface_buried_area")),
        "cdr_surface_buried_fraction": to_float(row, "cdr_surface_buried_fraction"),
        "epitope_surface_residue_count_log": log1p(to_float(row, "epitope_surface_residue_count")),
        "epitope_surface_area_log": log1p(to_float(row, "epitope_surface_area")),
        "epitope_surface_polar_fraction": to_float(row, "epitope_surface_polar_fraction"),
        "epitope_surface_area_per_residue_log": log1p(to_float(row, "epitope_surface_area_per_residue")),
        "epitope_surface_buried_area_log": log1p(to_float(row, "epitope_surface_buried_area")),
        "epitope_surface_buried_fraction": to_float(row, "epitope_surface_buried_fraction"),
        "cdr_epitope_surface_area_ratio_log": capped_log1p("cdr_epitope_surface_area_ratio"),
        "cdr_epitope_buried_area_ratio_log": capped_log1p("cdr_epitope_buried_area_ratio"),
        "cdr_epitope_surface_polarity_match": to_float(row, "cdr_epitope_surface_polarity_match"),
        "cdr_epitope_surface_burial_balance": to_float(row, "cdr_epitope_surface_burial_balance"),
        "contact_map_density": to_float(row, "contact_map_density"),
        "paratope_contact_degree_mean": to_float(row, "paratope_contact_degree_mean"),
        "paratope_contact_degree_max_log": log1p(to_float(row, "paratope_contact_degree_max")),
        "epitope_contact_degree_mean": to_float(row, "epitope_contact_degree_mean"),
        "epitope_contact_degree_max_log": log1p(to_float(row, "epitope_contact_degree_max")),
        "contact_map_loop_entropy": to_float(row, "contact_map_loop_entropy"),
        "contact_map_epitope_entropy": to_float(row, "contact_map_epitope_entropy"),
        "contact_map_chain_balance": to_float(row, "contact_map_chain_balance"),
        "h3_contact_map_fraction": to_float(row, "h3_contact_map_fraction"),
        "h3_contact_degree_mean": to_float(row, "h3_contact_degree_mean"),
        "cdr_contact_degree_mean": to_float(row, "cdr_contact_degree_mean"),
        "epitope_contact_span_log": log1p(to_float(row, "epitope_contact_span")),
        "epitope_contact_contiguity": to_float(row, "epitope_contact_contiguity"),
        "epitope_contact_patch_count_log": log1p(to_float(row, "epitope_contact_patch_count")),
        "cdr_h1_contact_map_fraction": to_float(row, "cdr_h1_contact_map_fraction"),
        "cdr_h2_contact_map_fraction": to_float(row, "cdr_h2_contact_map_fraction"),
        "cdr_h3_contact_map_fraction": to_float(row, "cdr_h3_contact_map_fraction"),
        "cdr_l1_contact_map_fraction": to_float(row, "cdr_l1_contact_map_fraction"),
        "cdr_l2_contact_map_fraction": to_float(row, "cdr_l2_contact_map_fraction"),
        "cdr_l3_contact_map_fraction": to_float(row, "cdr_l3_contact_map_fraction"),
        "contact_pair_charge_complement_fraction": to_float(row, "contact_pair_charge_complement_fraction"),
        "contact_pair_charge_repulsion_fraction": to_float(row, "contact_pair_charge_repulsion_fraction"),
        "contact_pair_hydrophobic_hydrophobic_fraction": to_float(row, "contact_pair_hydrophobic_hydrophobic_fraction"),
        "contact_pair_aromatic_aromatic_fraction": to_float(row, "contact_pair_aromatic_aromatic_fraction"),
        "contact_pair_polar_polar_fraction": to_float(row, "contact_pair_polar_polar_fraction"),
        "contact_pair_positive_negative_fraction": to_float(row, "contact_pair_positive_negative_fraction"),
        "contact_pair_negative_positive_fraction": to_float(row, "contact_pair_negative_positive_fraction"),
        "cdr_patch_point_count_log": log1p(to_float(row, "cdr_patch_point_count")),
        "cdr_patch_residue_count_log": log1p(to_float(row, "cdr_patch_residue_count")),
        "cdr_patch_radius_gyration_log": log1p(to_float(row, "cdr_patch_radius_gyration")),
        "cdr_patch_density": to_float(row, "cdr_patch_density"),
        "cdr_patch_linearity": to_float(row, "cdr_patch_linearity"),
        "cdr_patch_planarity": to_float(row, "cdr_patch_planarity"),
        "cdr_patch_sphericity": to_float(row, "cdr_patch_sphericity"),
        "cdr_patch_hydrophobic_fraction": to_float(row, "cdr_patch_hydrophobic_fraction"),
        "cdr_patch_polar_atom_fraction": to_float(row, "cdr_patch_polar_atom_fraction"),
        "cdr_patch_positive_fraction": to_float(row, "cdr_patch_positive_fraction"),
        "cdr_patch_negative_fraction": to_float(row, "cdr_patch_negative_fraction"),
        "cdr_patch_aromatic_fraction": to_float(row, "cdr_patch_aromatic_fraction"),
        "epitope_patch_point_count_log": log1p(to_float(row, "epitope_patch_point_count")),
        "epitope_patch_residue_count_log": log1p(to_float(row, "epitope_patch_residue_count")),
        "epitope_patch_radius_gyration_log": log1p(to_float(row, "epitope_patch_radius_gyration")),
        "epitope_patch_density": to_float(row, "epitope_patch_density"),
        "epitope_patch_linearity": to_float(row, "epitope_patch_linearity"),
        "epitope_patch_planarity": to_float(row, "epitope_patch_planarity"),
        "epitope_patch_sphericity": to_float(row, "epitope_patch_sphericity"),
        "epitope_patch_hydrophobic_fraction": to_float(row, "epitope_patch_hydrophobic_fraction"),
        "epitope_patch_polar_atom_fraction": to_float(row, "epitope_patch_polar_atom_fraction"),
        "epitope_patch_positive_fraction": to_float(row, "epitope_patch_positive_fraction"),
        "epitope_patch_negative_fraction": to_float(row, "epitope_patch_negative_fraction"),
        "epitope_patch_aromatic_fraction": to_float(row, "epitope_patch_aromatic_fraction"),
        "h3_patch_point_count_log": log1p(to_float(row, "h3_patch_point_count")),
        "h3_patch_radius_gyration_log": log1p(to_float(row, "h3_patch_radius_gyration")),
        "h3_patch_density": to_float(row, "h3_patch_density"),
        "h3_patch_linearity": to_float(row, "h3_patch_linearity"),
        "h3_patch_planarity": to_float(row, "h3_patch_planarity"),
        "h3_patch_sphericity": to_float(row, "h3_patch_sphericity"),
        "h3_patch_hydrophobic_fraction": to_float(row, "h3_patch_hydrophobic_fraction"),
        "h3_patch_polar_atom_fraction": to_float(row, "h3_patch_polar_atom_fraction"),
        "patch_normal_alignment_abs": to_float(row, "patch_normal_alignment_abs"),
        "neg_patch_shape_descriptor_l2": -to_float(row, "patch_shape_descriptor_l2"),
        "neg_patch_chem_descriptor_l2": -to_float(row, "patch_chem_descriptor_l2"),
        "patch_chem_descriptor_cosine": to_float(row, "patch_chem_descriptor_cosine"),
        "patch_hydrophobic_match": to_float(row, "patch_hydrophobic_match"),
        "patch_polar_atom_match": to_float(row, "patch_polar_atom_match"),
        "patch_charge_complementarity_proxy": to_float(row, "patch_charge_complementarity_proxy"),
        "neg_patch_charge_repulsion_proxy": -to_float(row, "patch_charge_repulsion_proxy"),
        "pyrosetta_shape_complementarity": to_float(row, "pyrosetta_shape_complementarity"),
        "neg_pyrosetta_interface_dG": -to_float(row, "pyrosetta_interface_dG"),
        "neg_pyrosetta_per_residue_energy": -to_float(row, "pyrosetta_per_residue_energy"),
        "pyrosetta_delta_sasa_log": log1p(to_float(row, "pyrosetta_delta_sasa")),
        "pyrosetta_interface_residues_log": log1p(to_float(row, "pyrosetta_interface_residues")),
        "neg_pyrosetta_delta_hbond_unsat": -to_float(row, "pyrosetta_delta_hbond_unsat"),
    }


def fit_scaler(rows: list[dict]) -> tuple[dict[str, float], dict[str, float]]:
    values = {name: [feature_dict(row)[name] for row in rows] for name in STRUCTURE_FEATURES}
    centers = {name: mean(vals) for name, vals in values.items()}
    scales = {}
    for name, vals in values.items():
        var = mean((v - centers[name]) ** 2 for v in vals)
        scales[name] = var ** 0.5 or 1.0
    return centers, scales


def vectorize(row: dict, centers: dict[str, float], scales: dict[str, float]) -> list[float]:
    feats = feature_dict(row)
    return [(feats[name] - centers[name]) / scales[name] for name in STRUCTURE_FEATURES]


def patch_base() -> None:
    base.FEATURES = STRUCTURE_FEATURES
    base.MODEL_DIR = MODEL_DIR
    base.feature_dict = feature_dict
    base.fit_scaler = fit_scaler
    base.vectorize = vectorize


def main() -> int:
    patch_base()
    rows = base.read_tsv(base.FEATURE_TABLE)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    all_cv_rows = []
    summaries = {}
    for name, fn in base.TARGETS.items():
        cv_rows, summary, model = base.evaluate_target(rows, name, fn)
        all_cv_rows.extend(cv_rows)
        summaries[name] = summary
        model["feature_set"] = "structure_only"
        model["features"] = STRUCTURE_FEATURES
        (MODEL_DIR / f"{name}_filter_model.json").write_text(json.dumps(model, indent=2) + "\n", encoding="utf-8")
        weight_rows = [
            {"target": name, "feature": feat, "weight": f"{weight:.8f}", "center": f"{model['centers'][feat]:.8g}", "scale": f"{model['scales'][feat]:.8g}"}
            for feat, weight in sorted(zip(STRUCTURE_FEATURES, model["weights"]), key=lambda item: abs(item[1]), reverse=True)
        ]
        base.write_tsv(MODEL_DIR / f"{name}_feature_weights.tsv", weight_rows, ["target", "feature", "weight", "center", "scale"])
    base.write_tsv(MODEL_DIR / "pose_filter_cv_predictions.tsv", all_cv_rows, list(all_cv_rows[0].keys()))
    (MODEL_DIR / "pose_filter_cv_summary.json").write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summaries, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
