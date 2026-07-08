#!/usr/bin/env python3
"""Train a lightweight Boltz pose reranker from confidence and interface features.

The model is a dependency-free pairwise linear reranker:
for two samples from the same case, learn a score that ranks the higher
DockQ-like pose above the lower one.
"""

from __future__ import annotations

import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path


OUT_DIR = Path("data/boltz_gold300_300_evobind_hhblits")
MODEL_DIR = OUT_DIR / "reranker_interface"
FEATURE_TABLE = OUT_DIR / "interface_feature_matrix_with_pyrosetta.tsv"


FEATURES = [
    "confidence_score",
    "ptm",
    "iptm",
    "protein_iptm",
    "complex_plddt",
    "complex_iplddt",
    "neg_complex_pde",
    "neg_complex_ipde",
    "chains_ptm_H",
    "chains_ptm_L",
    "chains_ptm_A",
    "pair_iptm_HL",
    "pair_iptm_HA",
    "pair_iptm_LA",
    "pair_iptm_ab_ag_mean",
    "pair_iptm_ab_ag_min",
    "rank_prior",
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
    "cdr_contact_fraction_pred",
    "framework_contact_fraction_pred",
    "cdr_h3_interface_contribution",
    "interface_compactness",
    "surface_curvature_compatibility_proxy",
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
    "neg_clash_score_per_1000_contacts",
    "shape_complementarity_proxy",
    "neg_mean_contact_atom_distance",
    "hydrogen_bond_density",
    "salt_bridge_density",
    "hydrophobic_contact_density",
    "contact_density_per_bsa",
    "contacts_per_residue_pair",
    "pose_to_pose_consensus",
    "consensus_contact_count_log",
    "pyrosetta_shape_complementarity",
    "neg_pyrosetta_interface_dG",
    "neg_pyrosetta_per_residue_energy",
    "pyrosetta_delta_sasa_log",
    "pyrosetta_interface_residues_log",
    "neg_pyrosetta_delta_hbond_unsat",
]


def read_tsv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def median(values) -> float:
    values = sorted(values)
    if not values:
        return 0.0
    mid = len(values) // 2
    if len(values) % 2:
        return values[mid]
    return (values[mid - 1] + values[mid]) / 2


def to_float(row: dict, key: str, default: float = 0.0) -> float:
    try:
        value = float(row.get(key, default))
    except ValueError:
        return default
    return value if value == value else default


def feature_dict(row: dict) -> dict[str, float]:
    antigen_len = max(1.0, to_float(row, "antigen_length"))
    rank = max(1.0, to_float(row, "sample_index"))
    bucket = row.get("pilot_bucket", "")
    def log1p_key(key: str) -> float:
        return math.log1p(max(0.0, to_float(row, key)))

    def capped_log1p_key(key: str, cap: float = 50.0) -> float:
        return math.log1p(max(0.0, min(cap, to_float(row, key))))

    return {
        "confidence_score": to_float(row, "confidence_score"),
        "ptm": to_float(row, "ptm"),
        "iptm": to_float(row, "iptm"),
        "protein_iptm": to_float(row, "protein_iptm"),
        "complex_plddt": to_float(row, "complex_plddt"),
        "complex_iplddt": to_float(row, "complex_iplddt"),
        "neg_complex_pde": -to_float(row, "complex_pde"),
        "neg_complex_ipde": -to_float(row, "complex_ipde"),
        "chains_ptm_H": to_float(row, "chains_ptm_H"),
        "chains_ptm_L": to_float(row, "chains_ptm_L"),
        "chains_ptm_A": to_float(row, "chains_ptm_A"),
        "pair_iptm_HL": to_float(row, "pair_iptm_HL"),
        "pair_iptm_HA": to_float(row, "pair_iptm_HA"),
        "pair_iptm_LA": to_float(row, "pair_iptm_LA"),
        "pair_iptm_ab_ag_mean": to_float(row, "pair_iptm_ab_ag_mean"),
        "pair_iptm_ab_ag_min": to_float(row, "pair_iptm_ab_ag_min"),
        "rank_prior": -math.log(rank),
        "antigen_length_log": math.log(antigen_len),
        "cdr_h3_len": to_float(row, "cdr_h3_len"),
        "is_small_antigen": 1.0 if bucket == "small_antigen" else 0.0,
        "is_medium_antigen": 1.0 if bucket == "medium_antigen" else 0.0,
        "is_hard_longh3_multidomain": 1.0 if bucket == "hard_longh3_multidomain" else 0.0,
        "predicted_epitope_size_log": log1p_key("predicted_epitope_size"),
        "predicted_paratope_size_log": log1p_key("predicted_paratope_size"),
        "predicted_contact_size_log": log1p_key("predicted_contact_size"),
        "interface_area_log": log1p_key("interface_area"),
        "bsa_log": log1p_key("bsa"),
        "vh_vl_area_ratio_log": math.log1p(max(0.0, min(20.0, to_float(row, "vh_vl_area_ratio")))),
        "cdr_contact_fraction_pred": to_float(row, "cdr_contact_fraction_pred"),
        "framework_contact_fraction_pred": to_float(row, "framework_contact_fraction_pred"),
        "cdr_h3_interface_contribution": to_float(row, "cdr_h3_interface_contribution"),
        "interface_compactness": to_float(row, "interface_compactness"),
        "surface_curvature_compatibility_proxy": to_float(row, "surface_curvature_compatibility_proxy"),
        "cdr_surface_residue_count_log": log1p_key("cdr_surface_residue_count"),
        "cdr_surface_area_log": log1p_key("cdr_surface_area"),
        "cdr_surface_polar_fraction": to_float(row, "cdr_surface_polar_fraction"),
        "cdr_surface_area_per_residue_log": log1p_key("cdr_surface_area_per_residue"),
        "cdr_surface_buried_area_log": log1p_key("cdr_surface_buried_area"),
        "cdr_surface_buried_fraction": to_float(row, "cdr_surface_buried_fraction"),
        "epitope_surface_residue_count_log": log1p_key("epitope_surface_residue_count"),
        "epitope_surface_area_log": log1p_key("epitope_surface_area"),
        "epitope_surface_polar_fraction": to_float(row, "epitope_surface_polar_fraction"),
        "epitope_surface_area_per_residue_log": log1p_key("epitope_surface_area_per_residue"),
        "epitope_surface_buried_area_log": log1p_key("epitope_surface_buried_area"),
        "epitope_surface_buried_fraction": to_float(row, "epitope_surface_buried_fraction"),
        "cdr_epitope_surface_area_ratio_log": capped_log1p_key("cdr_epitope_surface_area_ratio"),
        "cdr_epitope_buried_area_ratio_log": capped_log1p_key("cdr_epitope_buried_area_ratio"),
        "cdr_epitope_surface_polarity_match": to_float(row, "cdr_epitope_surface_polarity_match"),
        "cdr_epitope_surface_burial_balance": to_float(row, "cdr_epitope_surface_burial_balance"),
        "contact_map_density": to_float(row, "contact_map_density"),
        "paratope_contact_degree_mean": to_float(row, "paratope_contact_degree_mean"),
        "paratope_contact_degree_max_log": log1p_key("paratope_contact_degree_max"),
        "epitope_contact_degree_mean": to_float(row, "epitope_contact_degree_mean"),
        "epitope_contact_degree_max_log": log1p_key("epitope_contact_degree_max"),
        "contact_map_loop_entropy": to_float(row, "contact_map_loop_entropy"),
        "contact_map_epitope_entropy": to_float(row, "contact_map_epitope_entropy"),
        "contact_map_chain_balance": to_float(row, "contact_map_chain_balance"),
        "h3_contact_map_fraction": to_float(row, "h3_contact_map_fraction"),
        "h3_contact_degree_mean": to_float(row, "h3_contact_degree_mean"),
        "cdr_contact_degree_mean": to_float(row, "cdr_contact_degree_mean"),
        "epitope_contact_span_log": log1p_key("epitope_contact_span"),
        "epitope_contact_contiguity": to_float(row, "epitope_contact_contiguity"),
        "epitope_contact_patch_count_log": log1p_key("epitope_contact_patch_count"),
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
        "cdr_patch_point_count_log": log1p_key("cdr_patch_point_count"),
        "cdr_patch_residue_count_log": log1p_key("cdr_patch_residue_count"),
        "cdr_patch_radius_gyration_log": log1p_key("cdr_patch_radius_gyration"),
        "cdr_patch_density": to_float(row, "cdr_patch_density"),
        "cdr_patch_linearity": to_float(row, "cdr_patch_linearity"),
        "cdr_patch_planarity": to_float(row, "cdr_patch_planarity"),
        "cdr_patch_sphericity": to_float(row, "cdr_patch_sphericity"),
        "cdr_patch_hydrophobic_fraction": to_float(row, "cdr_patch_hydrophobic_fraction"),
        "cdr_patch_polar_atom_fraction": to_float(row, "cdr_patch_polar_atom_fraction"),
        "cdr_patch_positive_fraction": to_float(row, "cdr_patch_positive_fraction"),
        "cdr_patch_negative_fraction": to_float(row, "cdr_patch_negative_fraction"),
        "cdr_patch_aromatic_fraction": to_float(row, "cdr_patch_aromatic_fraction"),
        "epitope_patch_point_count_log": log1p_key("epitope_patch_point_count"),
        "epitope_patch_residue_count_log": log1p_key("epitope_patch_residue_count"),
        "epitope_patch_radius_gyration_log": log1p_key("epitope_patch_radius_gyration"),
        "epitope_patch_density": to_float(row, "epitope_patch_density"),
        "epitope_patch_linearity": to_float(row, "epitope_patch_linearity"),
        "epitope_patch_planarity": to_float(row, "epitope_patch_planarity"),
        "epitope_patch_sphericity": to_float(row, "epitope_patch_sphericity"),
        "epitope_patch_hydrophobic_fraction": to_float(row, "epitope_patch_hydrophobic_fraction"),
        "epitope_patch_polar_atom_fraction": to_float(row, "epitope_patch_polar_atom_fraction"),
        "epitope_patch_positive_fraction": to_float(row, "epitope_patch_positive_fraction"),
        "epitope_patch_negative_fraction": to_float(row, "epitope_patch_negative_fraction"),
        "epitope_patch_aromatic_fraction": to_float(row, "epitope_patch_aromatic_fraction"),
        "h3_patch_point_count_log": log1p_key("h3_patch_point_count"),
        "h3_patch_radius_gyration_log": log1p_key("h3_patch_radius_gyration"),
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
        "neg_clash_score_per_1000_contacts": -to_float(row, "clash_score_per_1000_contacts"),
        "shape_complementarity_proxy": to_float(row, "shape_complementarity_proxy"),
        "neg_mean_contact_atom_distance": -to_float(row, "mean_contact_atom_distance"),
        "hydrogen_bond_density": to_float(row, "hydrogen_bond_density"),
        "salt_bridge_density": to_float(row, "salt_bridge_density"),
        "hydrophobic_contact_density": to_float(row, "hydrophobic_contact_density"),
        "contact_density_per_bsa": to_float(row, "contact_density_per_bsa"),
        "contacts_per_residue_pair": to_float(row, "contacts_per_residue_pair"),
        "pose_to_pose_consensus": to_float(row, "pose_to_pose_consensus"),
        "consensus_contact_count_log": log1p_key("consensus_contact_count"),
        "pyrosetta_shape_complementarity": to_float(row, "pyrosetta_shape_complementarity"),
        "neg_pyrosetta_interface_dG": -to_float(row, "pyrosetta_interface_dG"),
        "neg_pyrosetta_per_residue_energy": -to_float(row, "pyrosetta_per_residue_energy"),
        "pyrosetta_delta_sasa_log": log1p_key("pyrosetta_delta_sasa"),
        "pyrosetta_interface_residues_log": log1p_key("pyrosetta_interface_residues"),
        "neg_pyrosetta_delta_hbond_unsat": -to_float(row, "pyrosetta_delta_hbond_unsat"),
    }


def fit_scaler(rows: list[dict]) -> tuple[dict[str, float], dict[str, float]]:
    values = {name: [feature_dict(row)[name] for row in rows] for name in FEATURES}
    centers = {name: mean(vals) for name, vals in values.items()}
    scales = {}
    for name, vals in values.items():
        var = mean((v - centers[name]) ** 2 for v in vals)
        scales[name] = math.sqrt(var) or 1.0
    return centers, scales


def vectorize(row: dict, centers: dict[str, float], scales: dict[str, float]) -> list[float]:
    feats = feature_dict(row)
    return [(feats[name] - centers[name]) / scales[name] for name in FEATURES]


def dot(weights: list[float], xs: list[float]) -> float:
    return sum(w * x for w, x in zip(weights, xs))


def sigmoid(x: float) -> float:
    if x > 40:
        return 1.0
    if x < -40:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def train_pairwise(
    train_rows: list[dict],
    centers: dict[str, float],
    scales: dict[str, float],
    epochs: int = 800,
    lr: float = 0.025,
    l2: float = 0.002,
) -> list[float]:
    by_case = defaultdict(list)
    for row in train_rows:
        by_case[row["case_id"]].append(row)

    pairs = []
    for rows in by_case.values():
        rows = sorted(rows, key=lambda r: int(r["sample_index"]))
        for i in range(len(rows)):
            for j in range(len(rows)):
                if to_float(rows[i], "dockq_like") <= to_float(rows[j], "dockq_like") + 1e-9:
                    continue
                xi = vectorize(rows[i], centers, scales)
                xj = vectorize(rows[j], centers, scales)
                diff = [a - b for a, b in zip(xi, xj)]
                margin = to_float(rows[i], "dockq_like") - to_float(rows[j], "dockq_like")
                pairs.append((diff, min(1.0, max(0.05, margin))))

    rng = random.Random(13)
    weights = [0.0 for _ in FEATURES]
    for epoch in range(epochs):
        rng.shuffle(pairs)
        rate = lr / (1.0 + epoch / 250)
        for diff, pair_weight in pairs:
            pred = sigmoid(dot(weights, diff))
            grad = (1.0 - pred) * pair_weight
            for k, x in enumerate(diff):
                weights[k] += rate * (grad * x - l2 * weights[k])
    return weights


def score_row(row: dict, weights: list[float], centers: dict[str, float], scales: dict[str, float]) -> float:
    return dot(weights, vectorize(row, centers, scales))


def choose_by_score(rows: list[dict], score_key: str) -> dict:
    return max(rows, key=lambda row: (to_float(row, score_key), -int(row["sample_index"])))


def choose_by_lowest(rows: list[dict], key: str) -> dict:
    return min(rows, key=lambda row: (to_float(row, key, 1e9), int(row["sample_index"])))


def summarize_choices(choices: list[dict]) -> dict:
    rmsd = [to_float(row, "native_interface_ca_rmsd") for row in choices]
    dockq = [to_float(row, "dockq_like") for row in choices]
    contact = [to_float(row, "contact_f1") for row in choices]
    return {
        "n": len(choices),
        "mean_dockq_like": mean(dockq),
        "median_dockq_like": median(dockq),
        "mean_contact_f1": mean(contact),
        "median_contact_f1": median(contact),
        "mean_native_interface_ca_rmsd": mean(rmsd),
        "median_native_interface_ca_rmsd": median(rmsd),
        "fraction_rmsd_le_2A": mean(v <= 2.0 for v in rmsd),
        "fraction_rmsd_le_4A": mean(v <= 4.0 for v in rmsd),
        "fraction_dockq_ge_0.23": mean(v >= 0.23 for v in dockq),
        "fraction_dockq_ge_0.49": mean(v >= 0.49 for v in dockq),
        "fraction_dockq_ge_0.80": mean(v >= 0.80 for v in dockq),
    }


def make_folds(case_ids: list[str], n_folds: int = 5) -> list[list[str]]:
    ids = sorted(case_ids)
    rng = random.Random(7)
    rng.shuffle(ids)
    return [ids[i::n_folds] for i in range(n_folds)]


def evaluate_fold(train_rows: list[dict], test_rows: list[dict]) -> tuple[list[dict], dict, dict]:
    centers, scales = fit_scaler(train_rows)
    weights = train_pairwise(train_rows, centers, scales)

    by_case = defaultdict(list)
    for row in test_rows:
        scored = dict(row)
        scored["rerank_score"] = score_row(row, weights, centers, scales)
        by_case[row["case_id"]].append(scored)

    choices = []
    for case_id, rows in by_case.items():
        top1 = min(rows, key=lambda row: int(row["sample_index"]))
        boltz_conf = choose_by_score(rows, "confidence_score")
        iptm = choose_by_score(rows, "iptm")
        rerank = choose_by_score(rows, "rerank_score")
        oracle = choose_by_score(rows, "dockq_like")
        oracle_rmsd = choose_by_lowest(rows, "native_interface_ca_rmsd")
        choices.append(
            {
                "case_id": case_id,
                "top1_sample": top1["sample_index"],
                "top1_dockq_like": top1["dockq_like"],
                "top1_rmsd": top1["native_interface_ca_rmsd"],
                "confidence_sample": boltz_conf["sample_index"],
                "confidence_dockq_like": boltz_conf["dockq_like"],
                "confidence_rmsd": boltz_conf["native_interface_ca_rmsd"],
                "iptm_sample": iptm["sample_index"],
                "iptm_dockq_like": iptm["dockq_like"],
                "iptm_rmsd": iptm["native_interface_ca_rmsd"],
                "rerank_sample": rerank["sample_index"],
                "rerank_score": f"{rerank['rerank_score']:.6f}",
                "rerank_dockq_like": rerank["dockq_like"],
                "rerank_rmsd": rerank["native_interface_ca_rmsd"],
                "oracle_dockq_sample": oracle["sample_index"],
                "oracle_dockq_like": oracle["dockq_like"],
                "oracle_dockq_rmsd": oracle["native_interface_ca_rmsd"],
                "oracle_rmsd_sample": oracle_rmsd["sample_index"],
                "oracle_rmsd": oracle_rmsd["native_interface_ca_rmsd"],
            }
        )

    method_rows = defaultdict(list)
    for case_id, rows in by_case.items():
        method_rows["top1"].append(min(rows, key=lambda row: int(row["sample_index"])))
        method_rows["confidence_score"].append(choose_by_score(rows, "confidence_score"))
        method_rows["iptm"].append(choose_by_score(rows, "iptm"))
        method_rows["reranker"].append(choose_by_score(rows, "rerank_score"))
        method_rows["oracle_dockq"].append(choose_by_score(rows, "dockq_like"))
        method_rows["oracle_rmsd"].append(choose_by_lowest(rows, "native_interface_ca_rmsd"))
    return choices, {k: summarize_choices(v) for k, v in method_rows.items()}, {"weights": weights, "centers": centers, "scales": scales}


def train_final(rows: list[dict]) -> dict:
    centers, scales = fit_scaler(rows)
    weights = train_pairwise(rows, centers, scales, epochs=1200)
    return {"features": FEATURES, "weights": weights, "centers": centers, "scales": scales}


def svg_escape(text: str) -> str:
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def bar_svg(path: Path, title: str, methods: list[str], values: list[float], ylabel: str, lower_is_better: bool = False) -> None:
    width, height = 900, 460
    left, right, top, bottom = 70, 30, 58, 105
    plot_w = width - left - right
    plot_h = height - top - bottom
    ymax = max(values) if values else 1.0
    ymax = max(0.1, math.ceil(ymax * 10) / 10)
    group_w = plot_w / len(methods)
    bar_w = min(68, group_w * 0.55)
    color = "#d64545" if lower_is_better else "#2f80ed"
    body = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>text{font-family:Arial,Helvetica,sans-serif;fill:#1f2933}.title{font-size:20px;font-weight:700}.axis{font-size:11px;fill:#52606d}.label{font-size:12px;fill:#334e68}.small{font-size:10px;fill:#627d98}</style>",
        '<rect width="100%" height="100%" fill="#fff"/>',
        f'<text x="{left}" y="32" class="title">{svg_escape(title)}</text>',
        f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#9fb3c8"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#9fb3c8"/>',
    ]
    for tick in range(6):
        value = ymax * tick / 5
        y = top + plot_h - value / ymax * plot_h
        body.append(f'<line x1="{left - 4}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#edf2f7"/>')
        body.append(f'<text x="{left - 10}" y="{y + 4:.1f}" text-anchor="end" class="axis">{value:.2f}</text>')
    for idx, (method, value) in enumerate(zip(methods, values)):
        h = value / ymax * plot_h
        x = left + idx * group_w + group_w / 2 - bar_w / 2
        y = top + plot_h - h
        body.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{h:.1f}" rx="2" fill="{color}"/>')
        body.append(f'<text x="{x + bar_w / 2:.1f}" y="{y - 5:.1f}" text-anchor="middle" class="small">{value:.3f}</text>')
        body.append(f'<text transform="translate({x + bar_w / 2:.1f},{top + plot_h + 24}) rotate(25)" text-anchor="start" class="axis">{svg_escape(method)}</text>')
    body.append(f'<text transform="translate(20,{top + plot_h / 2:.1f}) rotate(-90)" text-anchor="middle" class="label">{svg_escape(ylabel)}</text>')
    body.append("</svg>")
    path.write_text("\n".join(body) + "\n", encoding="utf-8")


def main() -> int:
    rows = read_tsv(FEATURE_TABLE)
    cases = sorted({row["case_id"] for row in rows})
    folds = make_folds(cases, 5)
    all_choices = []
    fold_summaries = []

    for fold_idx, test_cases in enumerate(folds, 1):
        test_set = set(test_cases)
        train_rows = [row for row in rows if row["case_id"] not in test_set]
        test_rows = [row for row in rows if row["case_id"] in test_set]
        choices, summary, _model = evaluate_fold(train_rows, test_rows)
        for choice in choices:
            choice["fold"] = fold_idx
        all_choices.extend(choices)
        fold_summaries.append({"fold": fold_idx, "n_cases": len(test_cases), "summary": summary})
        print(f"fold {fold_idx}/5 done", flush=True)

    method_rows = defaultdict(list)
    by_case = defaultdict(list)
    for row in rows:
        by_case[row["case_id"]].append(row)
    choice_by_case = {row["case_id"]: row for row in all_choices}
    for case_id, case_rows in by_case.items():
        choice = choice_by_case[case_id]
        method_rows["top1"].append(min(case_rows, key=lambda row: int(row["sample_index"])))
        method_rows["confidence_score"].append(next(row for row in case_rows if row["sample_index"] == choice["confidence_sample"]))
        method_rows["iptm"].append(next(row for row in case_rows if row["sample_index"] == choice["iptm_sample"]))
        method_rows["reranker"].append(next(row for row in case_rows if row["sample_index"] == choice["rerank_sample"]))
        method_rows["oracle_dockq"].append(next(row for row in case_rows if row["sample_index"] == choice["oracle_dockq_sample"]))
        method_rows["oracle_rmsd"].append(next(row for row in case_rows if row["sample_index"] == choice["oracle_rmsd_sample"]))

    cv_summary = {method: summarize_choices(chosen) for method, chosen in method_rows.items()}
    final_model = train_final(rows)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    write_tsv(MODEL_DIR / "reranker_cv_choices.tsv", all_choices, list(all_choices[0].keys()))
    (MODEL_DIR / "reranker_cv_summary.json").write_text(json.dumps({"folds": fold_summaries, "overall": cv_summary}, indent=2) + "\n", encoding="utf-8")
    (MODEL_DIR / "pose_reranker_linear_model.json").write_text(json.dumps(final_model, indent=2) + "\n", encoding="utf-8")
    weight_rows = [
        {"feature": name, "weight": f"{weight:.8f}", "center": f"{final_model['centers'][name]:.8g}", "scale": f"{final_model['scales'][name]:.8g}"}
        for name, weight in sorted(zip(FEATURES, final_model["weights"]), key=lambda item: abs(item[1]), reverse=True)
    ]
    write_tsv(MODEL_DIR / "pose_reranker_feature_weights.tsv", weight_rows, ["feature", "weight", "center", "scale"])

    chart_dir = OUT_DIR / "charts"
    chart_dir.mkdir(exist_ok=True)
    methods = ["top1", "confidence_score", "iptm", "reranker", "oracle_dockq"]
    bar_svg(
        chart_dir / "interface_reranker_mean_dockq.svg",
        "Cross-validated reranking: mean DockQ-like",
        methods,
        [cv_summary[m]["mean_dockq_like"] for m in methods],
        "mean DockQ-like",
    )
    bar_svg(
        chart_dir / "interface_reranker_median_interface_rmsd.svg",
        "Cross-validated reranking: median interface CA RMSD",
        methods,
        [cv_summary[m]["median_native_interface_ca_rmsd"] for m in methods],
        "median RMSD (A)",
        lower_is_better=True,
    )
    bar_svg(
        chart_dir / "interface_reranker_success_rmsd_le4.svg",
        "Cross-validated reranking: fraction interface CA RMSD <= 4A",
        methods,
        [cv_summary[m]["fraction_rmsd_le_4A"] for m in methods],
        "fraction",
    )

    print(json.dumps(cv_summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
