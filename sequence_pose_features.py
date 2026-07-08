#!/usr/bin/env python3
"""Sequence and contact-patch sequence features for pose filters."""

from __future__ import annotations

import math
from collections import Counter


AA = "ACDEFGHIKLMNPQRSTVWY"
HYDROPHOBIC = set("AILMFWYV")
POLAR = set("STNQCY")
POSITIVE = set("KRH")
NEGATIVE = set("DE")
AROMATIC = set("FWY")


AA_CLASS = {}
for aa in AA:
    if aa in POSITIVE:
        AA_CLASS[aa] = "pos"
    elif aa in NEGATIVE:
        AA_CLASS[aa] = "neg"
    elif aa in HYDROPHOBIC:
        AA_CLASS[aa] = "hyd"
    elif aa in AROMATIC:
        AA_CLASS[aa] = "aro"
    elif aa in POLAR:
        AA_CLASS[aa] = "pol"
    else:
        AA_CLASS[aa] = "other"


SEQ_POSE_FEATURES = [
    "seq_cdr_total_len_log",
    "seq_cdr_h3_len_log",
    "seq_antigen_len_log",
    "seq_cdr_hydrophobic_fraction",
    "seq_cdr_polar_fraction",
    "seq_cdr_charged_fraction",
    "seq_cdr_aromatic_fraction",
    "seq_h3_hydrophobic_fraction",
    "seq_h3_polar_fraction",
    "seq_h3_aromatic_fraction",
    "seq_antigen_hydrophobic_fraction",
    "seq_antigen_polar_fraction",
    "seq_antigen_charged_fraction",
    "seq_antigen_aromatic_fraction",
    "seq_patch_cdr_len_log",
    "seq_patch_epitope_len_log",
    "seq_patch_cdr_hydrophobic_fraction",
    "seq_patch_cdr_polar_fraction",
    "seq_patch_cdr_charged_fraction",
    "seq_patch_cdr_aromatic_fraction",
    "seq_patch_epitope_hydrophobic_fraction",
    "seq_patch_epitope_polar_fraction",
    "seq_patch_epitope_charged_fraction",
    "seq_patch_epitope_aromatic_fraction",
    "seq_patch_charge_complementarity",
    "seq_patch_charge_repulsion",
    "seq_patch_charge_balance",
    "seq_patch_hydrophobic_match",
    "seq_patch_aromatic_match",
    "seq_patch_polar_match",
    "seq_patch_hydrophobic_polar_mismatch",
    "seq_patch_unsatisfied_polar_proxy",
    "seq_patch_interface_energy_proxy",
    "seq_patch_stability_x_contact_density",
    "seq_patch_stability_x_bsa_log",
    "seq_patch_stability_x_shape",
]


def clean_seq(seq: str) -> str:
    allowed = set(AA)
    return "".join(ch for ch in str(seq).upper() if ch in allowed)


def fraction(seq: str, chars: set[str]) -> float:
    seq = clean_seq(seq)
    return sum(1 for ch in seq if ch in chars) / len(seq) if seq else 0.0


def charged_fraction(seq: str) -> float:
    return fraction(seq, POSITIVE | NEGATIVE)


def log1p(value: float) -> float:
    return math.log1p(max(0.0, value))


def patch_pair_features(cdr_seq: str, epitope_seq: str) -> dict[str, float]:
    cdr = clean_seq(cdr_seq)
    epi = clean_seq(epitope_seq)
    cdr_counts = Counter(cdr)
    epi_counts = Counter(epi)
    total = max(1, len(cdr) * len(epi))

    def pair_fraction(left: set[str], right: set[str]) -> float:
        return sum(cdr_counts[a] * epi_counts[b] for a in left for b in right) / total

    charge_comp = pair_fraction(POSITIVE, NEGATIVE) + pair_fraction(NEGATIVE, POSITIVE)
    charge_rep = pair_fraction(POSITIVE, POSITIVE) + pair_fraction(NEGATIVE, NEGATIVE)
    hyd_match = pair_fraction(HYDROPHOBIC, HYDROPHOBIC)
    aro_match = pair_fraction(AROMATIC, AROMATIC)
    polar_match = pair_fraction(POLAR, POLAR) + charge_comp
    hyd_pol_mismatch = pair_fraction(HYDROPHOBIC, POLAR | POSITIVE | NEGATIVE) + pair_fraction(POLAR | POSITIVE | NEGATIVE, HYDROPHOBIC)
    unsat_polar = (
        (fraction(cdr, POLAR) + fraction(cdr, POSITIVE) + fraction(cdr, NEGATIVE)) * (fraction(epi, HYDROPHOBIC) + 0.5 * fraction(epi, AROMATIC))
        + (fraction(epi, POLAR) + fraction(epi, POSITIVE) + fraction(epi, NEGATIVE)) * (fraction(cdr, HYDROPHOBIC) + 0.5 * fraction(cdr, AROMATIC))
    )
    energy = 2.0 * charge_comp + 1.2 * hyd_match + 0.8 * aro_match + 0.6 * polar_match - 2.0 * charge_rep - 0.8 * hyd_pol_mismatch - 0.5 * unsat_polar
    return {
        "seq_patch_charge_complementarity": charge_comp,
        "seq_patch_charge_repulsion": charge_rep,
        "seq_patch_charge_balance": charge_comp - charge_rep,
        "seq_patch_hydrophobic_match": hyd_match,
        "seq_patch_aromatic_match": aro_match,
        "seq_patch_polar_match": polar_match,
        "seq_patch_hydrophobic_polar_mismatch": hyd_pol_mismatch,
        "seq_patch_unsatisfied_polar_proxy": unsat_polar,
        "seq_patch_interface_energy_proxy": energy,
    }


def sequence_pose_feature_dict(row: dict) -> dict[str, float]:
    cdr_seq = "".join(clean_seq(row.get(key, "")) for key in ("cdr_h1_seq", "cdr_h2_seq", "cdr_h3_seq", "cdr_l1_seq", "cdr_l2_seq", "cdr_l3_seq"))
    h3_seq = clean_seq(row.get("cdr_h3_seq", ""))
    antigen = clean_seq(row.get("antigen_sequence", ""))
    patch_cdr = clean_seq(row.get("seq_patch_cdr_sequence", "")) or cdr_seq
    patch_epi = clean_seq(row.get("seq_patch_epitope_sequence", ""))
    pair = patch_pair_features(patch_cdr, patch_epi)
    stability = pair["seq_patch_interface_energy_proxy"]
    contact_density = _to_float(row, "contact_density_per_bsa")
    bsa = _to_float(row, "bsa")
    shape = _to_float(row, "shape_complementarity_proxy")
    out = {
        "seq_cdr_total_len_log": log1p(len(cdr_seq)),
        "seq_cdr_h3_len_log": log1p(len(h3_seq)),
        "seq_antigen_len_log": log1p(len(antigen)),
        "seq_cdr_hydrophobic_fraction": fraction(cdr_seq, HYDROPHOBIC),
        "seq_cdr_polar_fraction": fraction(cdr_seq, POLAR),
        "seq_cdr_charged_fraction": charged_fraction(cdr_seq),
        "seq_cdr_aromatic_fraction": fraction(cdr_seq, AROMATIC),
        "seq_h3_hydrophobic_fraction": fraction(h3_seq, HYDROPHOBIC),
        "seq_h3_polar_fraction": fraction(h3_seq, POLAR),
        "seq_h3_aromatic_fraction": fraction(h3_seq, AROMATIC),
        "seq_antigen_hydrophobic_fraction": fraction(antigen, HYDROPHOBIC),
        "seq_antigen_polar_fraction": fraction(antigen, POLAR),
        "seq_antigen_charged_fraction": charged_fraction(antigen),
        "seq_antigen_aromatic_fraction": fraction(antigen, AROMATIC),
        "seq_patch_cdr_len_log": log1p(len(patch_cdr)),
        "seq_patch_epitope_len_log": log1p(len(patch_epi)),
        "seq_patch_cdr_hydrophobic_fraction": fraction(patch_cdr, HYDROPHOBIC),
        "seq_patch_cdr_polar_fraction": fraction(patch_cdr, POLAR),
        "seq_patch_cdr_charged_fraction": charged_fraction(patch_cdr),
        "seq_patch_cdr_aromatic_fraction": fraction(patch_cdr, AROMATIC),
        "seq_patch_epitope_hydrophobic_fraction": fraction(patch_epi, HYDROPHOBIC),
        "seq_patch_epitope_polar_fraction": fraction(patch_epi, POLAR),
        "seq_patch_epitope_charged_fraction": charged_fraction(patch_epi),
        "seq_patch_epitope_aromatic_fraction": fraction(patch_epi, AROMATIC),
        **pair,
        "seq_patch_stability_x_contact_density": stability * contact_density,
        "seq_patch_stability_x_bsa_log": stability * log1p(bsa),
        "seq_patch_stability_x_shape": stability * shape,
    }
    return out


def _to_float(row: dict, key: str) -> float:
    try:
        value = float(row.get(key, 0.0))
        return value if math.isfinite(value) else 0.0
    except Exception:
        return 0.0
