#!/usr/bin/env python3
"""Extract Boltz confidence and predicted interface features for pose reranking."""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import re
import tempfile
from collections import defaultdict
from pathlib import Path

import freesasa
import gemmi

from boltz_pilot_gold300 import load_plain_structure, prediction_files, read_tsv
from filter_sabdab_dataset import AA3_TO1, collect_atoms, contact_pairs, is_heavy_atom, protein_residues, write_pdb_for_chains


HYDROPHOBIC = {"ALA", "VAL", "ILE", "LEU", "MET", "PHE", "TRP", "TYR", "PRO", "CYS"}
POSITIVE = {"LYS", "ARG", "HIS"}
NEGATIVE = {"ASP", "GLU"}
POLAR = {"SER", "THR", "ASN", "GLN", "TYR", "CYS", "TRP", "HIS"}
AROMATIC = {"PHE", "TYR", "TRP", "HIS"}
SIDECHAIN_CHARGED = {
    "LYS": {"NZ"},
    "ARG": {"NH1", "NH2", "NE"},
    "HIS": {"ND1", "NE2"},
    "ASP": {"OD1", "OD2"},
    "GLU": {"OE1", "OE2"},
}


def write_tsv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def fnum(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def fmt(value: float) -> str:
    if value is None:
        return "nan"
    try:
        if math.isnan(value):
            return "nan"
    except TypeError:
        pass
    return f"{float(value):.6g}"


def mean(values: list[float]) -> float:
    finite = [v for v in values if not math.isnan(v)]
    return sum(finite) / len(finite) if finite else float("nan")


def confidence_path(prediction: Path) -> Path:
    match = re.search(r"_model_(\d+)\.(?:cif|mmcif)$", prediction.name)
    if not match:
        return prediction.with_name("confidence_" + prediction.stem + ".json")
    case_id = prediction.name[: match.start()]
    return prediction.with_name(f"confidence_{case_id}_model_{match.group(1)}.json")


def model_index(prediction: Path) -> int:
    match = re.search(r"_model_(\d+)\.(?:cif|mmcif)$", prediction.name)
    return int(match.group(1)) if match else -1


def avg_pair(matrix: dict, a: int, b: int) -> float:
    vals = []
    for x, y in ((a, b), (b, a)):
        try:
            vals.append(float(matrix[str(x)][str(y)]))
        except (KeyError, TypeError, ValueError):
            pass
    return mean(vals)


def confidence_features(prediction: Path) -> dict[str, str]:
    path = confidence_path(prediction)
    out: dict[str, str] = {"confidence_json": str(path)}
    if not path.exists():
        return out
    data = json.loads(path.read_text(encoding="utf-8"))
    for key in (
        "confidence_score",
        "ptm",
        "iptm",
        "ligand_iptm",
        "protein_iptm",
        "complex_plddt",
        "complex_iplddt",
        "complex_pde",
        "complex_ipde",
    ):
        out[key] = fmt(fnum(data.get(key)))
    chains_ptm = data.get("chains_ptm") or {}
    for idx, name in enumerate(("H", "L", "A")):
        out[f"chains_ptm_{name}"] = fmt(fnum(chains_ptm.get(str(idx))))
    pair = data.get("pair_chains_iptm") or {}
    hl = avg_pair(pair, 0, 1)
    ha = avg_pair(pair, 0, 2)
    la = avg_pair(pair, 1, 2)
    out["pair_iptm_HL"] = fmt(hl)
    out["pair_iptm_HA"] = fmt(ha)
    out["pair_iptm_LA"] = fmt(la)
    out["pair_iptm_ab_ag_mean"] = fmt(mean([ha, la]))
    out["pair_iptm_ab_ag_min"] = fmt(min(ha, la) if not (math.isnan(ha) or math.isnan(la)) else float("nan"))
    return out


def seq_cdr_ordinals(sequence: str, cdr_seq: str) -> set[int]:
    if not sequence or not cdr_seq:
        return set()
    start = sequence.find(cdr_seq)
    if start < 0:
        return set()
    return set(range(start + 1, start + len(cdr_seq) + 1))


def cdr_sets(row: dict) -> tuple[set[tuple[str, int]], set[tuple[str, int]]]:
    cdr = set()
    h3 = set()
    specs = [
        ("H", "vh_sequence", "cdr_h1_seq"),
        ("H", "vh_sequence", "cdr_h2_seq"),
        ("H", "vh_sequence", "cdr_h3_seq"),
        ("L", "vl_sequence", "cdr_l1_seq"),
        ("L", "vl_sequence", "cdr_l2_seq"),
        ("L", "vl_sequence", "cdr_l3_seq"),
    ]
    for chain, seq_key, cdr_key in specs:
        ords = seq_cdr_ordinals(row.get(seq_key, ""), row.get(cdr_key, ""))
        cdr.update((chain, idx) for idx in ords)
        if cdr_key == "cdr_h3_seq":
            h3.update((chain, idx) for idx in ords)
    return cdr, h3


def cdr_loop_sets(row: dict) -> dict[str, set[tuple[str, int]]]:
    specs = [
        ("cdr_h1", "H", "vh_sequence", "cdr_h1_seq"),
        ("cdr_h2", "H", "vh_sequence", "cdr_h2_seq"),
        ("cdr_h3", "H", "vh_sequence", "cdr_h3_seq"),
        ("cdr_l1", "L", "vl_sequence", "cdr_l1_seq"),
        ("cdr_l2", "L", "vl_sequence", "cdr_l2_seq"),
        ("cdr_l3", "L", "vl_sequence", "cdr_l3_seq"),
    ]
    loops = {}
    for label, chain, seq_key, cdr_key in specs:
        ords = seq_cdr_ordinals(row.get(seq_key, ""), row.get(cdr_key, ""))
        loops[label] = {(chain, idx) for idx in ords}
    return loops


def residue_maps(model: gemmi.Model) -> dict[str, dict[str, tuple[int, str]]]:
    maps: dict[str, dict[str, tuple[int, str]]] = {}
    for chain in ("H", "L", "A"):
        maps[chain] = {}
        for idx, residue in enumerate(protein_residues(model, chain), 1):
            key = str(residue.seqid.num) + residue.seqid.icode.strip()
            maps[chain][key] = (idx, residue.name)
    return maps


def atom_residue_key(atom) -> tuple[str, str]:
    return (atom.chain, atom.resseq)


def residue_contact_sets(model: gemmi.Model, cutoff: float) -> tuple[set[tuple[str, int]], set[int], set[tuple[tuple[str, int], int]], set[tuple[tuple[str, str], tuple[str, str]]]]:
    ab_atoms = collect_atoms(model, {"H", "L"})
    ag_atoms = collect_atoms(model, {"A"})
    pairs = contact_pairs(ab_atoms, ag_atoms, cutoff)
    maps = residue_maps(model)
    para: set[tuple[str, int]] = set()
    epi: set[int] = set()
    contacts: set[tuple[tuple[str, int], int]] = set()
    resname_pairs: set[tuple[tuple[str, str], tuple[str, str]]] = set()
    for i, j in pairs:
        a = ab_atoms[i]
        b = ag_atoms[j]
        if a.resseq not in maps.get(a.chain, {}) or b.resseq not in maps.get(b.chain, {}):
            continue
        ab_idx, ab_name = maps[a.chain][a.resseq]
        ag_idx, ag_name = maps[b.chain][b.resseq]
        ab_res = (a.chain, ab_idx)
        para.add(ab_res)
        epi.add(ag_idx)
        contacts.add((ab_res, ag_idx))
        resname_pairs.add(((a.chain, a.resseq, ab_name), (b.chain, b.resseq, ag_name)))
    return para, epi, contacts, resname_pairs


def dist2(a, b) -> float:
    return (a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def norm(vec: list[float]) -> float:
    return math.sqrt(dot(vec, vec))


def mat_vec(matrix: list[list[float]], vec: list[float]) -> list[float]:
    return [sum(matrix[i][j] * vec[j] for j in range(3)) for i in range(3)]


def unit(vec: list[float]) -> list[float]:
    length = norm(vec)
    return [v / length for v in vec] if length else [0.0, 0.0, 0.0]


def smallest_eigenvector_symmetric_3x3(matrix: list[list[float]]) -> list[float]:
    trace = sum(matrix[i][i] for i in range(3))
    shifted = [[(trace if i == j else 0.0) - matrix[i][j] for j in range(3)] for i in range(3)]
    vec = [1.0, 1.0, 1.0]
    for _ in range(80):
        nxt = unit(mat_vec(shifted, vec))
        if norm([nxt[i] - vec[i] for i in range(3)]) < 1e-10:
            return nxt
        vec = nxt
    return vec


def eigenvalues_symmetric_3x3(matrix: list[list[float]]) -> list[float]:
    m = matrix
    p1 = m[0][1] ** 2 + m[0][2] ** 2 + m[1][2] ** 2
    if p1 == 0:
        return sorted([m[0][0], m[1][1], m[2][2]], reverse=True)
    q = (m[0][0] + m[1][1] + m[2][2]) / 3.0
    p2 = (m[0][0] - q) ** 2 + (m[1][1] - q) ** 2 + (m[2][2] - q) ** 2 + 2.0 * p1
    p = math.sqrt(max(0.0, p2 / 6.0))
    if p == 0:
        return [q, q, q]
    b = [[(m[i][j] - (q if i == j else 0.0)) / p for j in range(3)] for i in range(3)]
    det_b = (
        b[0][0] * (b[1][1] * b[2][2] - b[1][2] * b[2][1])
        - b[0][1] * (b[1][0] * b[2][2] - b[1][2] * b[2][0])
        + b[0][2] * (b[1][0] * b[2][1] - b[1][1] * b[2][0])
    )
    r = max(-1.0, min(1.0, det_b / 2.0))
    phi = math.acos(r) / 3.0
    eig1 = q + 2.0 * p * math.cos(phi)
    eig3 = q + 2.0 * p * math.cos(phi + 2.0 * math.pi / 3.0)
    eig2 = 3.0 * q - eig1 - eig3
    return sorted([eig1, eig2, eig3], reverse=True)


def residue_lookup_by_ordinal(model: gemmi.Model) -> dict[tuple[str, int], gemmi.Residue]:
    lookup = {}
    for chain in ("H", "L", "A"):
        for idx, residue in enumerate(protein_residues(model, chain), 1):
            lookup[(chain, idx)] = residue
    return lookup


def patch_points(
    model: gemmi.Model,
    residue_keys: set[tuple[str, int]],
    expand_radius: float = 4.0,
) -> list[tuple[float, float, float, str, str]]:
    lookup = residue_lookup_by_ordinal(model)
    seed_atoms = []
    for key in residue_keys:
        residue = lookup.get(key)
        if not residue:
            continue
        for atom in residue:
            if is_heavy_atom(atom):
                seed_atoms.append(atom.pos)
    if not seed_atoms:
        return []
    radius2 = expand_radius * expand_radius
    chain_set = {key[0] for key in residue_keys}
    points = []
    seen = set()
    for chain in chain_set:
        for idx, residue in enumerate(protein_residues(model, chain), 1):
            for atom in residue:
                if not is_heavy_atom(atom):
                    continue
                if not any(dist2(atom.pos, seed) <= radius2 for seed in seed_atoms):
                    continue
                atom_key = (chain, idx, atom.name.strip())
                if atom_key in seen:
                    continue
                seen.add(atom_key)
                points.append((atom.pos.x, atom.pos.y, atom.pos.z, residue.name, atom.name.strip()))
    return points


def atom_polarity(atom_name: str) -> str:
    first = atom_name.strip()[:1]
    if first in {"N", "O", "S"}:
        return "polar"
    return "apolar"


def patch_descriptor(prefix: str, points: list[tuple[float, float, float, str, str]], residue_count: int) -> dict[str, float]:
    if len(points) < 3:
        return {
            f"{prefix}_patch_point_count": float(len(points)),
            f"{prefix}_patch_residue_count": float(residue_count),
            f"{prefix}_patch_radius_gyration": float("nan"),
            f"{prefix}_patch_density": float("nan"),
            f"{prefix}_patch_linearity": float("nan"),
            f"{prefix}_patch_planarity": float("nan"),
            f"{prefix}_patch_sphericity": float("nan"),
            f"{prefix}_patch_normal_x": float("nan"),
            f"{prefix}_patch_normal_y": float("nan"),
            f"{prefix}_patch_normal_z": float("nan"),
            f"{prefix}_patch_hydrophobic_fraction": float("nan"),
            f"{prefix}_patch_polar_atom_fraction": float("nan"),
            f"{prefix}_patch_positive_fraction": float("nan"),
            f"{prefix}_patch_negative_fraction": float("nan"),
            f"{prefix}_patch_aromatic_fraction": float("nan"),
        }
    coords = [[p[0], p[1], p[2]] for p in points]
    center = [mean([coord[i] for coord in coords]) for i in range(3)]
    centered = [[coord[i] - center[i] for i in range(3)] for coord in coords]
    cov = [[mean([point[i] * point[j] for point in centered]) for j in range(3)] for i in range(3)]
    eig = [max(0.0, v) for v in eigenvalues_symmetric_3x3(cov)]
    largest = eig[0] if eig[0] > 1e-12 else float("nan")
    rg = math.sqrt(sum(eig))
    volume = 4.0 / 3.0 * math.pi * rg**3 if rg > 0 else float("nan")
    normal = smallest_eigenvector_symmetric_3x3(cov)
    residues = [p[3] for p in points]
    atoms = [p[4] for p in points]
    return {
        f"{prefix}_patch_point_count": float(len(points)),
        f"{prefix}_patch_residue_count": float(residue_count),
        f"{prefix}_patch_radius_gyration": rg,
        f"{prefix}_patch_density": len(points) / volume if not math.isnan(volume) and volume > 0 else float("nan"),
        f"{prefix}_patch_linearity": (eig[0] - eig[1]) / largest if not math.isnan(largest) else float("nan"),
        f"{prefix}_patch_planarity": (eig[1] - eig[2]) / largest if not math.isnan(largest) else float("nan"),
        f"{prefix}_patch_sphericity": eig[2] / largest if not math.isnan(largest) else float("nan"),
        f"{prefix}_patch_normal_x": normal[0],
        f"{prefix}_patch_normal_y": normal[1],
        f"{prefix}_patch_normal_z": normal[2],
        f"{prefix}_patch_hydrophobic_fraction": sum(1 for r in residues if r in HYDROPHOBIC) / len(points),
        f"{prefix}_patch_polar_atom_fraction": sum(1 for a in atoms if atom_polarity(a) == "polar") / len(points),
        f"{prefix}_patch_positive_fraction": sum(1 for r in residues if r in POSITIVE) / len(points),
        f"{prefix}_patch_negative_fraction": sum(1 for r in residues if r in NEGATIVE) / len(points),
        f"{prefix}_patch_aromatic_fraction": sum(1 for r in residues if r in AROMATIC) / len(points),
    }


def surface_patch_descriptors(
    model: gemmi.Model,
    para: set[tuple[str, int]],
    epi: set[int],
    cdr: set[tuple[str, int]],
    h3: set[tuple[str, int]],
) -> dict[str, float]:
    cdr_patch_res = para & cdr
    h3_patch_res = para & h3
    epi_patch_res = {("A", idx) for idx in epi}
    cdr_points = patch_points(model, cdr_patch_res)
    epi_points = patch_points(model, epi_patch_res)
    h3_points = patch_points(model, h3_patch_res)
    out = {}
    out.update(patch_descriptor("cdr", cdr_points, len(cdr_patch_res)))
    out.update(patch_descriptor("epitope", epi_points, len(epi_patch_res)))
    out.update(patch_descriptor("h3", h3_points, len(h3_patch_res)))

    def val(prefix: str, key: str) -> float:
        return float(out.get(f"{prefix}_patch_{key}", float("nan")))

    cdr_normal = [val("cdr", "normal_x"), val("cdr", "normal_y"), val("cdr", "normal_z")]
    epi_normal = [val("epitope", "normal_x"), val("epitope", "normal_y"), val("epitope", "normal_z")]
    normal_alignment = abs(dot(cdr_normal, epi_normal)) if not any(math.isnan(v) for v in cdr_normal + epi_normal) else float("nan")
    cdr_shape = [val("cdr", key) for key in ("linearity", "planarity", "sphericity")]
    epi_shape = [val("epitope", key) for key in ("linearity", "planarity", "sphericity")]
    cdr_chem = [val("cdr", key) for key in ("hydrophobic_fraction", "polar_atom_fraction", "positive_fraction", "negative_fraction", "aromatic_fraction")]
    epi_chem = [val("epitope", key) for key in ("hydrophobic_fraction", "polar_atom_fraction", "positive_fraction", "negative_fraction", "aromatic_fraction")]
    shape_l2 = math.sqrt(sum((a - b) ** 2 for a, b in zip(cdr_shape, epi_shape))) if not any(math.isnan(v) for v in cdr_shape + epi_shape) else float("nan")
    chem_l2 = math.sqrt(sum((a - b) ** 2 for a, b in zip(cdr_chem, epi_chem))) if not any(math.isnan(v) for v in cdr_chem + epi_chem) else float("nan")
    chem_norm = norm(cdr_chem) * norm(epi_chem)
    chem_cosine = dot(cdr_chem, epi_chem) / chem_norm if chem_norm else float("nan")
    out.update(
        {
            "patch_normal_alignment_abs": normal_alignment,
            "patch_shape_descriptor_l2": shape_l2,
            "patch_chem_descriptor_l2": chem_l2,
            "patch_chem_descriptor_cosine": chem_cosine,
            "patch_hydrophobic_match": 1.0 - abs(val("cdr", "hydrophobic_fraction") - val("epitope", "hydrophobic_fraction")),
            "patch_polar_atom_match": 1.0 - abs(val("cdr", "polar_atom_fraction") - val("epitope", "polar_atom_fraction")),
            "patch_charge_complementarity_proxy": val("cdr", "positive_fraction") * val("epitope", "negative_fraction") + val("cdr", "negative_fraction") * val("epitope", "positive_fraction"),
            "patch_charge_repulsion_proxy": val("cdr", "positive_fraction") * val("epitope", "positive_fraction") + val("cdr", "negative_fraction") * val("epitope", "negative_fraction"),
        }
    )
    return out


def atom_features(model: gemmi.Model, cutoff: float, interface_area: float) -> dict[str, float]:
    ab_atoms = collect_atoms(model, {"H", "L"})
    ag_atoms = collect_atoms(model, {"A"})
    pairs = contact_pairs(ab_atoms, ag_atoms, cutoff)
    clash_pairs = 0
    close_good = 0
    hbonds = 0
    salt = 0
    hydrophobic = 0
    polar_pairs = 0
    charged_pairs = 0
    support_distances = []
    seen_res_pairs = set()
    for i, j in pairs:
        a = ab_atoms[i]
        b = ag_atoms[j]
        d = math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)
        support_distances.append(d)
        if d < 2.0:
            clash_pairs += 1
        if 2.6 <= d <= 4.2:
            close_good += 1
        if a.resname in HYDROPHOBIC and b.resname in HYDROPHOBIC:
            hydrophobic += 1
        if a.atom[0] in {"N", "O", "S"} and b.atom[0] in {"N", "O", "S"} and d <= 3.5:
            hbonds += 1
            polar_pairs += 1
        if a.resname in POSITIVE | NEGATIVE and b.resname in POSITIVE | NEGATIVE:
            charged_pairs += 1
        if (
            a.resname in POSITIVE
            and b.resname in NEGATIVE
            or a.resname in NEGATIVE
            and b.resname in POSITIVE
        ) and a.atom.strip() in SIDECHAIN_CHARGED.get(a.resname, set()) and b.atom.strip() in SIDECHAIN_CHARGED.get(b.resname, set()) and d <= 4.0:
            salt += 1
        seen_res_pairs.add((a.chain, a.resseq, b.chain, b.resseq))
    denom_area = interface_area if interface_area and interface_area > 0 else float("nan")
    denom_contacts = len(seen_res_pairs) if seen_res_pairs else float("nan")
    return {
        "heavy_atom_contacts_pred": float(len(pairs)),
        "residue_contact_pairs_pred": float(len(seen_res_pairs)),
        "clash_count": float(clash_pairs),
        "clash_score_per_1000_contacts": 1000.0 * clash_pairs / len(pairs) if pairs else float("nan"),
        "shape_complementarity_proxy": close_good / len(pairs) if pairs else float("nan"),
        "mean_contact_atom_distance": mean(support_distances),
        "hbond_count_proxy": float(hbonds),
        "salt_bridge_count_proxy": float(salt),
        "hydrophobic_contact_count": float(hydrophobic),
        "charged_contact_count": float(charged_pairs),
        "polar_contact_count": float(polar_pairs),
        "hydrogen_bond_density": hbonds / denom_area if not math.isnan(denom_area) else float("nan"),
        "salt_bridge_density": salt / denom_area if not math.isnan(denom_area) else float("nan"),
        "hydrophobic_contact_density": hydrophobic / denom_area if not math.isnan(denom_area) else float("nan"),
        "contact_density_per_bsa": len(pairs) / denom_area if not math.isnan(denom_area) else float("nan"),
        "contacts_per_residue_pair": len(pairs) / denom_contacts if not math.isnan(denom_contacts) else float("nan"),
    }


def entropy(counts: list[int]) -> float:
    total = sum(counts)
    if not total:
        return 0.0
    value = 0.0
    for count in counts:
        if count:
            p = count / total
            value -= p * math.log(p)
    return value / math.log(len(counts)) if len(counts) > 1 else 0.0


def residue_category(resname: str) -> str:
    if resname in POSITIVE:
        return "positive"
    if resname in NEGATIVE:
        return "negative"
    if resname in AROMATIC:
        return "aromatic"
    if resname in HYDROPHOBIC:
        return "hydrophobic"
    if resname in POLAR:
        return "polar"
    return "other"


def span_features(indices: set[int]) -> tuple[float, float, float]:
    if not indices:
        return float("nan"), 0.0, 0.0
    ordered = sorted(indices)
    span = ordered[-1] - ordered[0] + 1
    gaps = sum(1 for a, b in zip(ordered, ordered[1:]) if b - a > 1)
    return float(span), len(indices) / span if span else 0.0, float(gaps + 1)


def contact_map_fingerprint(
    contacts: set[tuple[tuple[str, int], int]],
    cdr: set[tuple[str, int]],
    h3: set[tuple[str, int]],
    loops: dict[str, set[tuple[str, int]]],
    resname_pairs: set[tuple[tuple[str, str, str], tuple[str, str, str]]],
) -> dict[str, float]:
    para_contacted = {ab for ab, _epi in contacts}
    epi_contacted = {epi for _ab, epi in contacts}
    cdr_contacts = para_contacted & cdr
    n_contacts = len(contacts)
    n_para = len(para_contacted)
    n_epi = len(epi_contacted)
    cdr_possible = max(1, len(cdr) * n_epi)
    para_degrees = defaultdict(int)
    epi_degrees = defaultdict(int)
    chain_counts = {"H": 0, "L": 0}
    for ab, epi in contacts:
        para_degrees[ab] += 1
        epi_degrees[epi] += 1
        if ab[0] in chain_counts:
            chain_counts[ab[0]] += 1
    loop_counts = {label: sum(1 for ab, _epi in contacts if ab in keys) for label, keys in loops.items()}
    loop_total = sum(loop_counts.values())
    epi_span, epi_contiguity, epi_patch_count = span_features(epi_contacted)
    h3_degrees = [para_degrees[key] for key in h3 if key in para_degrees]
    cdr_degrees = [para_degrees[key] for key in cdr if key in para_degrees]

    cat_pair_counts = defaultdict(int)
    charge_complementary = 0
    charge_repulsive = 0
    for ab_info, ag_info in resname_pairs:
        ab_cat = residue_category(ab_info[2])
        ag_cat = residue_category(ag_info[2])
        cat_pair_counts[(ab_cat, ag_cat)] += 1
        if {ab_cat, ag_cat} == {"positive", "negative"}:
            charge_complementary += 1
        if ab_cat == ag_cat and ab_cat in {"positive", "negative"}:
            charge_repulsive += 1
    pair_total = sum(cat_pair_counts.values())

    out = {
        "contact_map_density": n_contacts / cdr_possible,
        "paratope_contact_degree_mean": n_contacts / n_para if n_para else 0.0,
        "paratope_contact_degree_max": float(max(para_degrees.values()) if para_degrees else 0),
        "epitope_contact_degree_mean": n_contacts / n_epi if n_epi else 0.0,
        "epitope_contact_degree_max": float(max(epi_degrees.values()) if epi_degrees else 0),
        "contact_map_loop_entropy": entropy(list(loop_counts.values())),
        "contact_map_epitope_entropy": entropy(list(epi_degrees.values())),
        "contact_map_chain_balance": 1.0 - abs(chain_counts["H"] - chain_counts["L"]) / n_contacts if n_contacts else 0.0,
        "h3_contact_map_fraction": sum(1 for ab, _epi in contacts if ab in h3) / n_contacts if n_contacts else 0.0,
        "h3_contact_degree_mean": mean([float(v) for v in h3_degrees]),
        "cdr_contact_degree_mean": mean([float(v) for v in cdr_degrees]),
        "epitope_contact_span": epi_span,
        "epitope_contact_contiguity": epi_contiguity,
        "epitope_contact_patch_count": epi_patch_count,
        "contact_pair_charge_complement_fraction": charge_complementary / pair_total if pair_total else 0.0,
        "contact_pair_charge_repulsion_fraction": charge_repulsive / pair_total if pair_total else 0.0,
    }
    for label in ("cdr_h1", "cdr_h2", "cdr_h3", "cdr_l1", "cdr_l2", "cdr_l3"):
        out[f"{label}_contact_map_fraction"] = loop_counts[label] / loop_total if loop_total else 0.0
    for ab_cat, ag_cat, name in (
        ("hydrophobic", "hydrophobic", "contact_pair_hydrophobic_hydrophobic_fraction"),
        ("aromatic", "aromatic", "contact_pair_aromatic_aromatic_fraction"),
        ("polar", "polar", "contact_pair_polar_polar_fraction"),
        ("positive", "negative", "contact_pair_positive_negative_fraction"),
        ("negative", "positive", "contact_pair_negative_positive_fraction"),
    ):
        out[name] = cat_pair_counts[(ab_cat, ag_cat)] / pair_total if pair_total else 0.0
    return out


def sasa_total(structure: gemmi.Structure, chains: set[str], tmpdir: Path) -> float:
    path = tmpdir / ("chains_" + "_".join(sorted(chains)) + ".pdb")
    write_pdb_for_chains(structure, chains, path)
    return freesasa.calc(freesasa.Structure(str(path))).totalArea()


def residue_area_tables(structure: gemmi.Structure, chains: set[str], tmpdir: Path, label: str) -> tuple[dict, dict[str, str]]:
    path = tmpdir / f"{label}_{'_'.join(sorted(chains))}.pdb"
    write_pdb_for_chains(structure, chains, path)
    pdb_chain_names = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
    chain_map = {name: pdb_chain_names[i] for i, name in enumerate(sorted(chains))}
    result = freesasa.calc(freesasa.Structure(str(path)))
    return result.residueAreas(), chain_map


def residue_area_value(area, attr: str) -> float:
    value = getattr(area, attr, 0.0)
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def selected_surface_area(area_tables: dict, chain_map: dict[str, str], keys: set[tuple[str, str]]) -> dict[str, float]:
    total = 0.0
    polar = 0.0
    apolar = 0.0
    found = 0
    for chain, seqid in keys:
        pdb_chain = chain_map.get(chain)
        area = (area_tables.get(pdb_chain) or {}).get(seqid) if pdb_chain else None
        if area is None:
            continue
        found += 1
        total += residue_area_value(area, "total")
        polar += residue_area_value(area, "polar")
        apolar += residue_area_value(area, "apolar")
    return {"total": total, "polar": polar, "apolar": apolar, "found": float(found)}


def ordinal_residue_keys(model: gemmi.Model, residues: set[tuple[str, int]] | set[int], chain: str | None = None) -> set[tuple[str, str]]:
    wanted = {(chain, idx) for idx in residues} if chain else set(residues)
    keys = set()
    for chain_name in ("H", "L", "A"):
        if chain and chain_name != chain:
            continue
        for idx, residue in enumerate(protein_residues(model, chain_name), 1):
            key = (chain_name, idx)
            if key in wanted:
                seqid = str(residue.seqid.num) + residue.seqid.icode.strip()
                keys.add((chain_name, seqid))
    return keys


def surface_ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator > 0 else float("nan")


def selected_surface_features(
    structure: gemmi.Structure,
    model: gemmi.Model,
    cdr: set[tuple[str, int]],
    epi: set[int],
    tmpdir: Path,
) -> dict[str, float]:
    cdr_keys = ordinal_residue_keys(model, cdr)
    epi_keys = ordinal_residue_keys(model, epi, chain="A")
    cdr_free_tables, cdr_free_map = residue_area_tables(structure, {"H", "L"}, tmpdir, "cdr_free")
    epi_free_tables, epi_free_map = residue_area_tables(structure, {"A"}, tmpdir, "epi_free")
    complex_tables, complex_map = residue_area_tables(structure, {"H", "L", "A"}, tmpdir, "complex")

    cdr_free = selected_surface_area(cdr_free_tables, cdr_free_map, cdr_keys)
    cdr_complex = selected_surface_area(complex_tables, complex_map, cdr_keys)
    epi_free = selected_surface_area(epi_free_tables, epi_free_map, epi_keys)
    epi_complex = selected_surface_area(complex_tables, complex_map, epi_keys)
    cdr_buried = max(0.0, cdr_free["total"] - cdr_complex["total"])
    epi_buried = max(0.0, epi_free["total"] - epi_complex["total"])
    cdr_polar_fraction = surface_ratio(cdr_free["polar"], cdr_free["total"])
    epi_polar_fraction = surface_ratio(epi_free["polar"], epi_free["total"])
    polarity_match = (
        1.0 - abs(cdr_polar_fraction - epi_polar_fraction)
        if not (math.isnan(cdr_polar_fraction) or math.isnan(epi_polar_fraction))
        else float("nan")
    )
    burial_balance = (
        1.0 - abs(cdr_buried - epi_buried) / (cdr_buried + epi_buried)
        if cdr_buried + epi_buried > 0
        else float("nan")
    )
    return {
        "cdr_surface_residue_count": cdr_free["found"],
        "cdr_surface_area": cdr_free["total"],
        "cdr_surface_polar_area": cdr_free["polar"],
        "cdr_surface_apolar_area": cdr_free["apolar"],
        "cdr_surface_polar_fraction": cdr_polar_fraction,
        "cdr_surface_area_per_residue": surface_ratio(cdr_free["total"], cdr_free["found"]),
        "cdr_surface_buried_area": cdr_buried,
        "cdr_surface_buried_fraction": surface_ratio(cdr_buried, cdr_free["total"]),
        "epitope_surface_residue_count": epi_free["found"],
        "epitope_surface_area": epi_free["total"],
        "epitope_surface_polar_area": epi_free["polar"],
        "epitope_surface_apolar_area": epi_free["apolar"],
        "epitope_surface_polar_fraction": epi_polar_fraction,
        "epitope_surface_area_per_residue": surface_ratio(epi_free["total"], epi_free["found"]),
        "epitope_surface_buried_area": epi_buried,
        "epitope_surface_buried_fraction": surface_ratio(epi_buried, epi_free["total"]),
        "cdr_epitope_surface_area_ratio": surface_ratio(cdr_free["total"], epi_free["total"]),
        "cdr_epitope_buried_area_ratio": surface_ratio(cdr_buried, epi_buried),
        "cdr_epitope_surface_polarity_match": polarity_match,
        "cdr_epitope_surface_burial_balance": burial_balance,
    }


def sasa_features(structure: gemmi.Structure, tmpdir: Path) -> dict[str, float]:
    sasa_h = sasa_total(structure, {"H"}, tmpdir)
    sasa_l = sasa_total(structure, {"L"}, tmpdir)
    sasa_a = sasa_total(structure, {"A"}, tmpdir)
    sasa_hl = sasa_total(structure, {"H", "L"}, tmpdir)
    sasa_ha = sasa_total(structure, {"H", "A"}, tmpdir)
    sasa_la = sasa_total(structure, {"L", "A"}, tmpdir)
    sasa_hla = sasa_total(structure, {"H", "L", "A"}, tmpdir)
    bsa_total = max(0.0, sasa_hl + sasa_a - sasa_hla)
    h_bsa = max(0.0, sasa_h + sasa_a - sasa_ha)
    l_bsa = max(0.0, sasa_l + sasa_a - sasa_la)
    return {
        "sasa_H": sasa_h,
        "sasa_L": sasa_l,
        "sasa_A": sasa_a,
        "sasa_complex": sasa_hla,
        "interface_area": bsa_total / 2.0,
        "bsa": bsa_total,
        "bsa_HA": h_bsa,
        "bsa_LA": l_bsa,
        "vh_vl_area_ratio": h_bsa / l_bsa if l_bsa > 0 else float("nan"),
    }


def density_compatibility(model: gemmi.Model, para: set[tuple[str, int]], epi: set[int]) -> float:
    maps_by_ord: dict[tuple[str, int], gemmi.Residue] = {}
    for chain in ("H", "L", "A"):
        for idx, residue in enumerate(protein_residues(model, chain), 1):
            maps_by_ord[(chain, idx)] = residue

    def ca(residue: gemmi.Residue):
        try:
            atom = residue["CA"]
            return atom[0].pos if atom else None
        except RuntimeError:
            return None

    def local_density(keys: list[tuple[str, int]], same_chain_prefix: set[str]) -> float:
        vals = []
        all_pos = []
        for key, residue in maps_by_ord.items():
            if key[0] in same_chain_prefix:
                pos = ca(residue)
                if pos:
                    all_pos.append(pos)
        for key in keys:
            residue = maps_by_ord.get(key)
            pos = ca(residue) if residue else None
            if not pos:
                continue
            vals.append(sum(1 for other in all_pos if dist2(pos, other) <= 64.0))
        return mean([float(v) for v in vals])

    ab_density = local_density(sorted(para), {"H", "L"})
    ag_density = local_density([("A", idx) for idx in sorted(epi)], {"A"})
    if math.isnan(ab_density) or math.isnan(ag_density) or ab_density + ag_density == 0:
        return float("nan")
    return 1.0 - abs(ab_density - ag_density) / (ab_density + ag_density)


def one_pose_features(row: dict, prediction: Path, tmpdir: Path, contact_cutoff: float) -> dict:
    structure, _block = load_plain_structure(prediction)
    model = structure[0]
    cdr, h3 = cdr_sets(row)
    loops = cdr_loop_sets(row)
    para, epi, contacts, resname_pairs = residue_contact_sets(model, contact_cutoff)
    sasa = sasa_features(structure, tmpdir)
    cdr_contacts = para & cdr
    h3_contacts = para & h3
    n_para = len(para)
    n_contacts = len(contacts)
    base = {
        "case_id": row["case_id"],
        "model_index": model_index(prediction),
        "sample_index": model_index(prediction) + 1,
        "prediction_file": str(prediction),
        "pdb_id": row.get("pdb_id", ""),
        "pilot_bucket": row.get("pilot_bucket", ""),
        "antigen_length": row.get("antigen_length", ""),
        "cdr_h3_len": len(row.get("cdr_h3_seq", "")),
        "predicted_epitope_size": len(epi),
        "predicted_paratope_size": n_para,
        "predicted_contact_size": n_contacts,
        "cdr_contact_fraction_pred": len(cdr_contacts) / n_para if n_para else 0.0,
        "framework_contact_fraction_pred": (n_para - len(cdr_contacts)) / n_para if n_para else 0.0,
        "cdr_h3_interface_contribution": len(h3_contacts) / n_para if n_para else 0.0,
        "interface_compactness": n_contacts / (len(epi) + n_para) if (len(epi) + n_para) else float("nan"),
        "surface_curvature_compatibility_proxy": density_compatibility(model, para, epi),
    }
    base.update({k: fmt(v) for k, v in sasa.items()})
    base.update({k: fmt(v) for k, v in selected_surface_features(structure, model, cdr, epi, tmpdir).items()})
    base.update({k: fmt(v) for k, v in contact_map_fingerprint(contacts, cdr, h3, loops, resname_pairs).items()})
    base.update({k: fmt(v) for k, v in surface_patch_descriptors(model, para, epi, cdr, h3).items()})
    base.update({k: fmt(v) for k, v in atom_features(model, contact_cutoff, sasa["interface_area"]).items()})
    base.update({k: fmt(v) if isinstance(v, float) else v for k, v in base.items()})
    base.update(confidence_features(prediction))
    base["_contacts_for_consensus"] = contacts
    return base


def one_pose_features_task(task: tuple[dict, str, float]) -> dict:
    row, prediction_file, contact_cutoff = task
    prediction = Path(prediction_file)
    try:
        with tempfile.TemporaryDirectory(prefix="abpose_pose_features_") as tmp:
            return one_pose_features(row, prediction, Path(tmp), contact_cutoff)
    except Exception as exc:  # noqa: BLE001
        return {
            "case_id": row["case_id"],
            "model_index": model_index(prediction),
            "sample_index": model_index(prediction) + 1,
            "prediction_file": str(prediction),
            "feature_error": str(exc),
        }


def merge_existing(rows: list[dict], tables: list[Path]) -> None:
    keyed_tables = []
    for path in tables:
        if not path.exists():
            continue
        table = {}
        for r in read_tsv(path):
            table[(r.get("case_id"), r.get("sample_index"))] = r
        keyed_tables.append(table)
    for row in rows:
        key = (row.get("case_id"), str(row.get("sample_index")))
        for table in keyed_tables:
            for k, v in table.get(key, {}).items():
                if k not in row:
                    row[k] = v


def add_consensus(rows: list[dict]) -> None:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["case_id"]].append(row)
    for case_rows in grouped.values():
        support: defaultdict = defaultdict(int)
        for row in case_rows:
            for contact in row.get("_contacts_for_consensus", set()):
                support[contact] += 1
        n_models = len(case_rows)
        for row in case_rows:
            contacts = row.get("_contacts_for_consensus", set())
            if contacts:
                row["pose_to_pose_consensus"] = fmt(sum(support[c] / n_models for c in contacts) / len(contacts))
                row["consensus_contact_count"] = sum(1 for c in contacts if support[c] >= max(2, math.ceil(n_models / 2)))
            else:
                row["pose_to_pose_consensus"] = "nan"
                row["consensus_contact_count"] = 0
            row.pop("_contacts_for_consensus", None)


def extract(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    cases = read_tsv(out_dir / "pilot_24_cases.tsv")
    if args.limit:
        cases = cases[: args.limit]
    rows: list[dict] = []
    tasks = []
    for row in cases:
        pred_dir = out_dir / "boltz_predictions" / row["case_id"]
        for prediction in prediction_files(pred_dir, row["case_id"]):
            tasks.append((row, str(prediction), args.contact_cutoff))

    if args.workers <= 1:
        with tempfile.TemporaryDirectory(prefix="abpose_features_") as tmp:
            tmpdir = Path(tmp)
            done_cases = 0
            for idx, row in enumerate(cases, 1):
                pred_dir = out_dir / "boltz_predictions" / row["case_id"]
                files = prediction_files(pred_dir, row["case_id"])
                for prediction in files:
                    try:
                        rows.append(one_pose_features(row, prediction, tmpdir, args.contact_cutoff))
                    except Exception as exc:  # noqa: BLE001
                        rows.append(
                            {
                                "case_id": row["case_id"],
                                "model_index": model_index(prediction),
                                "sample_index": model_index(prediction) + 1,
                                "prediction_file": str(prediction),
                                "feature_error": str(exc),
                            }
                        )
                done_cases += 1
                if idx % 25 == 0:
                    print(f"processed {done_cases}/{len(cases)} cases", flush=True)
    else:
        workers = min(args.workers, len(tasks)) if tasks else 1
        print(f"extracting {len(tasks)} poses with {workers} worker(s)", flush=True)
        with mp.Pool(processes=workers) as pool:
            for idx, row in enumerate(pool.imap_unordered(one_pose_features_task, tasks, chunksize=1), 1):
                rows.append(row)
                if idx % 50 == 0 or idx == len(tasks):
                    print(f"processed {idx}/{len(tasks)} poses", flush=True)
        rows.sort(key=lambda r: (r.get("case_id", ""), int(r.get("sample_index") or 0)))
    add_consensus(rows)
    merge_existing(
        rows,
        [
            out_dir / "pilot_sample_eval.tsv",
            out_dir / "interface_rmsd_sample.tsv",
            out_dir / "confidence_rmsd_sample.tsv",
            out_dir / "pyrosetta_interface_scores.tsv",
        ],
    )
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    write_tsv(out_dir / args.output, rows, fieldnames)
    print(f"wrote {len(rows)} rows to {out_dir / args.output}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="data/boltz_gold300_300_evobind_hhblits")
    parser.add_argument("--output", default="interface_feature_matrix.tsv")
    parser.add_argument("--contact-cutoff", type=float, default=4.5)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    extract(args)


if __name__ == "__main__":
    main()
