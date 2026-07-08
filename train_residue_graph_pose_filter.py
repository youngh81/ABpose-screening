#!/usr/bin/env python3
"""Train a CDR-epitope residue graph pose filter with minimal hand-built globals."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

try:
    import gemmi
except ImportError:
    gemmi = None

from selected_patch_features import selected_patch_feature_list
from sequence_pose_features import SEQ_POSE_FEATURES
from sequence_pose_features import sequence_pose_feature_dict
from train_pose_reranker import FEATURES as RERANKER_FEATURES
from train_pose_reranker import feature_dict as legacy_feature_dict
from train_structure_pose_filter import STRUCTURE_FEATURES
from train_structure_pose_filter import feature_dict as structure_feature_dict


OUT_DIR = Path("data/boltz_gold300_300_evobind_hhblits/residue_graph_filter")
GOLD_FEATURES = Path("data/boltz_gold300_300_evobind_hhblits/interface_feature_matrix_with_pyrosetta.tsv")
GOLD_CASES = Path("data/boltz_gold300_300_evobind_hhblits/pilot_24_cases.tsv")
TEST_FEATURES = Path("data/test_data/test_structure_features_with_pyrosetta.tsv")
LEGACY_FEATURES = selected_patch_feature_list(RERANKER_FEATURES)
PURE_SEQUENCE_FEATURES = [
    name for name in SEQ_POSE_FEATURES
    if not name.startswith("seq_patch_stability_x_")
]

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {aa: i for i, aa in enumerate(AA_ORDER)}
AA3_TO1 = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
}
AA_PROPS = {
    "A": (0, 1, 0, 0, 0), "C": (0, 1, 0, 0, 0), "D": (-1, 0, 1, 0, 0), "E": (-1, 0, 1, 0, 0),
    "F": (0, 1, 0, 1, 0), "G": (0, 0, 0, 0, 0), "H": (0.5, 0, 1, 1, 0), "I": (0, 1, 0, 0, 0),
    "K": (1, 0, 1, 0, 0), "L": (0, 1, 0, 0, 0), "M": (0, 1, 0, 0, 0), "N": (0, 0, 1, 0, 0),
    "P": (0, 1, 0, 0, 0), "Q": (0, 0, 1, 0, 0), "R": (1, 0, 1, 0, 0), "S": (0, 0, 1, 0, 0),
    "T": (0, 0, 1, 0, 0), "V": (0, 1, 0, 0, 0), "W": (0, 1, 0, 1, 0), "Y": (0, 0, 1, 1, 0),
}
BACKBONE = {"N", "CA", "C", "O", "OXT"}
REGIONS = ["H1", "H2", "H3", "L1", "L2", "L3", "FR", "EPI"]
POSITIVE = set("KRH")
NEGATIVE = set("DE")
CHARGED = POSITIVE | NEGATIVE
HYDROPHOBIC = set("AILMFWYV")
POLAR = set("STNQCY")
AROMATIC = set("FWY")


def read_tsv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def to_float(row: dict, key: str, default: float = 0.0) -> float:
    try:
        val = row.get(key, "")
        if val == "" or val is None:
            return default
        out = float(val)
        return out if math.isfinite(out) else default
    except Exception:
        return default


def clean_seq(seq: str) -> str:
    return "".join(c for c in (seq or "").upper() if c.isalpha())


def seq_ordinals(seq: str, sub: str) -> set[int]:
    seq = clean_seq(seq)
    sub = clean_seq(sub)
    if not seq or not sub:
        return set()
    start = seq.find(sub)
    if start < 0:
        return set()
    return set(range(start + 1, start + len(sub) + 1))


def cdr_regions(meta: dict) -> dict[tuple[str, int], str]:
    out = {}
    specs = [
        ("H", "vh_sequence", "cdr_h1_seq", "H1"),
        ("H", "vh_sequence", "cdr_h2_seq", "H2"),
        ("H", "vh_sequence", "cdr_h3_seq", "H3"),
        ("L", "vl_sequence", "cdr_l1_seq", "L1"),
        ("L", "vl_sequence", "cdr_l2_seq", "L2"),
        ("L", "vl_sequence", "cdr_l3_seq", "L3"),
    ]
    for chain, seq_key, cdr_key, region in specs:
        for idx in seq_ordinals(meta.get(seq_key, ""), meta.get(cdr_key, "")):
            out[(chain, idx)] = region
    return out


def case_metadata(path: Path) -> dict[str, dict]:
    return {row["case_id"]: row for row in read_tsv(path)}


def atom_xyz(atom) -> tuple[float, float, float]:
    return (atom.pos.x, atom.pos.y, atom.pos.z)


def dist2(a, b) -> float:
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2


def dist(a, b) -> float:
    return math.sqrt(dist2(a, b))


def centroid(points: list[tuple[float, float, float]]) -> tuple[float, float, float]:
    if not points:
        return (0.0, 0.0, 0.0)
    n = len(points)
    return (sum(p[0] for p in points) / n, sum(p[1] for p in points) / n, sum(p[2] for p in points) / n)


def residue_atoms(residue) -> list[dict]:
    atoms = []
    for atom in residue:
        elem = atom.element.name.upper()
        if elem == "H":
            continue
        atoms.append({"name": atom.name.strip(), "xyz": atom_xyz(atom), "element": elem})
    return atoms


def parse_structure(path: Path, antigen_chain: str) -> dict[tuple[str, int], dict]:
    if gemmi is None:
        raise RuntimeError("gemmi is required to rebuild graph JSONL files")
    st = gemmi.read_structure(str(path))
    model = st[0]
    out = {}
    for chain in model:
        cname = chain.name
        ordinal = 0
        for residue in chain:
            aa = AA3_TO1.get(residue.name)
            if not aa:
                continue
            ordinal += 1
            atoms = residue_atoms(residue)
            if not atoms:
                continue
            ca = next((a["xyz"] for a in atoms if a["name"] == "CA"), atoms[0]["xyz"])
            sc = [a["xyz"] for a in atoms if a["name"] not in BACKBONE] or [ca]
            out[(cname, ordinal)] = {
                "chain": cname,
                "ordinal": ordinal,
                "aa": aa,
                "atoms": atoms,
                "ca": ca,
                "sc_centroid": centroid(sc),
                "is_antigen": cname == antigen_chain,
            }
    return out


def min_atom_distance(res_a: dict, res_b: dict) -> float:
    best = 999.0
    for a in res_a["atoms"]:
        for b in res_b["atoms"]:
            best = min(best, dist2(a["xyz"], b["xyz"]))
    return math.sqrt(best)


def contacts(resmap: dict, antigen_chain: str, cutoff: float = 4.5) -> tuple[set, set, list[tuple]]:
    cutoff2 = cutoff * cutoff
    ca_prefilter2 = 18.0 * 18.0
    ab_keys = [k for k in resmap if k[0] in {"H", "L"}]
    ag_keys = [k for k in resmap if k[0] == antigen_chain]
    para, epi, pairs = set(), set(), []
    for ak in ab_keys:
        for ek in ag_keys:
            if dist2(resmap[ak]["ca"], resmap[ek]["ca"]) > ca_prefilter2:
                continue
            hit = any(dist2(a["xyz"], b["xyz"]) <= cutoff2 for a in resmap[ak]["atoms"] for b in resmap[ek]["atoms"])
            if hit:
                para.add(ak)
                epi.add(ek)
                pairs.append((ak, ek))
    return para, epi, pairs


def aa_onehot(aa: str) -> list[float]:
    vec = [0.0] * len(AA_ORDER)
    if aa in AA_TO_IDX:
        vec[AA_TO_IDX[aa]] = 1.0
    return vec


def region_onehot(region: str) -> list[float]:
    return [1.0 if region == r else 0.0 for r in REGIONS]


def node_feature(res: dict, center, region: str, contact_degree: int, min_other_dist: float, max_len_norm: float) -> list[float]:
    ca = res["ca"]
    sc = res["sc_centroid"]
    xyz = [(ca[i] - center[i]) / 20.0 for i in range(3)]
    sc_rel = [(sc[i] - ca[i]) / 10.0 for i in range(3)]
    props = list(AA_PROPS.get(res["aa"], (0, 0, 0, 0, 0)))
    chain = [float(res["chain"] == "H"), float(res["chain"] == "L"), float(region == "EPI")]
    numeric = [contact_degree / 8.0, min(min_other_dist, 20.0) / 20.0, res["ordinal"] / max_len_norm]
    return aa_onehot(res["aa"]) + props + chain + region_onehot(region) + xyz + sc_rel + numeric


def edge_feature(ri: dict, rj: dict, region_i: str, region_j: str, min_d: float) -> list[float]:
    ca_d = dist(ri["ca"], rj["ca"])
    sc_d = dist(ri["sc_centroid"], rj["sc_centroid"])
    cross = (region_i == "EPI") != (region_j == "EPI")
    same_chain = ri["chain"] == rj["chain"]
    seq_sep = abs(ri["ordinal"] - rj["ordinal"]) if same_chain else 999
    return [
        min(ca_d, 30.0) / 30.0,
        min(sc_d, 30.0) / 30.0,
        min(min_d, 20.0) / 20.0,
        float(cross),
        float(same_chain),
        float(same_chain and seq_sep == 1),
        float(same_chain and seq_sep <= 4),
        float(min_d <= 4.5),
        float(ca_d <= 8.0),
    ]


def aa_pairing_feature(aa_i: str, aa_j: str) -> list[float]:
    charge_comp = (aa_i in POSITIVE and aa_j in NEGATIVE) or (aa_i in NEGATIVE and aa_j in POSITIVE)
    charge_rep = (aa_i in POSITIVE and aa_j in POSITIVE) or (aa_i in NEGATIVE and aa_j in NEGATIVE)
    hyd_match = aa_i in HYDROPHOBIC and aa_j in HYDROPHOBIC
    aromatic_match = aa_i in AROMATIC and aa_j in AROMATIC
    polar_match = (aa_i in POLAR and aa_j in POLAR) or charge_comp
    hyd_polar_mismatch = (
        aa_i in HYDROPHOBIC and aa_j in (POLAR | CHARGED)
    ) or (
        aa_j in HYDROPHOBIC and aa_i in (POLAR | CHARGED)
    )
    same_aa = aa_i == aa_j
    gly_pro_pair = aa_i in {"G", "P"} or aa_j in {"G", "P"}
    return [
        float(charge_comp),
        float(charge_rep),
        float(hyd_match),
        float(aromatic_match),
        float(polar_match),
        float(hyd_polar_mismatch),
        float(same_aa),
        float(gly_pro_pair),
    ]


def contact_map_tensor(cdr_patch: list, epi_patch: list, resmap: dict, pair_min: dict, max_size: int = 32, include_pairing: bool = True) -> list:
    cdr_keys = cdr_patch[:max_size]
    epi_keys = epi_patch[:max_size]
    channels = 11 if include_pairing else 3
    grid = [[[0.0 for _ in range(max_size)] for _ in range(max_size)] for _ in range(channels)]
    for i, ck in enumerate(cdr_keys):
        for j, ek in enumerate(epi_keys):
            cr = resmap[ck]
            er = resmap[ek]
            min_d = pair_min.get((ck, ek), min_atom_distance(cr, er))
            ca_d = dist(cr["ca"], er["ca"])
            aa_pair = aa_pairing_feature(cr["aa"], er["aa"])
            grid[0][i][j] = float(min_d <= 4.5)
            grid[1][i][j] = max(0.0, 1.0 - min(min_d, 12.0) / 12.0)
            grid[2][i][j] = max(0.0, 1.0 - min(ca_d, 20.0) / 20.0)
            if include_pairing:
                for k, val in enumerate(aa_pair):
                    grid[3 + k][i][j] = val
    return grid


def extract_graph(
    row: dict,
    meta: dict,
    is_test: bool = False,
    max_nodes_each: int = 64,
    use_legacy_features: bool = False,
    use_structure_features: bool = False,
    use_sequence_features: bool = False,
    use_pairing_edges: bool = False,
    use_contactmap: bool = False,
    use_pairing_contactmap: bool = False,
) -> dict | None:
    path = Path(row.get("prediction_file", ""))
    if not path.exists():
        return None
    antigen_chain = row.get("antigen_chain") or ("T" if is_test else "A")
    if not is_test:
        antigen_chain = "A"
    resmap = parse_structure(path, antigen_chain)
    para, epi, pairs = contacts(resmap, antigen_chain)
    cdr = cdr_regions(meta)
    cdr_patch = sorted([k for k in para if k in cdr]) or sorted(para)
    epi_patch = sorted({ek for ak, ek in pairs if ak in set(cdr_patch)}) or sorted(epi)
    if not cdr_patch or not epi_patch:
        return None

    degree = {k: 0 for k in cdr_patch + epi_patch}
    other_dist = {k: 999.0 for k in cdr_patch + epi_patch}
    pair_min = {}
    for ak, ek in pairs:
        d = min_atom_distance(resmap[ak], resmap[ek])
        pair_min[(ak, ek)] = d
        pair_min[(ek, ak)] = d
        if ak in degree:
            degree[ak] += 1
            other_dist[ak] = min(other_dist[ak], d)
        if ek in degree:
            degree[ek] += 1
            other_dist[ek] = min(other_dist[ek], d)

    cdr_patch = sorted(cdr_patch, key=lambda k: (-degree.get(k, 0), other_dist.get(k, 999), k))[:max_nodes_each]
    epi_patch = sorted(epi_patch, key=lambda k: (-degree.get(k, 0), other_dist.get(k, 999), k))[:max_nodes_each]
    keys = cdr_patch + epi_patch
    regions = [cdr.get(k, "FR") for k in cdr_patch] + ["EPI"] * len(epi_patch)
    center = centroid([resmap[k]["ca"] for k in keys])
    max_ab = max([k[1] for k in resmap if k[0] in {"H", "L"}] or [130])
    max_ag = max([k[1] for k in resmap if k[0] == antigen_chain] or [300])
    nodes = [
        node_feature(resmap[k], center, reg, degree.get(k, 0), other_dist.get(k, 999), max_ag if reg == "EPI" else max_ab)
        for k, reg in zip(keys, regions)
    ]

    src, dst, eattr = [], [], []
    n_cross_contacts = 0
    for i, ki in enumerate(keys):
        for j, kj in enumerate(keys):
            if i == j:
                continue
            ri, rj = resmap[ki], resmap[kj]
            ca_d = dist(ri["ca"], rj["ca"])
            same_chain = ri["chain"] == rj["chain"]
            cross = (regions[i] == "EPI") != (regions[j] == "EPI")
            if same_chain and abs(ri["ordinal"] - rj["ordinal"]) <= 3:
                min_d = min_atom_distance(ri, rj)
            elif cross and ca_d <= 16.0:
                min_d = pair_min.get((ki, kj), min_atom_distance(ri, rj))
            elif ca_d <= 10.0:
                min_d = min_atom_distance(ri, rj)
            else:
                continue
            src.append(i)
            dst.append(j)
            feat = edge_feature(ri, rj, regions[i], regions[j], min_d)
            if (use_pairing_contactmap or use_pairing_edges) and cross:
                feat += aa_pairing_feature(ri["aa"], rj["aa"])
            elif use_pairing_contactmap or use_pairing_edges:
                feat += [0.0] * 8
            eattr.append(feat)
            n_cross_contacts += int(cross and min_d <= 4.5)
    if not src:
        return None

    n_cdr = len(cdr_patch)
    n_epi = len(epi_patch)
    graph_globals = [
        n_cdr / 64.0,
        n_epi / 64.0,
        len(src) / max(1.0, len(keys) * 12.0),
        n_cross_contacts / max(1.0, n_cdr * n_epi * 2.0),
        sum(degree.get(k, 0) for k in cdr_patch) / max(1.0, n_cdr * 8.0),
        sum(degree.get(k, 0) for k in epi_patch) / max(1.0, n_epi * 8.0),
        sum(1 for r in regions if r == "H3") / max(1.0, n_cdr),
        min([other_dist.get(k, 999.0) for k in keys] or [20.0]) / 20.0,
    ]
    if use_legacy_features:
        legacy = legacy_feature_dict(row)
        graph_globals.extend(float(legacy.get(name, 0.0)) for name in LEGACY_FEATURES)
    if use_structure_features:
        struct = structure_feature_dict(row)
        graph_globals.extend(float(struct.get(name, 0.0)) for name in STRUCTURE_FEATURES)
    if use_sequence_features:
        seq_row = dict(meta)
        seq_row.update(row)
        seq_row["seq_patch_cdr_sequence"] = "".join(resmap[k]["aa"] for k in cdr_patch)
        seq_row["seq_patch_epitope_sequence"] = "".join(resmap[k]["aa"] for k in epi_patch)
        seq_feats = sequence_pose_feature_dict(seq_row)
        graph_globals.extend(float(seq_feats.get(name, 0.0)) for name in PURE_SEQUENCE_FEATURES)
    return {
        "case_id": row.get("case_id", ""),
        "sample_id": row.get("sample_id", row.get("model_index", "")),
        "sample_index": row.get("sample_index", row.get("model_index", "")),
        "prediction_file": str(path),
        "cdr_patch_sequence": "".join(resmap[k]["aa"] for k in cdr_patch),
        "epitope_patch_sequence": "".join(resmap[k]["aa"] for k in epi_patch),
        "nodes": nodes,
        "edge_index": [src, dst],
        "edge_attr": eattr,
        "contact_map": contact_map_tensor(cdr_patch, epi_patch, resmap, pair_min, include_pairing=use_pairing_contactmap) if (use_contactmap or use_pairing_contactmap) else [],
        "global": graph_globals,
        "node_count": len(nodes),
        "edge_count": len(src),
        "native_interface_ca_rmsd": to_float(row, "native_interface_ca_rmsd", 999.0),
        "dockq_like": to_float(row, "dockq_like", 0.0),
        "usable_label": int(to_float(row, "native_interface_ca_rmsd", 999.0) <= 4.0 and to_float(row, "dockq_like") >= 0.49),
        "strict_label": int(to_float(row, "native_interface_ca_rmsd", 999.0) <= 2.0 and to_float(row, "dockq_like") >= 0.80),
    }


def build_dataset(
    feature_tsv: Path,
    cases_tsv: Path,
    out_jsonl: Path,
    is_test: bool = False,
    use_legacy_features: bool = False,
    use_structure_features: bool = False,
    use_sequence_features: bool = False,
    use_pairing_edges: bool = False,
    use_contactmap: bool = False,
    use_pairing_contactmap: bool = False,
) -> None:
    rows = read_tsv(feature_tsv)
    meta_by_case = case_metadata(cases_tsv) if cases_tsv.exists() else {}
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    with out_jsonl.open("w", encoding="utf-8") as handle:
        for idx, row in enumerate(rows, 1):
            meta = dict(row)
            meta.update(meta_by_case.get(row.get("case_id", ""), {}))
            ex = extract_graph(
                row,
                meta,
                is_test=is_test,
                use_legacy_features=use_legacy_features,
                use_structure_features=use_structure_features,
                use_sequence_features=use_sequence_features,
                use_pairing_edges=use_pairing_edges,
                use_contactmap=use_contactmap,
                use_pairing_contactmap=use_pairing_contactmap,
            )
            if ex:
                handle.write(json.dumps(ex) + "\n")
                kept += 1
            if idx % 100 == 0:
                print(f"extracted {idx}/{len(rows)} kept={kept}", flush=True)
    print(f"wrote {kept} examples to {out_jsonl}")


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


class GraphDataset(Dataset):
    def __init__(self, rows: list[dict], global_center=None, global_scale=None):
        self.rows = rows
        if global_center is None:
            n = len(rows[0]["global"])
            vals = [[float(r["global"][i]) for r in rows] for i in range(n)]
            self.global_center = [sum(v) / len(v) for v in vals]
            self.global_scale = []
            for v, c in zip(vals, self.global_center):
                var = sum((x - c) ** 2 for x in v) / len(v)
                self.global_scale.append(math.sqrt(var) or 1.0)
        else:
            self.global_center = global_center
            self.global_scale = global_scale

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        glob = [(float(x) - c) / s for x, c, s in zip(r["global"], self.global_center, self.global_scale)]
        return {
            "case_id": r["case_id"],
            "sample_id": r["sample_id"],
            "sample_index": r["sample_index"],
            "x": torch.tensor(r["nodes"], dtype=torch.float32),
            "edge_index": torch.tensor(r["edge_index"], dtype=torch.long),
            "edge_attr": torch.tensor(r["edge_attr"], dtype=torch.float32),
            "contact_map": torch.tensor(r.get("contact_map", []), dtype=torch.float32),
            "global": torch.tensor(glob, dtype=torch.float32),
            "y": torch.tensor([r["usable_label"], r["strict_label"]], dtype=torch.float32),
            "rmsd": float(r["native_interface_ca_rmsd"]),
            "dockq": float(r["dockq_like"]),
            "node_count": int(r["node_count"]),
            "edge_count": int(r["edge_count"]),
        }


def collate_graphs(batch):
    xs, eis, eas, graph_ids = [], [], [], []
    offset = 0
    for gi, item in enumerate(batch):
        n = item["x"].shape[0]
        xs.append(item["x"])
        eis.append(item["edge_index"] + offset)
        eas.append(item["edge_attr"])
        graph_ids.append(torch.full((n,), gi, dtype=torch.long))
        offset += n
    cmaps = [x["contact_map"] for x in batch]
    cmap = torch.stack(cmaps) if cmaps and cmaps[0].numel() else torch.empty(len(batch), 0, 0, 0)
    return {
        "x": torch.cat(xs, dim=0),
        "edge_index": torch.cat(eis, dim=1),
        "edge_attr": torch.cat(eas, dim=0),
        "contact_map": cmap,
        "batch": torch.cat(graph_ids, dim=0),
        "global": torch.stack([x["global"] for x in batch]),
        "y": torch.stack([x["y"] for x in batch]),
        "meta": batch,
    }


class GraphConvBlock(nn.Module):
    def __init__(self, hidden: int, edge_dim: int, dropout: float):
        super().__init__()
        self.msg = nn.Sequential(nn.Linear(hidden * 2 + edge_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.upd = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, hidden))
        self.norm = nn.LayerNorm(hidden)

    def forward(self, h, edge_index, edge_attr):
        src, dst = edge_index
        m = self.msg(torch.cat([h[src], h[dst], edge_attr], dim=-1))
        agg = torch.zeros_like(h)
        agg.index_add_(0, dst, m)
        deg = torch.zeros(h.shape[0], 1, device=h.device)
        deg.index_add_(0, dst, torch.ones(m.shape[0], 1, device=h.device))
        agg = agg / deg.clamp_min(1.0)
        return self.norm(h + self.upd(torch.cat([h, agg], dim=-1)))


class ResidueGraphPoseFilter(nn.Module):
    def __init__(self, node_dim: int, edge_dim: int, global_dim: int, hidden: int = 128, layers: int = 4, dropout: float = 0.15, cmap_channels: int = 0):
        super().__init__()
        self.cmap_channels = cmap_channels
        self.node_proj = nn.Sequential(nn.Linear(node_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.blocks = nn.ModuleList([GraphConvBlock(hidden, edge_dim, dropout) for _ in range(layers)])
        self.global_proj = nn.Sequential(nn.Linear(global_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout))
        if cmap_channels:
            self.cmap_proj = nn.Sequential(
                nn.Conv2d(cmap_channels, 16, 3, padding=1),
                nn.GELU(),
                nn.Conv2d(16, 24, 3, padding=1),
                nn.GELU(),
                nn.AdaptiveAvgPool2d((4, 4)),
                nn.Flatten(),
                nn.Linear(24 * 4 * 4, hidden),
                nn.LayerNorm(hidden),
                nn.GELU(),
                nn.Dropout(dropout),
            )
        else:
            self.cmap_proj = None
        head_in = hidden * (4 if cmap_channels else 3)
        self.head = nn.Sequential(
            nn.Linear(head_in, hidden * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, 2),
        )

    def forward(self, x, edge_index, edge_attr, batch, glob, contact_map=None):
        h = self.node_proj(x)
        for block in self.blocks:
            h = block(h, edge_index, edge_attr)
        n_graphs = glob.shape[0]
        mean = torch.zeros(n_graphs, h.shape[1], device=h.device)
        mean.index_add_(0, batch, h)
        counts = torch.bincount(batch, minlength=n_graphs).float().unsqueeze(-1).to(h.device).clamp_min(1.0)
        mean = mean / counts
        max_pool = torch.full_like(mean, -1e9)
        max_pool.scatter_reduce_(0, batch.unsqueeze(-1).expand_as(h), h, reduce="amax", include_self=True)
        gp = self.global_proj(glob)
        chunks = [mean, max_pool, gp]
        if self.cmap_proj is not None and contact_map is not None and contact_map.numel():
            chunks.append(self.cmap_proj(contact_map))
        return self.head(torch.cat(chunks, dim=-1))


def make_folds(case_ids: list[str], n_folds: int = 5) -> list[list[str]]:
    ids = sorted(set(case_ids))
    rng = random.Random(17)
    rng.shuffle(ids)
    return [ids[i::n_folds] for i in range(n_folds)]


def roc_auc(labels: list[int], scores: list[float]) -> float:
    pairs = sorted(zip(scores, labels), key=lambda x: x[0])
    pos, neg = sum(labels), len(labels) - sum(labels)
    if not pos or not neg:
        return float("nan")
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i + 1
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg = (i + 1 + j) / 2
        rank_sum += avg * sum(y for _s, y in pairs[i:j])
        i = j
    return (rank_sum - pos * (pos + 1) / 2) / (pos * neg)


def pr_auc(labels: list[int], scores: list[float]) -> float:
    pairs = sorted(zip(scores, labels), key=lambda x: x[0], reverse=True)
    pos = sum(labels)
    if not pos:
        return float("nan")
    tp = fp = 0
    prev_recall = 0.0
    area = 0.0
    for _s, y in pairs:
        tp += int(y)
        fp += int(not y)
        recall = tp / pos
        precision = tp / (tp + fp)
        area += (recall - prev_recall) * precision
        prev_recall = recall
    return area


def threshold_metrics(labels: list[int], scores: list[float], th: float) -> dict:
    tp = fp = tn = fn = 0
    for y, s in zip(labels, scores):
        pred = s >= th
        if pred and y:
            tp += 1
        elif pred:
            fp += 1
        elif y:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    return {"threshold": th, "precision": precision, "recall": recall, "f1": f1, "specificity": specificity, "tp": tp, "fp": fp, "tn": tn, "fn": fn}


def best_threshold(labels: list[int], scores: list[float]) -> float:
    best = (-1.0, 0.5)
    for th in sorted(set(scores)):
        m = threshold_metrics(labels, scores, th)
        if m["f1"] > best[0]:
            best = (m["f1"], th)
    return best[1]


def summarize_predictions(rows: list[dict], thresholds: dict | None = None) -> tuple[dict, dict]:
    out, th_out = {}, {}
    for target, score_key, label_key in [("usable_pose", "usable_score", "usable_label"), ("strict_pose", "strict_score", "strict_label")]:
        labels = [r[label_key] for r in rows]
        scores = [r[score_key] for r in rows]
        th = thresholds[target] if thresholds and target in thresholds else best_threshold(labels, scores)
        m = threshold_metrics(labels, scores, th)
        m["roc_auc"] = roc_auc(labels, scores)
        m["pr_auc"] = pr_auc(labels, scores)
        m["positive_rate"] = sum(labels) / len(labels)
        out[target] = m
        th_out[target] = th
    return out, th_out


def predict_scores(model, loader, device):
    model.eval()
    rows = []
    with torch.no_grad():
        for batch in loader:
            logits = model(
                batch["x"].to(device),
                batch["edge_index"].to(device),
                batch["edge_attr"].to(device),
                batch["batch"].to(device),
                batch["global"].to(device),
                batch["contact_map"].to(device),
            )
            probs = torch.sigmoid(logits).cpu()
            for item, prob in zip(batch["meta"], probs):
                rows.append({
                    "case_id": item["case_id"],
                    "sample_id": item["sample_id"],
                    "sample_index": item["sample_index"],
                    "usable_score": float(prob[0]),
                    "strict_score": float(prob[1]),
                    "usable_label": int(item["y"][0].item()),
                    "strict_label": int(item["y"][1].item()),
                    "native_interface_ca_rmsd": item["rmsd"],
                    "dockq_like": item["dockq"],
                    "node_count": item["node_count"],
                    "edge_count": item["edge_count"],
                })
    return rows


def train_one(train_rows, val_rows, device, epochs: int, batch_size: int, hidden: int, layers: int, out_model: Path | None = None):
    train_ds = GraphDataset(train_rows)
    val_ds = GraphDataset(val_rows, train_ds.global_center, train_ds.global_scale)
    node_dim = len(train_rows[0]["nodes"][0])
    edge_dim = len(train_rows[0]["edge_attr"][0])
    global_dim = len(train_rows[0]["global"])
    cmap_channels = len(train_rows[0].get("contact_map", []))
    model = ResidueGraphPoseFilter(node_dim, edge_dim, global_dim, hidden=hidden, layers=layers, cmap_channels=cmap_channels).to(device)
    labels = torch.tensor([[r["usable_label"], r["strict_label"]] for r in train_rows], dtype=torch.float32)
    pos = labels.sum(dim=0).clamp_min(1)
    neg = labels.shape[0] - pos
    criterion = nn.BCEWithLogitsLoss(pos_weight=(neg / pos).to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_graphs)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_graphs)
    best_state, best_loss, patience = None, 1e9, 0
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            opt.zero_grad(set_to_none=True)
            logits = model(
                batch["x"].to(device),
                batch["edge_index"].to(device),
                batch["edge_attr"].to(device),
                batch["batch"].to(device),
                batch["global"].to(device),
                batch["contact_map"].to(device),
            )
            loss = criterion(logits, batch["y"].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if epoch % 5 == 0 or epoch == epochs:
            model.eval()
            vloss = 0.0
            with torch.no_grad():
                for batch in val_loader:
                    logits = model(
                        batch["x"].to(device),
                        batch["edge_index"].to(device),
                        batch["edge_attr"].to(device),
                        batch["batch"].to(device),
                        batch["global"].to(device),
                        batch["contact_map"].to(device),
                    )
                    vloss += float(criterion(logits, batch["y"].to(device)).item()) * batch["y"].shape[0]
            vloss /= max(1, len(val_ds))
            if vloss < best_loss:
                best_loss = vloss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                patience = 0
            else:
                patience += 1
            if patience >= 8:
                break
    if best_state:
        model.load_state_dict(best_state)
    if out_model:
        torch.save({
            "state_dict": model.state_dict(),
            "node_dim": node_dim,
            "edge_dim": edge_dim,
            "global_dim": global_dim,
            "cmap_channels": cmap_channels,
            "global_center": train_ds.global_center,
            "global_scale": train_ds.global_scale,
        }, out_model)
    return model, train_ds.global_center, train_ds.global_scale


def run_cv(data_jsonl: Path, outdir: Path, epochs: int, batch_size: int, hidden: int, layers: int, device: str) -> dict:
    rows = load_jsonl(data_jsonl)
    folds = make_folds([r["case_id"] for r in rows])
    all_pred, fold_metrics = [], []
    dev = torch.device(device)
    for i, fold_cases in enumerate(folds, 1):
        val_set = set(fold_cases)
        train_rows = [r for r in rows if r["case_id"] not in val_set]
        val_rows = [r for r in rows if r["case_id"] in val_set]
        print(f"fold {i}: train={len(train_rows)} val={len(val_rows)}", flush=True)
        model, center, scale = train_one(train_rows, val_rows, dev, epochs, batch_size, hidden, layers)
        preds = predict_scores(model, DataLoader(GraphDataset(val_rows, center, scale), batch_size=batch_size, shuffle=False, collate_fn=collate_graphs), dev)
        all_pred.extend([{**p, "fold": i} for p in preds])
        metrics, _ = summarize_predictions(preds)
        fold_metrics.append({"fold": i, "metrics": metrics})
    overall, thresholds = summarize_predictions(all_pred)
    fields = ["fold", "case_id", "sample_id", "sample_index", "usable_score", "strict_score", "usable_label", "strict_label", "native_interface_ca_rmsd", "dockq_like", "node_count", "edge_count"]
    write_tsv(outdir / "residue_graph_cv_predictions.tsv", all_pred, fields)
    summary = {"folds": fold_metrics, "overall": overall, "cv_thresholds": thresholds}
    (outdir / "residue_graph_cv_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def train_final_and_apply(data_jsonl: Path, test_jsonl: Path, outdir: Path, thresholds: dict, epochs: int, batch_size: int, hidden: int, layers: int, device: str) -> None:
    rows = load_jsonl(data_jsonl)
    rng = random.Random(29)
    cases = sorted({r["case_id"] for r in rows})
    rng.shuffle(cases)
    val_cases = set(cases[: max(20, len(cases) // 10)])
    train_rows = [r for r in rows if r["case_id"] not in val_cases]
    val_rows = [r for r in rows if r["case_id"] in val_cases]
    model, center, scale = train_one(train_rows, val_rows, torch.device(device), epochs, batch_size, hidden, layers, outdir / "residue_graph_model.pt")
    preds = predict_scores(model, DataLoader(GraphDataset(load_jsonl(test_jsonl), center, scale), batch_size=batch_size, shuffle=False, collate_fn=collate_graphs), torch.device(device))
    for p in preds:
        p["usable_threshold"] = thresholds["usable_pose"]
        p["strict_threshold"] = thresholds["strict_pose"]
        p["usable_pass"] = int(p["usable_score"] >= thresholds["usable_pose"])
        p["strict_pass"] = int(p["strict_score"] >= thresholds["strict_pose"])
    fields = ["case_id", "sample_id", "sample_index", "usable_score", "strict_score", "usable_threshold", "strict_threshold", "usable_pass", "strict_pass", "usable_label", "strict_label", "native_interface_ca_rmsd", "dockq_like", "node_count", "edge_count"]
    write_tsv(outdir / "residue_graph_test_predictions.tsv", preds, fields)
    n = len(preds)
    summary = {
        "n": n,
        "usable_pass": sum(p["usable_pass"] for p in preds),
        "strict_pass": sum(p["strict_pass"] for p in preds),
        "usable_reject": n - sum(p["usable_pass"] for p in preds),
        "strict_reject": n - sum(p["strict_pass"] for p in preds),
        "usable_reject_rate": (n - sum(p["usable_pass"] for p in preds)) / n if n else 0,
        "strict_reject_rate": (n - sum(p["strict_pass"] for p in preds)) / n if n else 0,
        "note": "All test_data examples are experimental non-binders; pass counts are false positives.",
    }
    (outdir / "residue_graph_test_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def write_specificity_sweep(cv_pred: Path, test_pred: Path, out_tsv: Path) -> None:
    cv_rows = read_tsv(cv_pred)
    test_rows = read_tsv(test_pred)
    out = []
    for target, score_key, label_key in [("usable", "usable_score", "usable_label"), ("strict", "strict_score", "strict_label")]:
        labels = [int(float(r[label_key])) for r in cv_rows]
        scores = [float(r[score_key]) for r in cv_rows]
        for min_spec in [0.8, 0.85, 0.9, 0.95]:
            best = None
            for th in sorted(set(scores)):
                m = threshold_metrics(labels, scores, th)
                if m["specificity"] >= min_spec and (best is None or m["f1"] > best["f1"]):
                    best = m
            if not best:
                continue
            test_pass = sum(float(r[score_key]) >= best["threshold"] for r in test_rows)
            out.append({**{"target": target, "min_cv_specificity": min_spec}, **best, "test_nonbinder_pass": test_pass, "test_nonbinder_reject": len(test_rows) - test_pass, "test_nonbinder_reject_rate": (len(test_rows) - test_pass) / len(test_rows)})
    fields = ["target", "min_cv_specificity", "threshold", "precision", "recall", "specificity", "f1", "tp", "fp", "tn", "fn", "test_nonbinder_pass", "test_nonbinder_reject", "test_nonbinder_reject_rate"]
    write_tsv(out_tsv, out, fields)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=Path, default=OUT_DIR)
    parser.add_argument("--gold-features", type=Path, default=GOLD_FEATURES)
    parser.add_argument("--gold-cases", type=Path, default=GOLD_CASES)
    parser.add_argument("--test-features", type=Path, default=TEST_FEATURES)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--legacy-features", action="store_true")
    parser.add_argument("--structure-features", action="store_true")
    parser.add_argument("--sequence-features", action="store_true")
    parser.add_argument("--pairing-edges", action="store_true")
    parser.add_argument("--contactmap", action="store_true")
    parser.add_argument("--pairing-contactmap", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    gold_jsonl = args.outdir / "gold_residue_graphs.jsonl"
    test_jsonl = args.outdir / "test_residue_graphs.jsonl"
    if args.rebuild or not gold_jsonl.exists():
        build_dataset(
            args.gold_features,
            args.gold_cases,
            gold_jsonl,
            is_test=False,
            use_legacy_features=args.legacy_features,
            use_structure_features=args.structure_features,
            use_sequence_features=args.sequence_features,
            use_pairing_edges=args.pairing_edges,
            use_contactmap=args.contactmap,
            use_pairing_contactmap=args.pairing_contactmap,
        )
    if args.test_features.exists() and (args.rebuild or not test_jsonl.exists()):
        build_dataset(
            args.test_features,
            args.gold_cases,
            test_jsonl,
            is_test=True,
            use_legacy_features=args.legacy_features,
            use_structure_features=args.structure_features,
            use_sequence_features=args.sequence_features,
            use_pairing_edges=args.pairing_edges,
            use_contactmap=args.contactmap,
            use_pairing_contactmap=args.pairing_contactmap,
        )
    summary = run_cv(gold_jsonl, args.outdir, args.epochs, args.batch_size, args.hidden, args.layers, args.device)
    if test_jsonl.exists():
        train_final_and_apply(gold_jsonl, test_jsonl, args.outdir, summary["cv_thresholds"], args.epochs, args.batch_size, args.hidden, args.layers, args.device)
        write_specificity_sweep(args.outdir / "residue_graph_cv_predictions.tsv", args.outdir / "residue_graph_test_predictions.tsv", args.outdir / "threshold_specificity_sweep.tsv")
    print(args.outdir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
