#!/usr/bin/env python3
"""Filter local SAbDab2 mmCIF files for Fab-protein antigen complexes."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import shutil
import sys
import tempfile
import time
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import freesasa
import gemmi


SABDAB_API = "https://sabdab.opig.stats.ox.ac.uk/api"
AA3 = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "SEC", "PYL",
}
AA3_TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "SEC": "U", "PYL": "O",
}
CDR_RANGES = {
    "H1": (27, 38),
    "H2": (56, 65),
    "H3": (105, 117),
    "L1": (27, 38),
    "L2": (56, 65),
    "L3": (105, 117),
}


@dataclass(frozen=True)
class AtomRecord:
    chain: str
    resseq: str
    resname: str
    atom: str
    x: float
    y: float
    z: float


def fetch_json(url: str, retries: int = 4) -> dict:
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                return json.loads(response.read().decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            if attempt < retries:
                time.sleep(2 * attempt)
    raise RuntimeError(f"failed to fetch {url}: {last_error}") from last_error


def compact_pdb_id(sabdab_pdb_id: str) -> str:
    if sabdab_pdb_id.startswith("pdb_0000"):
        return sabdab_pdb_id[8:].upper()
    if sabdab_pdb_id.startswith("pdb_"):
        return sabdab_pdb_id[4:].upper()
    return sabdab_pdb_id.upper()


def cache_antibody_instances(cache_path: Path, page_size: int = 500) -> list[dict]:
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    instances: list[dict] = []
    offset = 0
    total = None
    while total is None or offset < total:
        data = fetch_json(f"{SABDAB_API}/antibody-instances?limit={page_size}&offset={offset}")
        total = int(data["total"])
        instances.extend(data["results"])
        offset += page_size
        print(f"Fetched antibody instances: {len(instances)}/{total}", flush=True)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(instances), encoding="utf-8")
    return instances


def load_structure(cif_gz: Path) -> tuple[gemmi.Structure, gemmi.cif.Block]:
    with gzip.open(cif_gz, "rb") as handle:
        doc = gemmi.cif.read_string(handle.read().decode("utf-8"))
    block = doc.sole_block()
    return gemmi.make_structure_from_block(block), block


def xray_resolution(block: gemmi.cif.Block) -> float | None:
    methods = [m.upper() for m in block.find_values("_exptl.method")]
    if not any("X-RAY" in m for m in methods):
        return None
    for tag in ("_refine.ls_d_res_high", "_em_3d_reconstruction.resolution"):
        value = block.find_value(tag)
        if value and value not in {".", "?"}:
            try:
                return float(value)
            except ValueError:
                pass
    return None


def segment_chain(instance: dict, side: str) -> str | None:
    key = "heavy_like_segment" if side == "H" else "light_like_segment"
    segment = instance.get(key) or {}
    return segment.get("sabdab_auth_asym_id")


def segment_sequence(instance: dict, side: str) -> str:
    key = "heavy_like_segment" if side == "H" else "light_like_segment"
    return (instance.get(key) or {}).get("sequence") or ""


def antigen_info(binding: dict) -> dict:
    antigen_id = binding.get("antigen_instance_id") or ""
    chain = antigen_id.rsplit("-", 1)[-1] if "-" in antigen_id else None
    return {
        "chain": chain,
        "entity_type": None,
        "sequence": "",
        "name": "",
        "id": antigen_id,
    }


def seqid_key(residue: gemmi.Residue) -> str:
    ins = residue.seqid.icode.strip()
    return f"{residue.seqid.num}{ins}"


def is_heavy_atom(atom: gemmi.Atom) -> bool:
    return atom.element.name != "H" and atom.pos.x == atom.pos.x


def collect_atoms(model: gemmi.Model, chains: set[str]) -> list[AtomRecord]:
    atoms: list[AtomRecord] = []
    for chain in model:
        if chain.name not in chains:
            continue
        for residue in chain:
            if residue.name not in AA3:
                continue
            rk = seqid_key(residue)
            for atom in residue:
                if is_heavy_atom(atom):
                    atoms.append(AtomRecord(chain.name, rk, residue.name, atom.name.strip(), atom.pos.x, atom.pos.y, atom.pos.z))
    return atoms


def protein_residues(model: gemmi.Model, chain_name: str) -> list[gemmi.Residue]:
    residues = []
    for chain in model:
        if chain.name != chain_name:
            continue
        for residue in chain:
            if residue.name in AA3 and any(is_heavy_atom(atom) for atom in residue):
                residues.append(residue)
    return residues


def residue_keys(atoms: list[AtomRecord]) -> set[tuple[str, str]]:
    return {(a.chain, a.resseq) for a in atoms}


def contact_pairs(ab_atoms: list[AtomRecord], ag_atoms: list[AtomRecord], cutoff: float) -> set[tuple[int, int]]:
    cell = defaultdict(list)
    inv = 1.0 / cutoff
    for j, atom in enumerate(ag_atoms):
        key = (math.floor(atom.x * inv), math.floor(atom.y * inv), math.floor(atom.z * inv))
        cell[key].append(j)

    pairs: set[tuple[int, int]] = set()
    cutoff2 = cutoff * cutoff
    for i, atom in enumerate(ab_atoms):
        bx, by, bz = math.floor(atom.x * inv), math.floor(atom.y * inv), math.floor(atom.z * inv)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for j in cell.get((bx + dx, by + dy, bz + dz), []):
                        other = ag_atoms[j]
                        d2 = (atom.x - other.x) ** 2 + (atom.y - other.y) ** 2 + (atom.z - other.z) ** 2
                        if d2 <= cutoff2:
                            pairs.add((i, j))
    return pairs


def numbering_positions(instance: dict, side: str, model: gemmi.Model) -> dict[tuple[str, str], tuple[int, str]]:
    key = "heavy_like_segment" if side == "H" else "light_like_segment"
    segment = instance.get(key) or {}
    chain = segment.get("sabdab_auth_asym_id")
    chain_residues = protein_residues(model, chain) if chain else []
    numbering = segment.get("numbering") or []
    positions: dict[tuple[str, str], tuple[int, str]] = {}
    if not chain or not chain_residues:
        return positions
    residue_index = 0

    for item in numbering:
        try:
            (num, insertion), aa = item
        except ValueError:
            continue
        if aa == "-":
            continue
        if residue_index >= len(chain_residues):
            break
        residue = chain_residues[residue_index]
        residue_index += 1
        positions[(chain, seqid_key(residue))] = (int(num), insertion.strip())
    return positions


def cdr_residue_set(instance: dict, model: gemmi.Model) -> set[tuple[str, str]]:
    residues = set()
    for side in ("H", "L"):
        positions = numbering_positions(instance, side, model)
        ranges = [r for name, r in CDR_RANGES.items() if name.startswith(side)]
        for residue_key, (num, _insertion) in positions.items():
            if any(start <= num <= end for start, end in ranges):
                residues.add(residue_key)
    return residues


def h3_residue_set(instance: dict, model: gemmi.Model) -> set[tuple[str, str]]:
    residues = set()
    positions = numbering_positions(instance, "H", model)
    for residue_key, (num, _insertion) in positions.items():
        if CDR_RANGES["H3"][0] <= num <= CDR_RANGES["H3"][1]:
            residues.add(residue_key)
    return residues


def write_pdb_for_chains(structure: gemmi.Structure, chains: set[str], out_path: Path) -> None:
    new_structure = gemmi.Structure()
    new_structure.cell = structure.cell
    new_structure.spacegroup_hm = structure.spacegroup_hm
    new_model = gemmi.Model("1")
    pdb_chain_names = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
    chain_name_map = {name: pdb_chain_names[i] for i, name in enumerate(sorted(chains))}
    for chain in structure[0]:
        if chain.name in chains:
            new_chain = gemmi.Chain(chain_name_map[chain.name])
            for residue in chain:
                if residue.name not in AA3:
                    continue
                new_residue = gemmi.Residue()
                new_residue.name = residue.name
                new_residue.seqid = residue.seqid
                for atom in residue:
                    if is_heavy_atom(atom):
                        new_residue.add_atom(atom)
                if len(new_residue):
                    new_chain.add_residue(new_residue)
            if len(new_chain):
                new_model.add_chain(new_chain)
    new_structure.add_model(new_model)
    new_structure.write_pdb(str(out_path))


def sasa_area(structure: gemmi.Structure, chains: set[str], tmpdir: Path) -> float:
    path = tmpdir / ("chains_" + "_".join(sorted(chains)) + ".pdb")
    write_pdb_for_chains(structure, chains, path)
    fs_structure = freesasa.Structure(str(path))
    return freesasa.calc(fs_structure).totalArea()


def interface_area(structure: gemmi.Structure, ab_chains: set[str], ag_chains: set[str], tmpdir: Path) -> float:
    ab = sasa_area(structure, ab_chains, tmpdir)
    ag = sasa_area(structure, ag_chains, tmpdir)
    complex_area = sasa_area(structure, ab_chains | ag_chains, tmpdir)
    return max(0.0, (ab + ag - complex_area) / 2.0)


def sequence_identity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    min_len = min(len(a), len(b))
    max_len = max(len(a), len(b))
    if min_len / max_len < 0.8:
        return 0.0
    matches = sum(1 for aa, bb in zip(a, b) if aa == bb)
    return matches / max_len


def same_cluster(row: dict, representative: dict, threshold: float) -> bool:
    return (
        sequence_identity(row["_heavy_sequence"], representative["_heavy_sequence"]) >= threshold
        and sequence_identity(row["_light_sequence"], representative["_light_sequence"]) >= threshold
        and sequence_identity(row["_antigen_sequence"], representative["_antigen_sequence"]) >= threshold
    )


def representative_score(row: dict) -> tuple[float, float, str]:
    return (float(row["resolution"]), -float(row["interface_area"]), row["pdb_id"])


def chain_contact_ok(ab_atoms: list[AtomRecord], ag_atoms: list[AtomRecord], chains: set[str], cutoff: float) -> bool:
    for chain in chains:
        if contact_pairs([a for a in ab_atoms if a.chain == chain], ag_atoms, cutoff):
            return True
    return False


def process_candidate(instance: dict, binding: dict, cif_dir: Path, tmp_root: Path, args: argparse.Namespace) -> dict | None:
    pdb_id = compact_pdb_id(instance["id"].split("-")[0])
    cif_path = cif_dir / f"{pdb_id.lower()}.cif.gz"
    if not cif_path.exists():
        return None

    h_chain = segment_chain(instance, "H")
    l_chain = segment_chain(instance, "L")
    ag = antigen_info(binding)
    ag_chain = ag["chain"]
    if not h_chain or not l_chain or not ag_chain:
        return None
    structure, block = load_structure(cif_path)
    resolution = xray_resolution(block)
    if resolution is None or resolution > args.max_resolution:
        return None

    model = structure[0]
    ab_chains = {h_chain, l_chain}
    ag_chains = {ag_chain}
    antigen_residues = protein_residues(model, ag_chain)
    if len(antigen_residues) < args.min_antigen_length:
        return None
    ab_atoms = collect_atoms(model, ab_chains)
    ag_atoms = collect_atoms(model, ag_chains)
    if not ab_atoms or not ag_atoms:
        return None

    pairs = contact_pairs(ab_atoms, ag_atoms, args.contact_cutoff)
    if len(pairs) < args.min_heavy_atom_contacts:
        return None

    ab_interface = { (ab_atoms[i].chain, ab_atoms[i].resseq) for i, _ in pairs }
    ag_interface = { (ag_atoms[j].chain, ag_atoms[j].resseq) for _, j in pairs }
    if len(ab_interface) < args.min_antibody_interface_residues:
        return None
    if len(ag_interface) < args.min_antigen_interface_residues:
        return None

    if not chain_contact_ok(ab_atoms, ag_atoms, {h_chain}, args.direct_contact_cutoff):
        return None
    if not chain_contact_ok(ab_atoms, ag_atoms, {l_chain}, args.direct_contact_cutoff):
        return None

    cdr_residues = cdr_residue_set(instance, model)
    if not cdr_residues:
        return None
    cdr_contacts = len(ab_interface & cdr_residues)
    cdr_fraction = cdr_contacts / len(ab_interface)
    if cdr_fraction < args.min_cdr_contact_fraction:
        return None

    h3_residues = h3_residue_set(instance, model)
    if h3_residues and not h3_residues.issubset(residue_keys(ab_atoms)):
        return None
    if len(ag_interface) < args.min_antigen_interface_residues:
        return None

    with tempfile.TemporaryDirectory(dir=tmp_root) as tmp:
        area = interface_area(structure, ab_chains, ag_chains, Path(tmp))
    if area < args.min_interface_area:
        return None

    antigen_sequence = "".join(AA3_TO1.get(res.name, "X") for res in antigen_residues)
    return {
        "pdb_id": pdb_id,
        "antibody_instance_id": instance["id"],
        "antigen_instance_id": ag["id"],
        "heavy_chain": h_chain,
        "light_chain": l_chain,
        "antigen_chain": ag_chain,
        "resolution": f"{resolution:.3f}",
        "antigen_length": len(antigen_residues),
        "antibody_interface_residues": len(ab_interface),
        "antigen_interface_residues": len(ag_interface),
        "heavy_atom_contacts": len(pairs),
        "cdr_contact_fraction": f"{cdr_fraction:.3f}",
        "interface_area": f"{area:.1f}",
        "_heavy_sequence": segment_sequence(instance, "H"),
        "_light_sequence": segment_sequence(instance, "L"),
        "_antigen_sequence": antigen_sequence,
        "cif_path": str(cif_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cif-dir", default="data/sabdab_mmcif")
    parser.add_argument("--out-dir", default="data/sabdab_filtered")
    parser.add_argument("--max-resolution", type=float, default=3.2)
    parser.add_argument("--min-antigen-length", type=int, default=80)
    parser.add_argument("--contact-cutoff", type=float, default=4.5)
    parser.add_argument("--direct-contact-cutoff", type=float, default=5.0)
    parser.add_argument("--min-antibody-interface-residues", type=int, default=10)
    parser.add_argument("--min-antigen-interface-residues", type=int, default=10)
    parser.add_argument("--min-heavy-atom-contacts", type=int, default=30)
    parser.add_argument("--min-cdr-contact-fraction", type=float, default=0.55)
    parser.add_argument("--min-interface-area", type=float, default=500.0)
    parser.add_argument("--cluster-identity", type=float, default=0.95)
    parser.add_argument("--copy-cifs", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="debug: only process N prefiltered candidates")
    args = parser.parse_args()

    cif_dir = Path(args.cif_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_root = out_dir / "tmp"
    tmp_root.mkdir(exist_ok=True)

    cache_path = out_dir / "sabdab_antibody_instances.json"
    instances = cache_antibody_instances(cache_path)

    candidates = []
    for instance in instances:
        if instance.get("type") != "FAB":
            continue
        if not instance.get("heavy_like_segment") or not instance.get("light_like_segment"):
            continue
        for binding in instance.get("antigen_bindings") or []:
            candidates.append((instance, binding))

    if args.limit:
        candidates = candidates[: args.limit]

    print(f"Prefiltered candidates: {len(candidates)}", flush=True)
    rows = []
    for idx, (instance, binding) in enumerate(candidates, 1):
        try:
            row = process_candidate(instance, binding, cif_dir, tmp_root, args)
            if row:
                rows.append(row)
        except Exception as exc:  # noqa: BLE001
            print(f"WARN {instance.get('id')}: {exc}", file=sys.stderr, flush=True)
        if idx % 100 == 0 or idx == len(candidates):
            print(f"Processed {idx}/{len(candidates)}; passed before clustering: {len(rows)}", flush=True)

    clusters: list[dict] = []
    for row in rows:
        for cluster in clusters:
            if same_cluster(row, cluster["representative"], args.cluster_identity):
                cluster["members"].append(row)
                if representative_score(row) < representative_score(cluster["representative"]):
                    cluster["representative"] = row
                break
        else:
            clusters.append({"representative": row, "members": [row]})

    final_rows = sorted((cluster["representative"] for cluster in clusters), key=lambda r: (r["pdb_id"], r["antibody_instance_id"], r["antigen_chain"]))
    for row in final_rows:
        row["cluster_size"] = sum(
            1 for cluster in clusters if cluster["representative"] is row for _member in cluster["members"]
        )
        row.pop("_heavy_sequence", None)
        row.pop("_light_sequence", None)
        row.pop("_antigen_sequence", None)

    out_tsv = out_dir / "filtered_sabdab_fab_protein.tsv"
    fieldnames = [
        "pdb_id", "antibody_instance_id", "antigen_instance_id", "heavy_chain", "light_chain", "antigen_chain",
        "resolution", "antigen_length", "antibody_interface_residues", "antigen_interface_residues",
        "heavy_atom_contacts", "cdr_contact_fraction", "interface_area", "cif_path",
        "cluster_size",
    ]
    with out_tsv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(final_rows)

    if args.copy_cifs:
        copy_dir = out_dir / "mmcif"
        copy_dir.mkdir(exist_ok=True)
        for row in final_rows:
            src = Path(row["cif_path"])
            shutil.copy2(src, copy_dir / src.name)

    shutil.rmtree(tmp_root, ignore_errors=True)
    print(f"Passed before clustering: {len(rows)}")
    print(f"Representatives after VH/VL+antigen sequence clustering: {len(final_rows)}")
    print(f"Wrote {out_tsv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
