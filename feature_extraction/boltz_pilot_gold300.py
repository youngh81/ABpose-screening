#!/usr/bin/env python3
"""Prepare and evaluate a Boltz-2 pilot on selected gold300 antibody-antigen cases."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import subprocess
import time
from collections import Counter
from pathlib import Path

from filter_sabdab_dataset import AA3_TO1, collect_atoms, contact_pairs, load_structure, protein_residues


def read_tsv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sanitize_id(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text)


def h3_len(row: dict) -> int:
    return len(row["cdr_h3_seq"])


def select_cases(rows: list[dict]) -> list[dict]:
    used = set()
    selected = []

    def add_bucket(name: str, candidates: list[dict], n: int) -> None:
        count = 0
        family_counts: Counter[str] = Counter()
        for row in candidates:
            key = row["antibody_instance_id"] + "|" + row["antigen_instance_id"]
            if key in used:
                continue
            if family_counts[row["antigen_cluster"]] >= 1 and count < n:
                continue
            row = dict(row)
            row["pilot_bucket"] = name
            selected.append(row)
            used.add(key)
            family_counts[row["antigen_cluster"]] += 1
            count += 1
            if count == n:
                return
        for row in candidates:
            if count == n:
                return
            key = row["antibody_instance_id"] + "|" + row["antigen_instance_id"]
            if key in used:
                continue
            row = dict(row)
            row["pilot_bucket"] = name
            selected.append(row)
            used.add(key)
            count += 1

    ranked = sorted(rows, key=lambda r: (float(r["resolution"]), -float(r["interface_area"]), -float(r["cdr_contact_fraction"])))
    add_bucket("small_antigen", [r for r in ranked if int(r["antigen_length"]) <= 150], 8)
    add_bucket("medium_antigen", [r for r in ranked if 151 <= int(r["antigen_length"]) <= 300], 8)
    hard = sorted(
        [r for r in rows if int(r["antigen_length"]) > 300 or h3_len(r) >= 18],
        key=lambda r: (-max(int(r["antigen_length"]) / 300, h3_len(r) / 18), float(r["resolution"]), -float(r["interface_area"])),
    )
    add_bucket("hard_longh3_multidomain", hard, 8)
    return selected


def select_all_cases(rows: list[dict]) -> list[dict]:
    selected = []
    for idx, row in enumerate(rows, 1):
        row = dict(row)
        row["pilot_bucket"] = (
            "small_antigen"
            if int(row["antigen_length"]) <= 150
            else "medium_antigen"
            if int(row["antigen_length"]) <= 300
            else "hard_longh3_multidomain"
        )
        selected.append(row)
    return selected


def yaml_text(row: dict, msa_mode: str) -> str:
    msa_line = "      msa: empty\n" if msa_mode == "empty" else ""
    return f"""version: 1
sequences:
  - protein:
      id: H
      sequence: {row["vh_sequence"]}
{msa_line.rstrip()}
  - protein:
      id: L
      sequence: {row["vl_sequence"]}
{msa_line.rstrip()}
  - protein:
      id: A
      sequence: {row["antigen_sequence"]}
{msa_line.rstrip()}
"""


def prepare(args: argparse.Namespace) -> None:
    rows = read_tsv(Path(args.gold))
    selected = select_all_cases(rows) if args.all else select_cases(rows)
    out_dir = Path(args.out_dir)
    input_dir = out_dir / "inputs"
    input_dir.mkdir(parents=True, exist_ok=True)

    for idx, row in enumerate(selected, 1):
        width = max(2, len(str(len(selected))))
        case_id = f"{idx:0{width}d}_{row['pilot_bucket']}_{row['pdb_id']}_{row['heavy_chain']}{row['light_chain']}_{row['antigen_chain']}"
        row["case_id"] = sanitize_id(case_id)
        row["yaml_path"] = str(input_dir / f"{row['case_id']}.yaml")
        Path(row["yaml_path"]).write_text(yaml_text(row, args.msa_mode), encoding="utf-8")

    fields = list(selected[0].keys())
    write_tsv(out_dir / "pilot_24_cases.tsv", selected, fields)
    print(f"Wrote {len(selected)} cases to {out_dir / 'pilot_24_cases.tsv'}")


def run(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    cases = read_tsv(out_dir / "pilot_24_cases.tsv")
    run_rows = []
    for row in cases:
        case_id = row["case_id"]
        yaml_path = Path(row["yaml_path"]).resolve()
        pred_dir = (out_dir / "boltz_predictions" / case_id).resolve()
        log_path = (out_dir / "logs" / f"{case_id}.log").resolve()
        existing_predictions = prediction_files(pred_dir, case_id)
        if len(existing_predictions) >= 5 and not args.force:
            run_row = dict(row)
            run_row.update(
                {
                    "returncode": 0,
                    "elapsed_seconds": "0.0",
                    "prediction_dir": str(pred_dir),
                    "log_path": str(log_path),
                    "skipped_existing": "1",
                }
            )
            run_rows.append(run_row)
            write_tsv(out_dir / "pilot_run_status.tsv", run_rows, list(run_rows[0].keys()))
            print(f"{case_id}: skipped existing ({len(existing_predictions)} predictions)", flush=True)
            continue
        log_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            args.boltz_bin,
            "predict",
            str(yaml_path),
            "--out_dir",
            str(pred_dir),
            "--cache",
            args.cache,
            "--checkpoint",
            args.checkpoint,
            "--diffusion_samples",
            "5",
            "--sampling_steps",
            "50",
            "--recycling_steps",
            "3",
            "--max_parallel_samples",
            str(args.max_parallel_samples),
            "--output_format",
            "mmcif",
            "--num_workers",
            "0",
            "--override",
        ]
        if args.use_msa_server:
            cmd.append("--use_msa_server")
        start = time.time()
        with log_path.open("w", encoding="utf-8") as log:
            log.write("CMD\t" + " ".join(cmd) + "\n")
            log.flush()
            result = subprocess.run(cmd, cwd=args.boltz_cwd, stdout=log, stderr=subprocess.STDOUT, text=True, check=False)
        elapsed = time.time() - start
        run_row = dict(row)
        run_row.update(
            {
                "returncode": result.returncode,
                "elapsed_seconds": f"{elapsed:.1f}",
                "prediction_dir": str(pred_dir),
                "log_path": str(log_path),
                "skipped_existing": "0",
            }
        )
        run_rows.append(run_row)
        write_tsv(out_dir / "pilot_run_status.tsv", run_rows, list(run_rows[0].keys()))
        print(f"{case_id}: returncode={result.returncode}, elapsed={elapsed:.1f}s", flush=True)
        if result.returncode != 0 and args.stop_on_error:
            raise SystemExit(result.returncode)


def residue_ordinals(structure_path: Path, chain_name: str) -> list[tuple[int, str, str]]:
    structure, _block = load_structure(structure_path) if structure_path.suffix == ".gz" else load_plain_structure(structure_path)
    residues = protein_residues(structure[0], chain_name)
    return [(idx + 1, str(res.seqid.num) + res.seqid.icode.strip(), AA3_TO1.get(res.name, "X")) for idx, res in enumerate(residues)]


def load_plain_structure(path: Path):
    import gemmi

    if path.suffix.lower() in {".cif", ".mmcif"}:
        doc = gemmi.cif.read_file(str(path))
        block = doc.sole_block()
        return gemmi.make_structure_from_block(block), block
    structure = gemmi.read_structure(str(path))
    return structure, gemmi.cif.Block("empty")


def true_epitope_ordinals(row: dict) -> set[int]:
    structure, _block = load_structure(Path(row["cif_path"]))
    residues = protein_residues(structure[0], row["antigen_chain"])
    resseq_to_idx = {str(res.seqid.num) + res.seqid.icode.strip(): idx + 1 for idx, res in enumerate(residues)}
    ordinals = set()
    for item in row["epitope_residues"].split(";"):
        if not item:
            continue
        parts = item.split(":")
        if len(parts) >= 2 and parts[1] in resseq_to_idx:
                ordinals.add(resseq_to_idx[parts[1]])
    return ordinals


def residue_index_by_chain(model, chain_names: set[str]) -> dict[tuple[str, str], int]:
    index = {}
    for chain_name in chain_names:
        residues = protein_residues(model, chain_name)
        index.update({(chain_name, str(res.seqid.num) + res.seqid.icode.strip()): idx + 1 for idx, res in enumerate(residues)})
    return index


def true_interface_sets(row: dict, cutoff: float = 4.5) -> tuple[set[int], set[tuple[str, int]], set[tuple[tuple[str, int], int]]]:
    structure, _block = load_structure(Path(row["cif_path"]))
    model = structure[0]
    chain_alias = {row["heavy_chain"]: "H", row["light_chain"]: "L"}
    ab_chains = {row["heavy_chain"], row["light_chain"]}
    ag_chain = row["antigen_chain"]
    ab_atoms = collect_atoms(model, ab_chains)
    ag_atoms = collect_atoms(model, {ag_chain})
    pairs = contact_pairs(ab_atoms, ag_atoms, cutoff)
    ab_index = residue_index_by_chain(model, ab_chains)
    ag_index = residue_index_by_chain(model, {ag_chain})
    epitope = set()
    paratope = set()
    contacts = set()
    for i, j in pairs:
        ab_atom = ab_atoms[i]
        ag_atom = ag_atoms[j]
        ab_key = (ab_atom.chain, ab_atom.resseq)
        ag_key = (ag_atom.chain, ag_atom.resseq)
        if ab_key not in ab_index or ag_key not in ag_index:
            continue
        ab_res = (chain_alias[ab_atom.chain], ab_index[ab_key])
        ag_res = ag_index[ag_key]
        paratope.add(ab_res)
        epitope.add(ag_res)
        contacts.add((ab_res, ag_res))
    return epitope, paratope, contacts


def predicted_interface_sets(prediction: Path, cutoff: float = 4.5) -> tuple[set[int], set[tuple[str, int]], set[tuple[tuple[str, int], int]]]:
    structure, _block = load_plain_structure(prediction)
    model = structure[0]
    ab_atoms = collect_atoms(model, {"H", "L"})
    ag_atoms = collect_atoms(model, {"A"})
    pairs = contact_pairs(ab_atoms, ag_atoms, cutoff)
    ab_index = residue_index_by_chain(model, {"H", "L"})
    ag_index = residue_index_by_chain(model, {"A"})
    epitope = set()
    paratope = set()
    contacts = set()
    for i, j in pairs:
        ab_atom = ab_atoms[i]
        ag_atom = ag_atoms[j]
        ab_key = (ab_atom.chain, ab_atom.resseq)
        ag_key = (ag_atom.chain, ag_atom.resseq)
        if ab_key not in ab_index or ag_key not in ag_index:
            continue
        ab_res = (ab_atom.chain, ab_index[ab_key])
        ag_res = ag_index[ag_key]
        paratope.add(ab_res)
        epitope.add(ag_res)
        contacts.add((ab_res, ag_res))
    return epitope, paratope, contacts


def predicted_epitope_ordinals(prediction: Path, cutoff: float = 4.5) -> set[int]:
    return predicted_interface_sets(prediction, cutoff)[0]


def prf(true_items: set, predicted_items: set) -> tuple[float, float, float]:
    overlap = len(true_items & predicted_items)
    recall = overlap / len(true_items) if true_items else 0.0
    precision = overlap / len(predicted_items) if predicted_items else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
    return recall, precision, f1


def sample_metrics(
    true_epi: set[int],
    true_para: set[tuple[str, int]],
    true_contacts: set[tuple[tuple[str, int], int]],
    pred_epi: set[int],
    pred_para: set[tuple[str, int]],
    pred_contacts: set[tuple[tuple[str, int], int]],
) -> dict[str, float]:
    epi_recall, epi_precision, epi_f1 = prf(true_epi, pred_epi)
    para_recall, para_precision, para_f1 = prf(true_para, pred_para)
    contact_recall, contact_precision, contact_f1 = prf(true_contacts, pred_contacts)
    return {
        "epitope_recall": epi_recall,
        "epitope_precision": epi_precision,
        "epitope_f1": epi_f1,
        "paratope_recall": para_recall,
        "paratope_precision": para_precision,
        "paratope_f1": para_f1,
        "contact_recall": contact_recall,
        "contact_precision": contact_precision,
        "contact_f1": contact_f1,
        "interface_size_ratio": len(pred_contacts) / len(true_contacts) if true_contacts else 0.0,
    }


def prediction_files(pred_dir: Path, case_id: str) -> list[Path]:
    files = sorted(pred_dir.rglob("*.cif")) + sorted(pred_dir.rglob("*.mmcif"))
    return [p for p in files if "confidence" not in p.name.lower()]


def evaluate(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    case_rows = {row["case_id"]: row for row in read_tsv(out_dir / "pilot_24_cases.tsv")}
    status_path = out_dir / "pilot_run_status.tsv"
    statuses = read_tsv(status_path) if status_path.exists() else list(case_rows.values())
    eval_rows = []
    sample_rows = []
    metric_names = [
        "epitope_recall",
        "epitope_precision",
        "epitope_f1",
        "paratope_recall",
        "paratope_precision",
        "paratope_f1",
        "contact_recall",
        "contact_precision",
        "contact_f1",
        "interface_size_ratio",
    ]
    for status in statuses:
        case_id = status["case_id"]
        row = case_rows[case_id]
        true_epi, true_para, true_contacts = true_interface_sets(row, args.contact_cutoff)
        pred_dir = Path(status.get("prediction_dir") or out_dir / "boltz_predictions" / case_id)
        files = prediction_files(pred_dir, case_id)
        per_sample = []
        for pred in files:
            try:
                pred_epi, pred_para, pred_contacts = predicted_interface_sets(pred, args.contact_cutoff)
            except Exception as exc:  # noqa: BLE001
                print(f"WARN evaluating {pred}: {exc}", flush=True)
                continue
            metrics = sample_metrics(true_epi, true_para, true_contacts, pred_epi, pred_para, pred_contacts)
            metrics.update(
                {
                    "predicted_epitope_size": len(pred_epi),
                    "predicted_paratope_size": len(pred_para),
                    "predicted_contact_size": len(pred_contacts),
                }
            )
            per_sample.append(metrics)
            sample_row = {
                "case_id": case_id,
                "sample_index": len(per_sample),
                "prediction_file": str(pred),
                "pilot_bucket": row["pilot_bucket"],
                "true_epitope_size": len(true_epi),
                "true_paratope_size": len(true_para),
                "true_contact_size": len(true_contacts),
            }
            sample_row.update({k: f"{metrics[k]:.6f}" for k in metric_names})
            sample_row.update(
                {
                    "predicted_epitope_size": len(pred_epi),
                    "predicted_paratope_size": len(pred_para),
                    "predicted_contact_size": len(pred_contacts),
                }
            )
            sample_rows.append(sample_row)

        def metric_values(name: str) -> list[float]:
            return [sample[name] for sample in per_sample]

        def top1_metric(name: str) -> float:
            values = metric_values(name)
            return values[0] if values else 0.0

        def best_metric(name: str) -> float:
            values = metric_values(name)
            return max(values) if values else 0.0

        def mean_metric(name: str) -> float:
            values = metric_values(name)
            return mean(values)

        pred_epi_sizes = [sample["predicted_epitope_size"] for sample in per_sample]
        pred_para_sizes = [sample["predicted_paratope_size"] for sample in per_sample]
        pred_contact_sizes = [sample["predicted_contact_size"] for sample in per_sample]
        eval_row = dict(row)
        eval_row.update(status)
        eval_row.update(
            {
                "num_prediction_files": len(files),
                "true_epitope_size": len(true_epi),
                "true_paratope_size": len(true_para),
                "true_contact_size": len(true_contacts),
                "mean_predicted_epitope_size": f"{mean(pred_epi_sizes):.2f}" if pred_epi_sizes else "0",
                "mean_predicted_paratope_size": f"{mean(pred_para_sizes):.2f}" if pred_para_sizes else "0",
                "mean_predicted_contact_size": f"{mean(pred_contact_sizes):.2f}" if pred_contact_sizes else "0",
            }
        )
        for metric_name in metric_names:
            eval_row[f"top1_{metric_name}"] = f"{top1_metric(metric_name):.3f}"
            eval_row[f"best_of_5_{metric_name}"] = f"{best_metric(metric_name):.3f}"
            eval_row[f"mean_{metric_name}"] = f"{mean_metric(metric_name):.3f}"
        # Backward-compatible column names used by earlier summaries.
        eval_row["top1_epitope_recall"] = eval_row["top1_epitope_recall"]
        eval_row["best_of_5_epitope_recall"] = eval_row["best_of_5_epitope_recall"]
        eval_row["mean_epitope_recall"] = eval_row["mean_epitope_recall"]
        eval_rows.append(eval_row)

    fields = list(eval_rows[0].keys()) if eval_rows else []
    write_tsv(out_dir / "pilot_eval.tsv", eval_rows, fields)
    sample_fields = list(sample_rows[0].keys()) if sample_rows else []
    if sample_fields:
        write_tsv(out_dir / "pilot_sample_eval.tsv", sample_rows, sample_fields)
    summary = {
        "cases": len(eval_rows),
        "completed_cases": sum(1 for r in eval_rows if int(r.get("num_prediction_files", 0)) > 0),
        "total_prediction_files": sum(int(r.get("num_prediction_files", 0)) for r in eval_rows),
        "mean_top1_epitope_recall": mean(float(r["top1_epitope_recall"]) for r in eval_rows),
        "mean_best_of_5_epitope_recall": mean(float(r["best_of_5_epitope_recall"]) for r in eval_rows),
        "mean_top1_epitope_precision": mean(float(r["top1_epitope_precision"]) for r in eval_rows),
        "mean_best_of_5_epitope_precision": mean(float(r["best_of_5_epitope_precision"]) for r in eval_rows),
        "mean_top1_epitope_f1": mean(float(r["top1_epitope_f1"]) for r in eval_rows),
        "mean_best_of_5_epitope_f1": mean(float(r["best_of_5_epitope_f1"]) for r in eval_rows),
        "mean_top1_paratope_recall": mean(float(r["top1_paratope_recall"]) for r in eval_rows),
        "mean_best_of_5_paratope_recall": mean(float(r["best_of_5_paratope_recall"]) for r in eval_rows),
        "mean_top1_paratope_precision": mean(float(r["top1_paratope_precision"]) for r in eval_rows),
        "mean_best_of_5_paratope_precision": mean(float(r["best_of_5_paratope_precision"]) for r in eval_rows),
        "mean_top1_paratope_f1": mean(float(r["top1_paratope_f1"]) for r in eval_rows),
        "mean_best_of_5_paratope_f1": mean(float(r["best_of_5_paratope_f1"]) for r in eval_rows),
        "mean_top1_contact_recall": mean(float(r["top1_contact_recall"]) for r in eval_rows),
        "mean_best_of_5_contact_recall": mean(float(r["best_of_5_contact_recall"]) for r in eval_rows),
        "mean_top1_contact_precision": mean(float(r["top1_contact_precision"]) for r in eval_rows),
        "mean_best_of_5_contact_precision": mean(float(r["best_of_5_contact_precision"]) for r in eval_rows),
        "mean_top1_contact_f1": mean(float(r["top1_contact_f1"]) for r in eval_rows),
        "mean_best_of_5_contact_f1": mean(float(r["best_of_5_contact_f1"]) for r in eval_rows),
        "mean_top1_interface_size_ratio": mean(float(r["top1_interface_size_ratio"]) for r in eval_rows),
        "mean_best_of_5_interface_size_ratio": mean(float(r["best_of_5_interface_size_ratio"]) for r in eval_rows),
        "mean_gpu_seconds_per_case": mean(float(r.get("elapsed_seconds", 0) or 0) for r in eval_rows),
        "total_gpu_seconds": sum(float(r.get("elapsed_seconds", 0) or 0) for r in eval_rows),
        "bucket_counts": dict(Counter(r["pilot_bucket"] for r in eval_rows)),
    }
    (out_dir / "pilot_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    write_pose_charts(out_dir, eval_rows)
    print(json.dumps(summary, indent=2), flush=True)


def svg_escape(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def write_svg(path: Path, width: int, height: int, body: list[str]) -> None:
    path.write_text(
        "\n".join(
            [
                f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
                "<style>",
                "text{font-family:Arial,Helvetica,sans-serif;fill:#1f2933}",
                ".title{font-size:20px;font-weight:700}",
                ".axis{font-size:11px;fill:#52606d}",
                ".label{font-size:12px;fill:#334e68}",
                ".small{font-size:10px;fill:#627d98}",
                "</style>",
                *body,
                "</svg>",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def bar_chart_svg(path: Path, title: str, labels: list[str], series: list[tuple[str, list[float], str]], ymax: float = 1.0) -> None:
    width, height = 1180, 560
    left, right, top, bottom = 70, 30, 60, 130
    plot_w = width - left - right
    plot_h = height - top - bottom
    group_w = plot_w / max(len(labels), 1)
    bar_gap = 5
    bar_w = max(6, (group_w - 18 - bar_gap * (len(series) - 1)) / max(len(series), 1))
    body = [
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{left}" y="32" class="title">{svg_escape(title)}</text>',
        f'<line x1="{left}" y1="{top + plot_h}" x2="{width - right}" y2="{top + plot_h}" stroke="#9fb3c8"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#9fb3c8"/>',
    ]
    for tick in range(6):
        value = ymax * tick / 5
        y = top + plot_h - (value / ymax) * plot_h if ymax else top + plot_h
        body.append(f'<line x1="{left - 4}" y1="{y:.1f}" x2="{width - right}" y2="{y:.1f}" stroke="#edf2f7"/>')
        body.append(f'<text x="{left - 10}" y="{y + 4:.1f}" text-anchor="end" class="axis">{value:.1f}</text>')
    for idx, label in enumerate(labels):
        gx = left + idx * group_w + 9
        for sidx, (_name, values, color) in enumerate(series):
            value = min(max(values[idx], 0.0), ymax)
            h = (value / ymax) * plot_h if ymax else 0
            x = gx + sidx * (bar_w + bar_gap)
            y = top + plot_h - h
            body.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{h:.1f}" rx="2" fill="{color}"/>')
            body.append(f'<text x="{x + bar_w / 2:.1f}" y="{y - 4:.1f}" text-anchor="middle" class="small">{values[idx]:.2f}</text>')
        label_x = gx + (len(series) * bar_w + (len(series) - 1) * bar_gap) / 2
        body.append(
            f'<text transform="translate({label_x:.1f},{top + plot_h + 18}) rotate(35)" '
            f'text-anchor="start" class="axis">{svg_escape(label)}</text>'
        )
    legend_x = left
    legend_y = height - 34
    for name, _values, color in series:
        body.append(f'<rect x="{legend_x}" y="{legend_y - 10}" width="14" height="14" fill="{color}" rx="2"/>')
        body.append(f'<text x="{legend_x + 20}" y="{legend_y + 1}" class="label">{svg_escape(name)}</text>')
        legend_x += 150
    write_svg(path, width, height, body)


def histogram_svg(path: Path, title: str, values: list[float], bins: list[float], color: str) -> None:
    width, height = 900, 460
    left, right, top, bottom = 70, 30, 60, 70
    plot_w = width - left - right
    plot_h = height - top - bottom
    counts = [0 for _ in range(len(bins) - 1)]
    for value in values:
        for idx in range(len(bins) - 1):
            if bins[idx] <= value < bins[idx + 1] or (idx == len(bins) - 2 and value == bins[idx + 1]):
                counts[idx] += 1
                break
    ymax = max(counts) if counts else 1
    bar_w = plot_w / max(len(counts), 1) - 4
    body = [
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{left}" y="32" class="title">{svg_escape(title)}</text>',
        f'<line x1="{left}" y1="{top + plot_h}" x2="{width - right}" y2="{top + plot_h}" stroke="#9fb3c8"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#9fb3c8"/>',
    ]
    for tick in range(5):
        value = ymax * tick / 4
        y = top + plot_h - (value / ymax) * plot_h if ymax else top + plot_h
        body.append(f'<line x1="{left - 4}" y1="{y:.1f}" x2="{width - right}" y2="{y:.1f}" stroke="#edf2f7"/>')
        body.append(f'<text x="{left - 10}" y="{y + 4:.1f}" text-anchor="end" class="axis">{value:.0f}</text>')
    for idx, count in enumerate(counts):
        h = (count / ymax) * plot_h if ymax else 0
        x = left + idx * (plot_w / len(counts)) + 2
        y = top + plot_h - h
        body.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{h:.1f}" rx="2" fill="{color}"/>')
        body.append(f'<text x="{x + bar_w / 2:.1f}" y="{top + plot_h + 18}" text-anchor="middle" class="axis">{bins[idx]:.1f}</text>')
    body.append(f'<text x="{width - right}" y="{top + plot_h + 18}" text-anchor="end" class="axis">{bins[-1]:.1f}</text>')
    write_svg(path, width, height, body)


def write_pose_charts(out_dir: Path, eval_rows: list[dict]) -> None:
    chart_dir = out_dir / "charts"
    chart_dir.mkdir(parents=True, exist_ok=True)
    labels = [
        "epi R",
        "epi P",
        "epi F1",
        "para R",
        "para P",
        "para F1",
        "contact R",
        "contact P",
        "contact F1",
    ]
    keys = [
        "epitope_recall",
        "epitope_precision",
        "epitope_f1",
        "paratope_recall",
        "paratope_precision",
        "paratope_f1",
        "contact_recall",
        "contact_precision",
        "contact_f1",
    ]
    top1_values = [mean(float(row[f"top1_{key}"]) for row in eval_rows) for key in keys]
    best_values = [mean(float(row[f"best_of_5_{key}"]) for row in eval_rows) for key in keys]
    bar_chart_svg(
        chart_dir / "pose_metric_means.svg",
        "Gold300 pose metrics: top1 vs best-of-5 means",
        labels,
        [("top1", top1_values, "#2f80ed"), ("best-of-5", best_values, "#27ae60")],
    )

    buckets = ["small_antigen", "medium_antigen", "hard_longh3_multidomain"]
    bucket_labels = ["small", "medium", "hard"]
    bucket_series = []
    colors = {"epitope_f1": "#2f80ed", "paratope_f1": "#9b51e0", "contact_f1": "#f2994a"}
    for key in ["epitope_f1", "paratope_f1", "contact_f1"]:
        values = []
        for bucket in buckets:
            rows = [row for row in eval_rows if row["pilot_bucket"] == bucket]
            values.append(mean(float(row[f"best_of_5_{key}"]) for row in rows))
        bucket_series.append((key.replace("_", " "), values, colors[key]))
    bar_chart_svg(
        chart_dir / "best_of_5_f1_by_bucket.svg",
        "Best-of-5 F1 by antigen bucket",
        bucket_labels,
        bucket_series,
    )

    histogram_svg(
        chart_dir / "top1_interface_size_ratio_hist.svg",
        "Top1 interface size ratio distribution",
        [float(row["top1_interface_size_ratio"]) for row in eval_rows],
        [0, 0.5, 1, 1.5, 2, 3, 5, 8, 12],
        "#d64545",
    )


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    prep = sub.add_parser("prepare")
    prep.add_argument("--gold", default="data/sabdab_gold/gold_diverse_300.tsv")
    prep.add_argument("--out-dir", default="data/boltz_gold300_pilot")
    prep.add_argument("--msa-mode", choices=["empty", "server"], default="empty")
    prep.add_argument("--all", action="store_true", help="prepare all rows instead of the 24-case pilot")

    runp = sub.add_parser("run")
    runp.add_argument("--out-dir", default="data/boltz_gold300_pilot")
    runp.add_argument("--boltz-bin", default=".venv_boltz/bin/boltz")
    runp.add_argument("--boltz-cwd", default="/home/hopemed/boltz")
    runp.add_argument("--cache", default="/home/hopemed/boltz/data")
    runp.add_argument("--checkpoint", default="/home/hopemed/boltz/data/boltz2_conf.ckpt")
    runp.add_argument("--max-parallel-samples", type=int, default=1)
    runp.add_argument("--use-msa-server", action="store_true")
    runp.add_argument("--force", action="store_true", help="rerun cases even when 5 predictions already exist")
    runp.add_argument("--stop-on-error", action="store_true")

    ev = sub.add_parser("evaluate")
    ev.add_argument("--out-dir", default="data/boltz_gold300_pilot")
    ev.add_argument("--contact-cutoff", type=float, default=4.5)

    args = parser.parse_args()
    if args.cmd == "prepare":
        prepare(args)
    elif args.cmd == "run":
        run(args)
    elif args.cmd == "evaluate":
        evaluate(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
