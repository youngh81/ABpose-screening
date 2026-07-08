#!/usr/bin/env python3
"""Screen antibody-antigen complex poses with packaged ABpose graph filters."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
from pathlib import Path

import torch
from torch.utils.data import DataLoader


PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PACKAGE_DIR.parent
if str(PACKAGE_DIR) not in sys.path:
    sys.path.insert(0, str(PACKAGE_DIR))
if str(PROJECT_DIR) not in sys.path:
    sys.path.append(str(PROJECT_DIR))

from train_residue_graph_pose_filter import (  # noqa: E402
    GraphDataset,
    ResidueGraphPoseFilter,
    build_dataset,
    collate_graphs,
    load_jsonl,
    predict_scores,
)


MODEL_ALIASES = {
    "main": "main_structure_no_boltz",
    "structure": "main_structure_no_boltz",
    "no_boltz": "main_structure_no_boltz",
    "boltz": "main_plus_boltz",
    "plus_boltz": "main_plus_boltz",
}


def read_tsv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def model_dir_from_arg(model: str) -> Path:
    model_id = MODEL_ALIASES.get(model, model)
    path = PACKAGE_DIR / "models" / model_id
    if not path.exists():
        known = ", ".join(sorted(MODEL_ALIASES))
        raise SystemExit(f"Unknown model '{model}'. Use one of: {known}, or a directory name under screening_package/models.")
    return path


def load_metadata(model_dir: Path) -> dict:
    meta_path = model_dir / "model_metadata.json"
    if not meta_path.exists():
        raise SystemExit(f"Missing model metadata: {meta_path}")
    return json.loads(meta_path.read_text())


def feature_flags(feature_mode: str) -> dict:
    if feature_mode == "structure":
        return {"use_structure_features": True, "use_legacy_features": False}
    if feature_mode == "legacy_boltz":
        return {"use_structure_features": False, "use_legacy_features": True}
    raise SystemExit(f"Unsupported feature_mode in metadata: {feature_mode}")


def build_graph_jsonl(args, metadata: dict, out_jsonl: Path) -> None:
    flags = feature_flags(metadata["feature_mode"])
    build_dataset(
        args.features_tsv,
        args.cases_tsv,
        out_jsonl,
        is_test=args.generated_chains,
        use_legacy_features=flags["use_legacy_features"],
        use_structure_features=flags["use_structure_features"],
        use_sequence_features=False,
        use_pairing_edges=False,
        use_contactmap=False,
        use_pairing_contactmap=False,
    )


def load_model(model_dir: Path, metadata: dict, device: torch.device):
    ckpt_path = model_dir / metadata.get("model_file", "residue_graph_model.pt")
    if not ckpt_path.exists():
        raise SystemExit(f"Missing model checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = ResidueGraphPoseFilter(
        ckpt["node_dim"],
        ckpt["edge_dim"],
        ckpt["global_dim"],
        hidden=int(metadata.get("hidden", 64)),
        layers=int(metadata.get("layers", 2)),
        cmap_channels=int(ckpt.get("cmap_channels", 0)),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt["global_center"], ckpt["global_scale"]


def select_thresholds(metadata: dict, threshold_mode: str, usable_threshold: float | None, strict_threshold: float | None) -> tuple[float, float, str]:
    mode = threshold_mode
    if mode == "recommended":
        mode = metadata.get("recommended_threshold", "spec0.85")
    thresholds = metadata.get("thresholds", {})
    if mode not in thresholds and (usable_threshold is None or strict_threshold is None):
        known = ", ".join(sorted(thresholds))
        raise SystemExit(f"Unknown threshold mode '{threshold_mode}'. Known modes: recommended, {known}, or provide both --usable-threshold and --strict-threshold.")
    usable = usable_threshold if usable_threshold is not None else float(thresholds[mode]["usable_pose"])
    strict = strict_threshold if strict_threshold is not None else float(thresholds[mode]["strict_pose"])
    return usable, strict, mode


def score_graphs(graph_jsonl: Path, model_dir: Path, metadata: dict, args) -> list[dict]:
    rows = load_jsonl(graph_jsonl)
    if not rows:
        raise SystemExit(f"No graph examples found in {graph_jsonl}")
    device = torch.device(args.device)
    model, center, scale = load_model(model_dir, metadata, device)
    ds = GraphDataset(rows, center, scale)
    preds = predict_scores(
        model,
        DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_graphs),
        device,
    )
    usable_th, strict_th, threshold_mode = select_thresholds(
        metadata,
        args.threshold_mode,
        args.usable_threshold,
        args.strict_threshold,
    )
    by_key = {(r["case_id"], str(r["sample_index"])): r for r in rows}
    out = []
    for pred in preds:
        src = by_key.get((pred["case_id"], str(pred["sample_index"])), {})
        usable_pass = int(pred["usable_score"] >= usable_th)
        strict_pass = int(pred["strict_score"] >= strict_th)
        out.append({
            "case_id": pred["case_id"],
            "sample_id": pred["sample_id"],
            "sample_index": pred["sample_index"],
            "prediction_file": src.get("prediction_file", ""),
            "model_id": metadata["model_id"],
            "threshold_mode": threshold_mode,
            "usable_score": f'{pred["usable_score"]:.6f}',
            "strict_score": f'{pred["strict_score"]:.6f}',
            "usable_threshold": f"{usable_th:.6f}",
            "strict_threshold": f"{strict_th:.6f}",
            "usable_pass": usable_pass,
            "strict_pass": strict_pass,
            "node_count": pred.get("node_count", ""),
            "edge_count": pred.get("edge_count", ""),
        })
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="main", help="main/no_boltz or boltz/plus_boltz")
    parser.add_argument("--features-tsv", type=Path, help="Feature TSV with prediction_file, chains, sequences, and interface/PyRosetta fields.")
    parser.add_argument("--cases-tsv", type=Path, default=Path("data/boltz_gold300_300_evobind_hhblits/pilot_24_cases.tsv"), help="Optional case metadata TSV used to recover CDR sequences.")
    parser.add_argument("--graph-jsonl", type=Path, help="Prebuilt graph JSONL. If supplied, --features-tsv is not needed.")
    parser.add_argument("--out", type=Path, required=True, help="Output TSV path.")
    parser.add_argument("--threshold-mode", default="recommended", help="recommended, f1, spec0.80, spec0.85, spec0.90, or spec0.95.")
    parser.add_argument("--usable-threshold", type=float, default=None)
    parser.add_argument("--strict-threshold", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--generated-chains", action="store_true", default=True, help="Use antigen_chain column or default antigen chain T. Recommended for RFantibody/Chai generated structures.")
    parser.add_argument("--native-boltz-chain-a", dest="generated_chains", action="store_false", help="Use antigen chain A, matching the original Boltz gold300 training layout.")
    parser.add_argument("--keep-graph-jsonl", type=Path, help="Optional path to save the generated graph JSONL.")
    args = parser.parse_args()

    model_dir = model_dir_from_arg(args.model)
    metadata = load_metadata(model_dir)

    if args.graph_jsonl:
        graph_jsonl = args.graph_jsonl
    else:
        if not args.features_tsv:
            raise SystemExit("Provide either --features-tsv or --graph-jsonl.")
        if args.keep_graph_jsonl:
            graph_jsonl = args.keep_graph_jsonl
            build_graph_jsonl(args, metadata, graph_jsonl)
        else:
            with tempfile.TemporaryDirectory(prefix="abpose_screen_") as tmp:
                graph_jsonl = Path(tmp) / "screen_graphs.jsonl"
                build_graph_jsonl(args, metadata, graph_jsonl)
                rows = score_graphs(graph_jsonl, model_dir, metadata, args)
                fields = ["case_id", "sample_id", "sample_index", "prediction_file", "model_id", "threshold_mode", "usable_score", "strict_score", "usable_threshold", "strict_threshold", "usable_pass", "strict_pass", "node_count", "edge_count"]
                write_tsv(args.out, rows, fields)
                print(args.out)
                return 0

    rows = score_graphs(graph_jsonl, model_dir, metadata, args)
    fields = ["case_id", "sample_id", "sample_index", "prediction_file", "model_id", "threshold_mode", "usable_score", "strict_score", "usable_threshold", "strict_threshold", "usable_pass", "strict_pass", "node_count", "edge_count"]
    write_tsv(args.out, rows, fields)
    print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
