import csv
import json
import os


def _load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_comparison(report_dir):
    baseline_path = os.path.join(report_dir, "linkpred_baselines.json")
    struct_path = os.path.join(report_dir, "linkpred_metrics.json")
    n2v_path = os.path.join(report_dir, "node2vec_metrics.json")

    baseline = _load_json(baseline_path)
    struct = _load_json(struct_path)
    n2v = _load_json(n2v_path)

    rows = []
    for name, metrics in baseline["val"].items():
        rows.append(
            {
                "method": f"heuristic_{name}",
                "val_roc_auc": metrics["roc_auc"],
                "val_pr_auc": metrics["pr_auc"],
                "test_roc_auc": baseline["test"][name]["roc_auc"],
                "test_pr_auc": baseline["test"][name]["pr_auc"],
                "source": os.path.basename(baseline_path),
            }
        )

    struct_metrics = struct["logreg_struct"]
    rows.append(
        {
            "method": "struct_logreg",
            "val_roc_auc": struct_metrics["val"]["roc_auc"],
            "val_pr_auc": struct_metrics["val"]["pr_auc"],
            "test_roc_auc": struct_metrics["test"]["roc_auc"],
            "test_pr_auc": struct_metrics["test"]["pr_auc"],
            "source": os.path.basename(struct_path),
        }
    )

    n2v_metrics = n2v["metrics"]
    rows.append(
        {
            "method": "node2vec_lr",
            "val_roc_auc": n2v_metrics["val"]["roc_auc"],
            "val_pr_auc": n2v_metrics["val"]["pr_auc"],
            "test_roc_auc": n2v_metrics["test"]["roc_auc"],
            "test_pr_auc": n2v_metrics["test"]["pr_auc"],
            "source": os.path.basename(n2v_path),
        }
    )

    out_path = os.path.join(report_dir, "comparison_main.csv")
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return out_path


def _ablation_row(data, metrics_path):
    cfg = data["config"]
    tag = cfg.get("tag") or "default"
    metrics = data["metrics"]
    return {
        "tag": tag,
        "dimensions": cfg["dimensions"],
        "p": cfg["p"],
        "q": cfg["q"],
        "walk_length": cfg["walk_length"],
        "num_walks": cfg["num_walks"],
        "window_size": cfg["window_size"],
        "epochs": cfg["epochs"],
        "edge_method": cfg["edge_method"],
        "val_roc_auc": metrics["val"]["roc_auc"],
        "val_pr_auc": metrics["val"]["pr_auc"],
        "test_roc_auc": metrics["test"]["roc_auc"],
        "test_pr_auc": metrics["test"]["pr_auc"],
        "metrics_path": os.path.basename(metrics_path),
    }


def build_ablation(report_dir):
    runs_path = os.path.join(report_dir, "node2vec_runs.csv")
    rows = []
    if os.path.exists(runs_path):
        with open(runs_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(row)
        if not rows:
            raise RuntimeError("node2vec_runs.csv is empty.")
        # Keep the latest row per tag.
        latest = {}
        for row in rows:
            latest[row["tag"] or "default"] = row
        rows = list(latest.values())
        out_path = os.path.join(report_dir, "ablation.csv")
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        return out_path

    paths = [os.path.join(report_dir, "node2vec_metrics.json")]
    rows = []
    for path in paths:
        if os.path.exists(path):
            rows.append(_ablation_row(_load_json(path), path))
    if len(rows) < 1:
        raise RuntimeError("No node2vec metrics files found for ablation.")

    out_path = os.path.join(report_dir, "ablation.csv")
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return out_path


def main():
    report_dir = "reports"
    comparison_path = build_comparison(report_dir)
    ablation_path = build_ablation(report_dir)
    print("Wrote:", comparison_path)
    print("Wrote:", ablation_path)


if __name__ == "__main__":
    main()
