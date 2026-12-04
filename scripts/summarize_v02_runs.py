import argparse
import csv
import json
import statistics
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--template", required=True)
parser.add_argument("--output", required=True)
args = parser.parse_args()

profiles = ["light", "medium", "heavy"]
seeds = [42, 43, 44]

metrics = {
    "timestamp_mae_ms": ("timestamp_mae_ms", "timestamp_count"),
    "prediction_coverage": ("predicted_events", "total_events"),
    "cross_modal_order_accuracy": (
        "cross_modal_order_pairs_correct",
        "cross_modal_order_pairs_evaluated",
    ),
    "cross_modal_order_coverage": (
        "cross_modal_order_pairs_evaluated",
        "cross_modal_order_pairs_total",
    ),
    "cross_modal_relation_accuracy": (
        "cross_modal_relation_pairs_correct",
        "cross_modal_relation_pairs_evaluated",
    ),
    "cross_modal_relation_coverage": (
        "cross_modal_relation_pairs_evaluated",
        "cross_modal_relation_pairs_total",
    ),
}

def ratio(n, d):
    return n / d if d else None

rows_out = []

for profile in profiles:
    data = {}

    for seed in seeds:
        run_name = args.template.format(
            profile=profile, seed=seed
        )
        path = Path("outputs/runs") / run_name / "summary.json"

        if not path.exists():
            raise FileNotFoundError(path)

        summary = json.loads(path.read_text(encoding="utf-8"))

        for baseline, values in summary["baseline_results"].items():
            data.setdefault(baseline, {})[seed] = values

    for baseline, seed_data in data.items():
        if len(seed_data) != 3:
            raise RuntimeError(
                f"Incomplete seeds: {profile}/{baseline}"
            )

        for metric, (num_key, den_key) in metrics.items():
            values = [seed_data[s] for s in seeds]

            if metric == "timestamp_mae_ms":
                vals = [v[metric] for v in values]
                counts = [v["timestamp_count"] for v in values]
                pooled = ratio(
                    sum(x * n for x, n in zip(vals, counts)),
                    sum(counts),
                )
            else:
                vals = [
                    ratio(v[num_key], v[den_key])
                    for v in values
                ]
                pooled = ratio(
                    sum(v[num_key] for v in values),
                    sum(v[den_key] for v in values),
                )

            vals = [v for v in vals if v is not None]

            rows_out.append({
                "profile": profile,
                "baseline": baseline,
                "metric": metric,
                "seed_mean": statistics.mean(vals),
                "seed_std": statistics.stdev(vals),
                "pooled": pooled,
                "seed_42": values[0].get(metric),
                "seed_43": values[1].get(metric),
                "seed_44": values[2].get(metric),
            })

output = Path(args.output)
output.parent.mkdir(parents=True, exist_ok=True)

with output.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows_out[0].keys())
    writer.writeheader()
    writer.writerows(rows_out)

print("========== V0.2 AGGREGATED RESULTS ==========")
for profile in profiles:
    print("\nPROFILE:", profile.upper())
    print(
        f"{'BASELINE':<20} {'MAE':>12} "
        f"{'CM-ORDER':>12} {'ORDER-COV':>12} "
        f"{'CM-REL':>12} {'REL-COV':>12}"
    )

    for baseline in data:
        selected = {
            r["metric"]: r
            for r in rows_out
            if r["profile"] == profile
            and r["baseline"] == baseline
        }

        def show(name):
            r = selected[name]
            return (
                f"{r['seed_mean']:.4f}"
                f"+-{r['seed_std']:.4f}"
            )

        print(
            f"{baseline:<20} "
            f"{show('timestamp_mae_ms'):>12} "
            f"{show('cross_modal_order_accuracy'):>12} "
            f"{show('cross_modal_order_coverage'):>12} "
            f"{show('cross_modal_relation_accuracy'):>12} "
            f"{show('cross_modal_relation_coverage'):>12}"
        )

print("\nSaved:", output)
