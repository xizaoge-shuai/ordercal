import argparse
import json

from ordercal.evaluation.runner_v02 import run_experiment_v02


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tolerance-ms", type=float, default=50.0)
    args = parser.parse_args()

    result = run_experiment_v02(
        input_path=args.input,
        output_dir=args.output,
        seed=args.seed,
        tolerance_ms=args.tolerance_ms,
    )

    print(json.dumps(
        result["baseline_results"],
        indent=2,
        ensure_ascii=False,
    ))


if __name__ == "__main__":
    main()
