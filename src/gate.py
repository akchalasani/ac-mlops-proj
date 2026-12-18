# Quality gate: fail the pipeline if the candidate model is not good enough.
# Usage: python src/gate.py --candidate metrics.json --min-f1 0.35
import argparse
import json
import sys

parser = argparse.ArgumentParser(description="Fail if the candidate model's F1 is below a minimum.")
parser.add_argument("--candidate", required=True, help="metrics JSON written by train.py")
parser.add_argument("--min-f1", type=float, required=True, help="lowest acceptable F1 score")
args = parser.parse_args()

with open(args.candidate) as f:
    metrics = json.load(f)

if "f1" not in metrics:
    sys.exit(f"GATE FAILED: no 'f1' in {args.candidate} (found: {', '.join(metrics) or 'nothing'})")

f1 = metrics["f1"]
if f1 < args.min_f1:
    sys.exit(f"GATE FAILED: f1 {f1} is below the minimum {args.min_f1}")

print(f"GATE PASSED: f1 {f1} >= {args.min_f1}")
