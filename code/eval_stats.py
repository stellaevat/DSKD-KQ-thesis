import re
import statistics
from collections import defaultdict
from pathlib import Path

import argparse

parser = argparse.ArgumentParser(description="Compute mean and std dev of rougeL scores from log file.")
parser.add_argument("--fname", type=str, help="Path to input log file")
args = parser.parse_args()

def extract_rougeL_scores(filepath):
    rougeL_scores = defaultdict(list)
    pattern = re.compile(r"name:\s*(.*?)\s*\|\s*{'exact_match':.*?'rougeL':\s*([\d.]+)}")

    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            match = pattern.search(line)
            if match:
                dataset = match.group(1).strip()
                rougeL = float(match.group(2))
                rougeL_scores[dataset].append(rougeL)

    return rougeL_scores

def compute_and_write_stats(rougeL_scores, output_path):
    means = []
    lines = []

    header = f"{'Dataset':12} | {'Mean':>8} | {'Std Dev':>8}"
    lines.append(header)
    lines.append("-" * len(header))

    for dataset, scores in sorted(rougeL_scores.items()):
        if len(scores) != 5:
            print(f"Warning: Dataset '{dataset}' has {len(scores)} scores (expected 5).")
        mean = statistics.mean(scores)
        stdev = statistics.stdev(scores)
        means.append(mean)
        lines.append(f"{dataset:12} | {mean:8.4f} | {stdev:8.4f}")

    avg_mean = statistics.mean(means)
    lines.append("-" * len(header))
    lines.append(f"{'Average Mean':12} | {avg_mean:8.4f}")

    with open(output_path, 'w') as f:
        f.write("\n".join(lines))

    print(f"Stats written to: {output_path}")

def main():
    input_path = Path(args.fname)
    if not input_path.is_file():
        print(f"Error: File not found: {input_path}")
        return

    output_path = input_path.parent / "stats.txt"
    rougeL_scores = extract_rougeL_scores(input_path)
    compute_and_write_stats(rougeL_scores, output_path)

if __name__ == "__main__":
    main()
