import time
import os
import sys

import torch
import json
import matplotlib.pyplot as plt
from tqdm import tqdm

torch.set_num_threads(1)
torch.set_printoptions(
    precision=10,
    threshold=sys.maxsize,
    linewidth=2**14,
    sci_mode=False
)

def heatmap(data, x_labels, y_labels, fname):
    plt.clf()
    plt.xlabel("Teacher tokens")
    plt.ylabel("Student tokens")
    im = plt.imshow(data.cpu(), cmap='hot', interpolation='nearest')
    plt.colorbar(im)
    plt.xticks(ticks=range(len(x_labels)), labels=x_labels, rotation="vertical")
    plt.yticks(ticks=range(len(y_labels)), labels=y_labels)
    plt.savefig(fname=fname)


def analyse_main(save_dir):
    jsonl_fname = os.path.join(save_dir, "align.jsonl")
    heatmap_dir = os.path.join(save_dir, "heatmaps_v2")
    os.makedirs(heatmap_dir, exist_ok=True)
    with open(jsonl_fname, "r") as f:
        for i, line in tqdm(enumerate(f), desc=f"Saving "):
            obj = json.loads(line)
            s_masked = obj["student"]
            t_masked = obj["teacher"]
            align_masked = torch.tensor(obj["alignment"])

            heatmap(data=align_masked, x_labels=t_masked, y_labels=s_masked, fname=os.path.join(heatmap_dir, f"align_{i}.jpg"))

def main():
    save_dir = sys.argv[1]
    analyse_main(save_dir)

if __name__ == "__main__":
    main()