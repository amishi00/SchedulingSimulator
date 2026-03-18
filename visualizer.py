import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot  as plt

def bin(policy: str, delays: np.ndarray, bin_size: float):
    bins = np.arange(0, delays.max() + bin_size, bin_size)
    counts, bin_val = np.histogram(delays, bins=bins)
    # save as text file containing 0.1,#jobs/0.2, num_jobs...
    with open(f"{policy}.txt", "w") as f:
        for i in range(len(counts)):
            f.write(f"{bin_val[i+1]:.1f},{counts[i]}\n")

def visualize(text_file):
    data = np.loadtxt(text_file, delimiter=",")
    bins = data[:, 0]
    counts = data[:, 1]
    plt.xlim(-1, bins.max()) 
    plt.bar(bins, counts)
    plt.xlabel('Delay Bins')
    plt.ylabel('Job Count')
    plt.savefig(f"{text_file}_histogram.png")