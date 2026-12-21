
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Day 19 measured median execution times (milliseconds)
shapes = [
    "5000 × 5000",
    "3000 × 8333",
    "1000 × 25000",
]

cpu = [248.054, 252.638, 254.229]
gpu = [192.329, 186.793, 270.350]
auto = [188.844, 187.096, 251.607]

x = np.arange(len(shapes))
width = 0.25

fig, ax = plt.subplots(figsize=(10, 5.5))

ax.bar(x - width, cpu, width, label="CPU")
ax.bar(x, gpu, width, label="GPU 16×32")
ax.bar(x + width, auto, width, label="AUTO")

ax.set_title("GeneWeaver: CPU vs GPU Performance")
ax.set_xlabel("Sequence dimensions")
ax.set_ylabel("Median execution time (ms)")
ax.set_xticks(x)
ax.set_xticklabels(shapes)
ax.legend()
ax.grid(axis="y", linestyle="--", alpha=0.4)

fig.tight_layout()

output_dir = Path(__file__).resolve().parent.parent / "docs" / "images"
output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "geneweaver_cpu_gpu_benchmark.png"
fig.savefig(output_file, dpi=300, bbox_inches="tight")

print(f"Benchmark graph saved to: {output_file}")

plt.show()
