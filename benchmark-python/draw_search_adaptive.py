import matplotlib.pyplot as plt
import numpy as np

sift_filename="/home/xuyifei/projects/bi_index/benchmark-python/gt_cal_distribution_sift100m.txt"
deep_filename="/home/xuyifei/projects/bi_index/benchmark-python/gt_cal_distribution_deep100m.txt"

def load_points(path):
    with open(path, "r") as f:
        n = int(f.readline().strip())
        xs = []
        ys = []
        for _ in range(n):
            line = f.readline()
            a, b = line.strip().split()
            xs.append(int(a))
            ys.append(int(b))
        return xs, ys

xs1, ys1 = load_points(sift_filename)
xs2, ys2 = load_points(deep_filename)

ys1 = [x / 1000 for x in ys1]
ys2 = [x / 1000 for x in ys2]

fig, axes = plt.subplots(1, 2, figsize=(7.9, 3.7))
hb1 = axes[0].hexbin(xs1, ys1, gridsize=80, cmap="viridis", mincnt=1, bins="log")
axes[0].set_xlabel("#Ground truth per subgraph", fontsize=12)
axes[0].set_ylabel(r"Dist. comp. per subgraph($\times 10^3$)", fontsize=12)
axes[0].tick_params(axis="both", labelsize=12)

hb2 = axes[1].hexbin(xs2, ys2, gridsize=80, cmap="viridis", mincnt=1, bins="log")
vmin = min(hb1.get_array().min(), hb2.get_array().min())
vmax = max(hb1.get_array().max(), hb2.get_array().max()) *0.9
hb1.set_clim(vmin, vmax)
hb2.set_clim(vmin, vmax)
fig.subplots_adjust(right=0.88)
cbar_ax = fig.add_axes([0.87, 0.22, 0.018, 0.72])
fig.colorbar(hb1, cax=cbar_ax)
axes[1].set_xlabel("#Ground truth per subgraph", fontsize=12)
axes[1].set_ylabel(r"Dist. comp. per subgraph($\times 10^3$)", fontsize=12)
axes[1].tick_params(axis="both", labelsize=12)
axes[1].set_yticks([0,5, 10, 15])
axes[1].set_yticklabels(["0","5", "10", "15"])

axes[0].text(
    0.5,
    -0.2,
    "(a) SIFT100M",
    transform=axes[0].transAxes,
    ha="center",
    va="top",
    fontsize=12,
    fontweight="bold",
)
axes[1].text(
    0.5,
    -0.2,
    "(b) DEEP100M",
    transform=axes[1].transAxes,
    ha="center",
    va="top",
    fontsize=12,
    fontweight="bold",
)

fig.tight_layout(rect=[0, 0, 0.88, 1])
plt.savefig("/home/xuyifei/projects/bi_index/benchmark-python/search-adaptive.png", dpi=300, bbox_inches="tight")
plt.show()
