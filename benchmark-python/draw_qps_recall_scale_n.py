import re
import math
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "font.size": 12,
        "axes.titlesize": 12,
        "axes.labelsize": 12,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
    }
)

hnsw_filename_sift100m = "/home/xuyifei/projects/bi_index/log/hnsw/sift100m_search_20260111144546.err.log"
hnsw_filename_sift1b = "/home/xuyifei/projects/bi_index/log/hnsw/sift1b_search_20251129172045.err.log"
def get_hnsw_res(filename):
    with open(filename, "r") as f:
        lines = f.readlines()
        res = {}
        for line in lines:
            match = re.match(
                r".*k=(\d+),.*QPS:\s*([\d.]+),\s*召回率@(\d+):\s*([\d.]+),.*",
                line,
            )
            if match:
                k, qps, _, recall = match.groups()
                k=int(k)
                if k not in res:
                    res[k]={
                        "QPS":[],
                        "recall":[]
                    }
                res[k]["QPS"].append(float(qps))
                res[k]["recall"].append(float(recall))
        return res[10]


hnsw_sift100m_data ={
    'QPS': [1379.35, 1307.66, 1296.57,  1228.23, 1195.3, 1203.11, 1195.26, 587.13, ], 
    'recall': [0.7024, 0.7825, 0.8206, 0.9231, 0.9501, 0.9641, 0.9788, 0.9873, ]
}
hnsw_sift1b_data={
    'QPS': [2061.03, 2022.84, 2046.58, 2028.31, 751.84, 571.88, 375.44, 283.8, 185.7, 141.28, 94.11, 72.35], 
    'recall': [0.2743, 0.3706, 0.4422, 0.5199, 0.7443, 0.8299, 0.8751, 0.9134, 0.9454, 0.9609, 0.9771, 0.9845]
}

final_sift1b_data = {
        "recall": [0.5292, 0.661, 0.7839, 0.806, 0.8807, 0.9067, 0.9134, 0.947, 0.9694, 0.9785, 0.9789, 0.979, 0.9794, 0.9825, 0.9829, 0.9835, 0.9847, 0.9852, 0.9856, 0.9861, 0.9864],
        "QPS": [13168.2, 12218.0, 10164.1, 9759.86, 9202.11, 7673.95, 5720.5, 4847.22, 3970.91, 3035.31, 2982.54, 2845.75, 2697.76, 2488.16, 2362.48, 2320.53, 2139.9, 2112.92, 2053.05, 1968.61, 1699.68]
      }

final_sift100m_data = {
    "recall":[0.747,0.7778,0.8643,0.9166,0.94,0.9658,0.98],
    "QPS":[50196,28533,18032,11045,9396,4248,3317]
}

for x in (hnsw_sift100m_data, hnsw_sift1b_data, final_sift100m_data, final_sift1b_data):
    assert(len(x["recall"]) == len(x["QPS"]))


def interpolate_value(xs, ys, x_target):
    if not xs or not ys:
        return None
    if len(xs) != len(ys):
        return None
    pairs = sorted(zip(xs, ys), key=lambda p: p[0])
    xs_sorted = [p[0] for p in pairs]
    ys_sorted = [p[1] for p in pairs]
    if x_target < xs_sorted[0] or x_target > xs_sorted[-1]:
        return None
    n = len(xs_sorted)
    for i in range(n - 1):
        x1 = xs_sorted[i]
        x2 = xs_sorted[i + 1]
        if x1 == x2:
            continue
        if (x1 <= x_target <= x2) or (x2 <= x_target <= x1):
            t = (x_target - x1) / (x2 - x1)
            return ys_sorted[i] + t * (ys_sorted[i + 1] - ys_sorted[i])
    return None


def add_vertical_ratio_markers(ax, x_positions, data_my, data_hnsw):
    for x_pos in x_positions:
        y_my = interpolate_value(data_my["recall"], data_my["QPS"], x_pos)
        y_hnsw = interpolate_value(data_hnsw["recall"], data_hnsw["QPS"], x_pos)
        if y_my is None or y_hnsw is None:
            continue
        y_low = min(y_my, y_hnsw)
        y_high = max(y_my, y_hnsw)
        y_mid = (y_low + y_high) / 2.0
        if y_low > 0.0 and y_high > 0.0:
            log_mid = (math.log10(y_low) + math.log10(y_high)) / 2.0
            y_mid = 10 ** log_mid
            log_low = math.log10(y_low)
            log_high = math.log10(y_high)
            gap = 0.12 * (log_high - log_low)
            log_gap_low = log_mid - gap / 2.0
            log_gap_high = log_mid + gap / 2.0
            y_gap_low = 10 ** log_gap_low
            y_gap_high = 10 ** log_gap_high
        else:
            span = y_high - y_low
            gap = 0.12 * span
            y_gap_low = y_mid - gap / 2.0
            y_gap_high = y_mid + gap / 2.0

        ax.annotate(
            "",
            xy=(x_pos, y_low),
            xytext=(x_pos, y_gap_low),
            arrowprops={
                "arrowstyle": "->",
                "color": "black",
                "linewidth": 1.0,
            },
        )
        ax.annotate(
            "",
            xy=(x_pos, y_high),
            xytext=(x_pos, y_gap_high),
            arrowprops={
                "arrowstyle": "->",
                "color": "black",
                "linewidth": 1.0,
            },
        )
        ratio = y_my / y_hnsw if y_hnsw != 0 else float("inf")
        ax.text(
            x_pos,
            y_mid,
            f"{ratio:.1f}x",
            ha="center",
            va="center",
        )


def plot_scale_n():
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.6))
    ax1, ax2 = axes

    ax1.plot(
        final_sift100m_data["recall"],
        final_sift100m_data["QPS"],
        label="HEXA",
        marker="o",
    )
    ax1.plot(
        hnsw_sift100m_data["recall"],
        hnsw_sift100m_data["QPS"],
        label="HNSW",
        marker="s",
    )
    ax1.set_yscale("log")
    ax1.set_xlim(0.7, 1.0)
    ax1.text(
        0.5,
        -0.2,
        "(a) BigANN100M",
        transform=ax1.transAxes,
        ha="center",
        va="top",
        fontweight="bold",
    )
    ax1.set_xlabel("Recall@10", fontsize=12, labelpad=-0.2)
    ax1.set_ylabel("QPS", fontsize=12, labelpad=-0.5)
    ax1.grid(True, axis="y")
    for x_pos in (0.8, 0.9, 0.95):
        ax1.axvline(x=x_pos, color="lightgray", linestyle="--", linewidth=0.8, zorder=0)

    ax2.plot(
        final_sift1b_data["recall"],
        final_sift1b_data["QPS"],
        label="HEXA",
        marker="o",
    )
    ax2.plot(
        hnsw_sift1b_data["recall"],
        hnsw_sift1b_data["QPS"],
        label="HNSW",
        marker="s",
    )
    ax2.set_yscale("log")
    ax2.set_xlim(0.7, 1.0)
    ax2.text(
        0.5,
        -0.2,
        "(b) BigANN1B",
        transform=ax2.transAxes,
        ha="center",
        va="top",
        fontweight="bold",
    )
    ax2.set_xlabel("Recall@10", fontsize=12, labelpad=-0.2)
    ax2.set_ylabel("QPS", fontsize=12, labelpad=-0.5)
    ax2.grid(True, axis="y")
    for x_pos in (0.8, 0.9, 0.95):
        ax2.axvline(x=x_pos, color="lightgray", linestyle="--", linewidth=0.8, zorder=0)

    x_marks = (0.8, 0.9, 0.95)
    add_vertical_ratio_markers(ax1, x_marks, final_sift100m_data, hnsw_sift100m_data)
    add_vertical_ratio_markers(ax2, x_marks, final_sift1b_data, hnsw_sift1b_data)

    all_qps = (
        final_sift100m_data["QPS"]
        + hnsw_sift100m_data["QPS"]
        + final_sift1b_data["QPS"]
        + hnsw_sift1b_data["QPS"]
    )
    y_min = min(all_qps)
    y_max = max(all_qps)
    y_min = y_min * 0.7
    y_max = y_max * 1.3
    ax1.set_ylim(y_min, y_max)
    ax2.set_ylim(y_min, y_max)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        framealpha=0.4,
        borderaxespad=0.05,
        handlelength=1.5,
    )

    plt.tight_layout(rect=(0, 0, 1, 0.97))
    plt.savefig("qps_recall_scale_n.png", dpi=300, bbox_inches="tight",pad_inches=0.05)
    plt.show()


if __name__ == "__main__":
    plot_scale_n()
