import os
import json

import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter


def load_main_result(path):
    with open(path, "r") as f:
        return json.load(f)


def interpolate_qps_at_recall(recalls, qps_values, target_recall):
    if not recalls or not qps_values:
        return None
    if len(recalls) != len(qps_values):
        return None
    pairs = sorted(zip(recalls, qps_values), key=lambda x: x[0])
    xs = [p[0] for p in pairs]
    ys = [p[1] for p in pairs]
    if target_recall < xs[0] or target_recall > xs[-1]:
        return None
    n = len(xs)
    for i in range(n - 1):
        x1 = xs[i]
        x2 = xs[i + 1]
        if x1 == x2:
            continue
        if (x1 <= target_recall <= x2) or (x2 <= target_recall <= x1):
            t = (target_recall - x1) / (x2 - x1)
            return ys[i] + t * (ys[i + 1] - ys[i])
    return None


def get_axes_grid(n_rows, n_cols, figsize):
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    if n_rows == 1 and n_cols == 1:
        grid = [[axes]]
    elif n_rows == 1:
        grid = [axes]
    elif n_cols == 1:
        grid = [[ax] for ax in axes]
    else:
        grid = axes
    return fig, grid


def plot_from_main_result(data):
    datasets = list(data.keys())
    if not datasets:
        return

    xlim_config = {
        "spacev1b": (0.7, 1.0),
        "bigann1b": (0.7, 1.0),
        "ssnpp1b": (0.0, 0.7),
        "deep1b": (0.7, 1.0),
    }

    all_k_values = set()
    for ds in datasets:
        all_k_values.update(int(k) for k in data[ds].keys())
    k_values = sorted(all_k_values)

    n_cols = len(datasets)
    n_rows = len(k_values)
    fig, axes = get_axes_grid(n_rows, n_cols, figsize=(4.0 * n_rows, 2.0 * n_cols))
    fig.subplots_adjust(hspace=0.6)
    letters = "abcdefghijklmnopqrstuvwxyz"

    colors = plt.cm.tab10.colors
    preferred_order = [
        "HEXA",
        "HEXA(Compressed)",
        "HNSW",
        "CAGRA",
        "Tagore",
    ]

    interp_results = {}

    for i_ds, dataset in enumerate(datasets):
        ds_data = data[dataset]
        for j_k, k_val in enumerate(k_values):
            ax = axes[j_k][i_ds]
            k_str = str(k_val)
            if k_str not in ds_data:
                ax.set_visible(False)
                continue

            methods_dict = ds_data[k_str]
            methods = list(methods_dict.keys())

            ordered_methods = []
            for name in preferred_order:
                if name in methods:
                    ordered_methods.append(name)
            # for m in methods:
            #     if m not in ordered_methods:
            #         ordered_methods.append(m)

            min_qps = None
            for mi, method in enumerate(ordered_methods):
                points = methods_dict.get(method, None)
                if not points:
                    continue
                xs = points["recall"]
                ys = points["QPS"]

                if dataset != "ssnpp1b":
                    qps_at_target = interpolate_qps_at_recall(xs, ys, 0.9)
                    if qps_at_target is not None:
                        ds_res = interp_results.setdefault(dataset, {})
                        k_res = ds_res.setdefault(k_val, {})
                        k_res[method] = qps_at_target

                n_points = len(xs)
                if n_points > 15:
                    step = (n_points - 1) / 14.0
                    indices = []
                    for i_idx in range(15):
                        idx = int(round(i_idx * step))
                        if idx < 0:
                            idx = 0
                        if idx >= n_points:
                            idx = n_points - 1
                        if not indices or idx != indices[-1]:
                            indices.append(idx)
                    if indices[-1] != n_points - 1:
                        indices[-1] = n_points - 1
                    xs = [xs[i] for i in indices]
                    ys = [ys[i] for i in indices]

                # points_sorted = sorted(points, key=lambda x: x["recall"])
                # xs = [p["recall"] for p in points_sorted]
                # ys = [p["QPS"] for p in points_sorted]
                if not xs or not ys:
                    continue
                local_min = min(ys)
                min_qps = local_min if min_qps is None else min(min_qps, local_min)

                ax.plot(
                    xs,
                    ys,
                    label=method,
                    color=colors[mi % len(colors)],
                    linewidth=1.8,
                    antialiased=True,
                    solid_capstyle="round",
                    solid_joinstyle="round",
                )
            dataset_name = {
                "spacev1b": "SPACEV1B",
                "bigann1b": "BigANN1B",
                "ssnpp1b": "SSNPP1B",
                "deep1b": "DEEP1B",
            }[dataset]
            idx_flat = j_k * n_cols + i_ds
            letter = letters[idx_flat]
            title_text = f"({letter}) {dataset_name}, K={k_val}"

            ax.set_title("")
            ax.set_xlabel(f"Recall@{k_val}")
            ax.set_ylabel("QPS")
            ax.set_yscale("log")
            if dataset in xlim_config:
                xmin, xmax = xlim_config[dataset]
                ax.set_xlim(xmin, xmax)
            if min_qps is not None and min_qps > 0:
                ax.set_ylim(bottom=max(min_qps * 0.8, 1e-2))

            ax.yaxis.set_major_locator(LogLocator(base=10.0))
            ax.yaxis.set_minor_locator(LogLocator(base=10.0, subs=[]))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.grid(True, which="major")
            ax.text(
                0.5,
                -0.3,
                title_text,
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=10,
                fontweight="bold",
            )

    handles = []
    labels = []
    for row in axes:
        for ax in row:
            h, l = ax.get_legend_handles_labels()
            for hh, ll in zip(h, l):
                if ll not in labels:
                    handles.append(hh)
                    labels.append(ll)
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=len(labels),
            framealpha=0.4,
            bbox_to_anchor=(0.5, 0.925),
            fontsize=10,
            prop={"weight": "bold"},
        )

    if interp_results:
        for dataset in sorted(interp_results.keys()):
            ds_res = interp_results[dataset]
            all_k = sorted(ds_res.keys())
            all_methods = []
            for name in preferred_order:
                for k_val in all_k:
                    if name in ds_res[k_val]:
                        all_methods.append(name)
                        break

            print("")
            print(f"Dataset: {dataset}")
            header = ["Method"] + [f"K={k_val}" for k_val in all_k]
            print("\t".join(header))
            for method in all_methods:
                row = [method]
                for k_val in all_k:
                    qps_value = ds_res.get(k_val, {}).get(method, None)
                    if qps_value is None:
                        row.append("-")
                    else:
                        row.append(f"{qps_value:.4f}")
                print("\t".join(row))

    plt.tight_layout(rect=(0, 0, 1, 0.9))
    base_dir = os.path.dirname(os.path.abspath(__file__))
    out_path = os.path.join(base_dir, "plot_main_result.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.07)
    plt.show()


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    json_path = os.path.join(base_dir, "main_result2.json")
    data = load_main_result(json_path)
    plot_from_main_result(data)


if __name__ == "__main__":
    main()
