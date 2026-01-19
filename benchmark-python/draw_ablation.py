data = {
    "(a) BigANN1B":{
        "\\myMethod":{
            "recall": [0.50181, 0.57475, 0.68418, 0.73853, 0.80219, 0.86818, 0.87616, 0.9179, 0.95679, 0.95734, 0.96755, 0.96971, 0.96986, 0.97254, 0.97403, 0.97624, 0.97988, 0.98039, 0.98058, 0.98082, 0.98727, 0.9901],
            "QPS": [12660.5, 12259.7, 9161.59, 8649.94, 8290.82, 6840.75, 5642.52, 3840.21, 2884.02, 2853.4, 2489.91, 2282.96, 2202.92, 1932.14, 1867.87, 1834.48, 1612.58, 1406.14, 1393.5, 1291.25, 1079.68, 863.765]
        },
        "wo_graph_selection":{
            "recall": [0.54011, 0.57636, 0.74085, 0.80388, 0.87024, 0.87759, 0.92567, 0.95817, 0.96342, 0.97042, 0.9706, 0.97631, 0.97719, 0.97726, 0.97753, 0.981, 0.98132, 0.98145, 0.98153, 0.9856, 0.99002, 0.99057],
            "QPS": [11962.5, 10727.4, 7750.77, 7280.9, 6093.05, 4214.71, 3600.17, 2310.41, 1991.15, 1892.27, 1723.84, 1674.98, 1612.87, 1581.44, 1432.44, 1400.68, 1245.82, 1176.21, 1163.15, 989.13, 781.949, 725.621]
        },
        "wo_entry":{
            "recall": [0.68356, 0.81013, 0.87021, 0.88368, 0.92936, 0.96502, 0.96241, 0.97186, 0.96339, 0.97267, 0.97648, 0.97142, 0.9767, 0.98051, 0.97792, 0.98312, 0.9845, 0.98571, 0.98651],    
            "QPS": [6462.08, 5747.20, 4955.61, 4583.33, 3604.30, 2255.17, 2409.01, 1793.36, 2275.24, 1779.82, 1675.08, 1829.91, 1612.07, 1256.68, 1288.11, 1141.07, 944.10, 800.096, 689.714]
        }
    },
    "(b) DEEP1B":{
        "\\myMethod":{
            "recall": [0.69794, 0.76326, 0.82259, 0.88317, 0.88956, 0.93352, 0.96554, 0.96594, 0.97054, 0.9757, 0.9759, 0.98021, 0.98051, 0.98075, 0.98225, 0.98408, 0.98449, 0.98625, 0.9863],
            "QPS": [12540.7, 11713.8, 9606.71, 7723.27, 6433.64, 5017.35, 2964.31, 2857.33, 2639.1, 2305.32, 2192.25, 1981.71, 1903.29, 1844.08, 1606.05, 1582.51, 1441.37, 1316.82, 1196.22]
        },
        "wo_graph_selection":{
            "recall": [0.68189, 0.73996, 0.7855, 0.84141, 0.92078, 0.92953, 0.93319, 0.93414, 0.93624, 0.93655, 0.94062, 0.94903],
            "QPS": [9705.11, 8470.77, 6954.13, 4681.27, 2206.18, 1894.55, 1637.44, 1541.48, 1395.12, 1197.24, 856.353, 831.786]
        },
        "wo_entry":{
            "recall": [0.6944,  0.76265,  0.81852,  0.88477,  0.92936,  0.96905,  0.9605,  0.97438,  0.9649,  0.96941,  0.97785,  0.98007,  0.9743,  0.98318,  0.98706,  0.98358],
            "QPS": [9505.58, 9054.32, 8411.26, 6613.05, 4270.00, 2329.86, 2493.47, 1750.53, 2417.14, 2066.44, 1654.66, 1466.17, 1887.39, 1412.88, 1035.17, 1167.32]
        }
    }
}

import matplotlib.pyplot as plt

plt.rcParams["font.size"] = 12


def plot_ablation():
    datasets = ["(a) BigANN1B", "(b) DEEP1B"]
    methods = [
        "\\myMethod",
        "wo_graph_selection",
        "wo_entry",
    ]
    labels = [
        "\\myMethod",
        "w/o Graph Selection",
        "w/o Entry Selection",
    ]
    colors = ["tab:blue", "tab:orange", "tab:green"]
    markers = ["o", "s", "^"]

    fig, axes = plt.subplots(1, 2, figsize=(7,4.2), sharey=True)

    for ax, dataset in zip(axes, datasets):
        for method, label, color, marker in zip(methods, labels, colors, markers):
            recalls = data[dataset][method]["recall"]
            qps = data[dataset][method]["QPS"]
            paired = sorted(zip(recalls, qps), key=lambda x: x[0])
            recalls, qps = zip(*paired)
            ax.plot(
                recalls,
                qps,
                label=label,
                color=color,
                # marker=marker,
                linewidth=1.5,
                markersize=4,
            )
        ax.set_xlim(0.7, 1.0)
        ax.set_xlabel("Recall@10", labelpad=6)
        ax.set_title(dataset, y=-0.45, fontweight="bold")

    for ax in axes:
        ax.set_yscale("log", base=10)
        ax.set_ylabel("QPS")
        ax.tick_params(axis="y", labelleft=True)

    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        ncol=len(methods),
        bbox_to_anchor=(0.5, 1.0),
    )

    plt.tight_layout(rect=[0, 0.03, 1, 0.92])
    plt.savefig("ablation.png", bbox_inches="tight", pad_inches=0.02)
    plt.show()

if __name__ == "__main__":
    plot_ablation()
