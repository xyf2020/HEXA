import re
import pandas as pd
import matplotlib.pyplot as plt

def parse_hnsw(log_name):
    # 按行分割日志
    with open(log_name,"r") as f:
        logs = f.read()
    log_lines = logs.split("\n")

    # 定义正则表达式（精准匹配目标字段）
    pattern = r"k=(\d+).*QPS: (\d+\.\d+).*召回率@\d+: (\d+\.\d+)"

    # 存储提取结果
    results = []

    # 遍历每一行日志，提取数据
    for line in log_lines:
        # 只处理包含实验配置的行（过滤参数行和操作类型行）
        if "配置" in line and "k=" in line and "QPS:" in line and "召回率" in line:
            match = re.search(pattern, line)
            if match:
                k = int(match.group(1))          # K值（转为整数）
                qps = float(match.group(2))      # QPS值（转为浮点数）
                recall = float(match.group(3))   # 召回率（转为浮点数）
                results.append({
                    "method": "hnsw",
                    "K": k,
                    "QPS": qps,
                    "recall": recall
                })
    return results

def parse_final(log_name):
    with open(log_name,"r") as f:
        logs = f.read()
    # 按行分割日志
    log_lines = logs.split("\n")

    # 定义正则表达式：匹配搜索结果行（提取搜索方式、efSearch、glook、QPS、K、召回率）
    search_pattern = r"(\w+_?\w+) search\. efSearch: (\d+), glook: (\d+), time: .*?, QPS: (\d+\.?\d*), recall@(\d+) = (\d+\.?\d*)"

    # 存储提取结果
    results = []

    # 当前索引类型（原始/压缩），初始为None
    current_index_type = None

    # 遍历每一行日志
    for line in log_lines:
        line = line.strip()  # 去除前后空白（处理空行和缩进）

        # 识别索引类型（原始索引/压缩索引）
        if "searching using original index" in line:
            current_index_type = "original index"
        elif "searching using compressed index" in line:
            current_index_type = "compressed index"

        # 匹配搜索结果行（只处理有效数据行）
        match = re.search(search_pattern, line)
        if match and current_index_type:
            # 提取各字段
            search_method = match.group(1)  # 搜索方式：Graph / Postlist_graph
            ef_search = int(match.group(2))  # efSearch参数
            glook = int(match.group(3))      # glook参数
            qps = float(match.group(4))      # QPS值
            k = int(match.group(5))          # K值（recall@K中的K）
            recall = float(match.group(6))   # 召回率

            # 组合方法名称（四种方法）
            method_name = f"final + {current_index_type} + {search_method}"

            # 添加到结果列表
            results.append({
                "method": method_name,
                "K": k,
                "QPS": qps,
                "recall": recall
            })
    return results

def pareto(points):
    pts = sorted(points, key=lambda x: (-x[0], -x[1]))
    res = []
    best_qps = -1.0
    for r, q in pts:
        if q > best_qps:
            res.append((r, q))
            best_qps = q
    return sorted(res, key=lambda x: x[0])


log_path = {
    "deep1b": {
        "final": [
            "/home/xuyifei/projects/bi_index/log/final/spacev1b_search_20251120114818.log",
            "/home/xuyifei/projects/bi_index/log/final/spacev1b_search_20251120142811.log",
            "/home/xuyifei/projects/bi_index/log/final/spacev1b_search_20251120150935.log",
            "/home/xuyifei/projects/bi_index/log/final/spacev1b_search_20251120155540.log",
            "/home/xuyifei/projects/bi_index/log/final/spacev1b_search_20251120211343.log"
        ],
        "hnsw": [
            "/home/xuyifei/projects/bi_index/log/hnsw/spacev1b_search_20251120050739.err.log"
        ]
    },
    "bigann1b":{
        "final":[
            "/home/xuyifei/projects/bi_index/log/final/sift1b_search_20251202161349.log"
        ],
        "hnsw":[
            "/home/xuyifei/projects/bi_index/log/hnsw/sift1b_search_20251129172045.err.log"
        ]
    }
}
ks=[1,10,100]

# final_result=parse_final("/home/xuyifei/projects/bi_index/log/final/spacev1b_search_20251120114818.log")
# final_result+=parse_final("/home/xuyifei/projects/bi_index/log/final/spacev1b_search_20251120142811.log")
# final_result+=parse_final("/home/xuyifei/projects/bi_index/log/final/spacev1b_search_20251120150935.log")
# final_result+=parse_final("/home/xuyifei/projects/bi_index/log/final/spacev1b_search_20251120155540.log")
# final_result+=parse_final("/home/xuyifei/projects/bi_index/log/final/spacev1b_search_20251120211343.log")
# hnsw_result=parse_hnsw("/home/xuyifei/projects/bi_index/log/hnsw/spacev1b_search_20251120050739.err.log")

n = len(ks)
fig, axes = plt.subplots(len(log_path), n if n > 0 else 1, figsize=(6 * (n if n > 0 else 1), 8))
for i_dataset,dataset in enumerate(log_path.keys()):
    all_results=[]
    for mth in log_path[dataset]:
        if mth=="final":
            for x in log_path[dataset][mth]:
                all_results+=parse_final(x)
        elif mth=="hnsw":
            for x in log_path[dataset][mth]:
                all_results+=parse_hnsw(x)
        else:
            print("Err methods: ",mth)

    df = pd.DataFrame(all_results)

    methods = sorted(df["method"].unique())
    colors = plt.cm.tab10.colors

    pareto_rows = []
    for k in ks:
        for m in methods:
            sub = df[(df["K"] == k) & (df["method"] == m)]
            if sub.empty:
                continue
            pts = list(zip(sub["recall"].tolist(), sub["QPS"].tolist()))
            frontier = pareto(pts)
            for r, q in frontier:
                pareto_rows.append({"method": m, "K": k, "recall": r, "QPS": q})
    pareto_df = pd.DataFrame(pareto_rows)
    print(pareto_df.to_string(index=False))
    # if n == 1:
    #     axes = [[axes[0]], [axes[1]]]

    for i, k in enumerate(ks):
        # ax_lin = axes[0][i]
        min_qps = None
        for mi, m in enumerate(methods):
            sub = df[(df["K"] == k) & (df["method"] == m)]
            if sub.empty:
                continue
            pts = list(zip(sub["recall"].tolist(), sub["QPS"].tolist()))
            frontier = pareto(pts)
            if not frontier:
                continue
            xs = [x for x, _ in frontier]
            ys = [y for _, y in frontier]
            if len(ys) > 0:
                tmin = min(ys)
                min_qps = tmin if min_qps is None else min(min_qps, tmin)
        #     ax_lin.plot(xs, ys, label=m, color=colors[mi % len(colors)], linewidth=1.8, antialiased=True, solid_capstyle="round", solid_joinstyle="round")
        # ax_lin.set_title(f"K={k}")
        # ax_lin.set_xlabel("recall")
        # ax_lin.set_ylabel("QPS")
        # ax_lin.set_xlim(0.5, 1.0)
        # ax_lin.set_ylim(bottom=0)
        # ax_lin.legend(framealpha=0.4)
        # ax_lin.grid(True)

        ax_log = axes[i_dataset][i]
        for mi, m in enumerate(methods):
            sub = df[(df["K"] == k) & (df["method"] == m)]
            if sub.empty:
                continue
            pts = list(zip(sub["recall"].tolist(), sub["QPS"].tolist()))
            frontier = pareto(pts)
            if not frontier:
                continue
            xs = [x for x, _ in frontier]
            ys = [y for _, y in frontier]
            ax_log.plot(xs, ys, label=m, color=colors[mi % len(colors)], linewidth=1.8, antialiased=True, solid_capstyle="round", solid_joinstyle="round")
        ax_log.set_title(f"{dataset}")
        ax_log.set_xlabel(f"recall@{k}")
        ax_log.set_ylabel("QPS")
        ax_log.set_xlim(0.5, 1.0)
        ax_log.set_yscale("log")
        if min_qps is not None and min_qps > 0:
            ax_log.set_ylim(bottom=max(min_qps * 0.8, 1e-2))
        ax_log.legend(framealpha=0.4)
        ax_log.grid(True, which="both")

plt.tight_layout()
plt.savefig("/home/xuyifei/projects/bi_index/benchmark-python/plot1.png", dpi=200, bbox_inches="tight")
plt.show()

anchors = [
    { # K:recall
        1:0.7,
        10:0.85,
        100:0.9
    },
    {
        1:0.95,
        10:0.95,
        100:0.95
    }
]
