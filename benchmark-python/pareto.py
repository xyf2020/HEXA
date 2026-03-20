import matplotlib.pyplot as plt
import re
from matplotlib.ticker import ScalarFormatter, LogFormatter

def plot_pareto(ax, filename, title, show_ylabel=True):
    """
    封装绘图逻辑的函数，用于生成单个子图
    参数:
        ax: 子图的坐标轴对象
        filename: 日志文件路径
        title: 子图标题（将显示在子图下方）
    """
    # --- 1. 准备数据 ---
    with open(filename, 'r') as file:
        lines = file.readlines()

    data = []
    for l in lines:
        # 使用正则表达式提取所需数据
        match = re.match(r"Postlist_graph search. efSearch: (\d+), glook: (\d+), reach_limit: (\d+), time: (\d+\.?\d*) m?s, QPS: (\d+\.?\d*), recall@10 = (\d+\.\d+)", l)
        if match:
            efSearch, glook, reachLimit, time, QPS, recall = match.groups()
            data.append((float(recall), float(QPS) / 1e3))
    
    # --- 2. 分组数据 ---
    num_red_points = 7
    blue_data = data[:-num_red_points]
    red_data = data[-num_red_points:]

    # 过滤掉 recall 低于 0.7 的蓝色点
    blue_data = [x for x in blue_data if x[0] >= 0.7]

    # 分离x和y坐标
    blue_recall, blue_qps = zip(*blue_data) if blue_data else ([], [])
    red_recall, red_qps = zip(*red_data) if red_data else ([], [])

    # --- 3. 寻找红色节点中的帕累托最优解 ---
    def is_pareto_optimal(p1, points):
        p1_recall, p1_qps = p1
        for p2 in points:
            if p1 is p2:
                continue
            p2_recall, p2_qps = p2
            if p2_recall >= p1_recall and p2_qps >= p1_qps:
                return False
        return True

    pareto_points = [p for p in red_data if is_pareto_optimal(p, red_data)]
    pareto_points.sort(key=lambda x: x[0])
    pareto_recall, pareto_qps = zip(*pareto_points) if pareto_points else ([], [])

    # --- 4. 绘制图表 ---
    # 绘制蓝色散点（大部分数据）
    scatter1 = ax.scatter(blue_recall, blue_qps, c='blue', label='Random', alpha=0.7, s=25)
    # 绘制红色散点（最后7行数据）
    scatter2 = ax.scatter(red_recall, red_qps, c='red', label='Recommended', alpha=0.9, s=35, edgecolors='black')
    # 绘制帕累托前沿（红色虚线）
    if pareto_points:
        ax.plot(pareto_recall, pareto_qps, 'r--', linewidth=2)

    # --- 5. 美化图表 ---
    ax.set_xlabel('Recall@10', fontsize=12,labelpad=-0.5)
    if show_ylabel:
        ax.set_ylabel(r'QPS ($10^3$)', fontsize=12,labelpad=-0.0)
    ax.set_xlim(0.7, 1.0)
    # 注释掉子图各自的图例，改用全局图例
    # ax.legend(fontsize=10)

    # 设置Y轴为对数刻度
    ax.set_yscale('log')
    ax.yaxis.set_major_locator(plt.LogLocator(base=10.0, numticks=10))
    ax.yaxis.set_minor_locator(plt.LogLocator(base=10.0, subs='auto', numticks=100))
    ax.yaxis.set_major_formatter(LogFormatter(base=10.0, labelOnlyBase=False))
    ax.yaxis.set_minor_formatter(ScalarFormatter())

    # 设置子图标题在下方并加粗
    ax.set_title(title, fontsize=12, y=-0.31, fontweight='bold')  # fontweight='bold' 实现加粗

# --- 主程序 ---
# 定义两个文件的路径
file1 = "/home/xuyifei/projects/bi_index/log/final/sift100m_search_20260104181444.log"
file2 = "/home/xuyifei/projects/bi_index/log/final/deep100m_search_20260104194643.log"

# 创建1行2列的子图布局
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(4.6, 2.9))  # 宽度加倍，高度保持不变
fig.subplots_adjust(wspace=0.0)

# 绘制第一个子图（SIFT100M）
plot_pareto(ax1, file1, '(a) SIFT100M', show_ylabel=True)
# 绘制第二个子图（DEEP100M）
plot_pareto(ax2, file2, '(b) DEEP100M', show_ylabel=False)

# 添加全局共用图例，放在图表最上方中间位置
handles, labels = ax1.get_legend_handles_labels()  # 获取图例的手柄和标签
fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 1.07), ncol=2, fontsize=12)

# 调整整体布局，避免标题/标签重叠（增加顶部间距以容纳图例）
plt.tight_layout(rect=[0, 0, 1, 0.98])  # rect参数缩小顶部区域，给图例留空间

# 保存图表（高分辨率）
plt.savefig("pareto.png", dpi=300, bbox_inches='tight',pad_inches=0.04)  # bbox_inches='tight' 防止标题被裁剪

# 显示图表
plt.show()
