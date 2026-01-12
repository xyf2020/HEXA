import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

# -------------------------- 1. 全局设置 --------------------------
plt.rcParams['figure.figsize'] = (9.8, 3.9)       # 调整画布尺寸适配3个子图
plt.rcParams['axes.linewidth'] = 1.2          # 坐标轴线条粗细
plt.rcParams['font.size'] = 10                # 基础字体大小
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']  # 确保字体兼容

# -------------------------- 2. 准备三个数据集的雷达图数据 --------------------------
# 维度分类（自定义标签 X/Y/Z/W/V）
# construction time, index size, QPS|recall@1=0.9, QPS|recall@10=0.9, QPS|recall@100=0.9
categories = ['X', 'Y', 'Z', 'W', 'V']
N = len(categories)

method_labels = ["\\myMethod", "\\myMethod(Compressed)", "HNSW", "CAGRA", "Tagore"]
method_colors = plt.cm.tab10.colors[:5]

# 计算极坐标角度（闭合雷达图，整体旋转18°）
angles = [n / float(N) * 2 * np.pi for n in range(N)]
angle_offset = np.deg2rad(18)
angles = [a + angle_offset for a in angles]
angles += angles[:1]

bigann1b_methods = {
    "\\myMethod":           [2.49, 0.69 , 3.91, 3.77, 3.64],
    "\\myMethod(Compressed)": [2.40, 1.71 , 3.86, 3.66, 3.56 ],
    "HNSW":                 [0.42, 0.66 , 2.68, 2.50, 2.13 ],
    "CAGRA":                [1.66, 0.66 , 2.64 ,2.41, 2.03 ],
    "Tagore":               [1.86, 0.66 , 2.95 ,2.82 ,2.38 ],
}

deep1b_methods = {
    "\\myMethod":           [2.43 ,0.77 , 4.03 ,3.86 ,3.72 ],
    "\\myMethod(Compressed)": [2.38, 1.66 , 3.95 ,3.79 ,3.63 ],
    "HNSW":                 [0.70, 0.64 , 2.80 ,2.67 ,2.31 ],
    "CAGRA":                [1.68 ,0.64 , 2.64 ,2.54 ,2.30 ],
    "Tagore":               [1.85 ,0.64 , 2.93 ,2.80 ,2.52 ],
}

spacev1b_methods = {
    "\\myMethod":           [2.60 ,0.92 , 3.73 ,3.49 ,3.18 ],
    "\\myMethod(Compressed)": [2.50, 1.81 , 3.61 ,3.38 ,3.05 ],
    "HNSW":                 [0.50, 0.78 , 2.31 ,2.49 ,2.27 ],
    "CAGRA":                [1.69, 0.77 , 2.14 ,2.42 ,2.20 ],
    "Tagore":               [1.89, 0.78 , 2.43 ,2.58 ,2.40 ],
}

# -------------------------- 新增：数据归一化处理 --------------------------
# 1. 收集所有维度的数值，用于计算每个维度的全局最大值
all_dim_values = [[], [], [], [], []]  # 5个维度，每个维度存储所有数据集的所有方法值
for dataset in [bigann1b_methods, deep1b_methods, spacev1b_methods]:
    for method_values in dataset.values():
        for dim in range(5):  # 遍历5个维度
            all_dim_values[dim].append(method_values[dim])

# 2. 计算每个维度的最大值
dim_max_values = [max(values) for values in all_dim_values]
print("各维度最大值：", dim_max_values)  # 可选：打印最大值，验证归一化基准

# 3. 对每个数据集的每个方法进行归一化（值 / 对应维度最大值）
for dataset in [bigann1b_methods, deep1b_methods, spacev1b_methods]:
    for method in dataset:
        # 对5个维度值归一化
        normalized_values = [dataset[method][dim] / dim_max_values[dim] for dim in range(5)]
        # 闭合雷达图，添加第一个值作为最后一个值
        dataset[method] = normalized_values + [normalized_values[0]]

# -------------------------- 3. 封装雷达图绘制函数（避免重复代码） --------------------------
def plot_radar_subplot(ax, dataset_name, data_dict, angles, categories, colors, labels):
    """
    绘制单个雷达图子图
    :param ax: 子图的axes对象
    :param dataset_name: 数据集名称（子图标题）
    :param data_dict: 各方法数据字典
    :param angles: 极坐标角度
    :param categories: 维度分类（X/Y/Z/W/V）
    """
    for label, color in zip(labels, colors):
        values = data_dict[label]
        ax.plot(angles, values, color=color, linewidth=2)

    # 子图样式优化
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=10, fontweight='bold')
    ax.set_yticklabels([])  # 隐藏数值刻度标签
    ax.set_yticks(np.arange(0, 1.1, 0.2))  # 归一化后范围0-1，调整刻度间隔
    ax.set_rlim(0, 1)      # 归一化后数值范围改为0-1
    ax.grid(True, linestyle='--', alpha=0.7)
    
    # 关键修改1：删除雷达图最外圈黑色圆圈
    ax.spines['polar'].set_visible(False)
    
    # 关键修改2：子图标题放在下方（调整位置和对齐方式）
    ax.set_title(dataset_name, fontsize=10, fontweight='bold', 
                 y=-0.15, loc='center')  # y=-0.15 移到下方，loc=center居中

# -------------------------- 4. 创建3个子图布局并绘制 --------------------------
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, subplot_kw=dict(polar=True))

# 绘制每个子图
print(spacev1b_methods)
plot_radar_subplot(ax1, '(a) SPACEV1B', spacev1b_methods, angles, categories, method_colors, method_labels)
print(bigann1b_methods)
plot_radar_subplot(ax2, '(b) BigANN1B', bigann1b_methods, angles, categories, method_colors, method_labels)
print(deep1b_methods)
plot_radar_subplot(ax3, '(c) DEEP1B', deep1b_methods, angles, categories, method_colors, method_labels)

# -------------------------- 5. 全局图例设置（统一放在顶部） --------------------------
model_elems = [
    Line2D(
        [0], [0],
        linestyle='None',
        marker='p',
        markersize=8,
        markerfacecolor='none',
        markeredgecolor=method_colors[0],
        markeredgewidth=2,
        label=method_labels[0],
    ),
    Line2D(
        [0], [0],
        linestyle='None',
        marker='p',
        markersize=8,
        markerfacecolor='none',
        markeredgecolor=method_colors[1],
        markeredgewidth=2,
        label=method_labels[1],
    ),
    Line2D(
        [0], [0],
        linestyle='None',
        marker='p',
        markersize=8,
        markerfacecolor='none',
        markeredgecolor=method_colors[2],
        markeredgewidth=2,
        label=method_labels[2],
    ),
    Line2D(
        [0], [0],
        linestyle='None',
        marker='p',
        markersize=8,
        markerfacecolor='none',
        markeredgecolor=method_colors[3],
        markeredgewidth=2,
        label=method_labels[3],
    ),
    Line2D(
        [0], [0],
        linestyle='None',
        marker='p',
        markersize=8,
        markerfacecolor='none',
        markeredgecolor=method_colors[4],
        markeredgewidth=2,
        label=method_labels[4],
    ),
]
model_legend = fig.legend(
    handles=model_elems,
    loc='upper center',
    bbox_to_anchor=(0.5, 1.1),  # 调整垂直位置适配3子图
    frameon=True, shadow=False,
    # title='Methods',
    fontsize=10,
    ncol=5,
    handletextpad=0.3,
    columnspacing=2.0
)
model_legend.get_title().set_fontsize(10)
model_legend.get_title().set_fontweight('bold')
model_legend.get_title().set_ha('left')

# 关键修改3：恢复维度图例（不删除），适配新布局调整位置
dimension_elems = [
    Line2D([0], [0], color='none', label='X: Construction Time', marker='None'),
    Line2D([0], [0], color='none', label='Y: Index Size', marker='None'),
    Line2D([0], [0], color='none', label='Z: QPS(Recall@1=0.9)', marker='None'),
    Line2D([0], [0], color='none', label='W: QPS(Recall@10=0.9)', marker='None'),
    Line2D([0], [0], color='none', label='V: QPS(Recall@100=0.9)', marker='None')
]
dimension_legend = fig.legend(
    handles=dimension_elems,
    loc='upper center',
    bbox_to_anchor=(0.5, 1.03),  # 位于模型图例下方
    frameon=True, shadow=True,
    # title='Dimensions',
    fontsize=10,
    ncol=5,
    handletextpad=0.2,
    columnspacing=1.0,
)
# 加粗图例的XYZWV
for text in dimension_legend.get_texts():
    # 获取原文本内容
    original_text = text.get_text()
    # 拆分首字母和剩余内容
    first_char = original_text[0]
    rest_text = original_text[1:]
    # 设置文本：首字母加粗，其余保持原样
    # 使用matplotlib的mathtext语法（无需LaTeX环境）
    text.set_text(f'$\\bf{{{first_char}}}$' + rest_text)

dimension_legend.get_title().set_fontsize(10)
dimension_legend.get_title().set_fontweight('bold')
dimension_legend.get_title().set_ha('left')

# -------------------------- 6. 整体标题与布局 --------------------------
plt.tight_layout()
plt.subplots_adjust(top=0.85, bottom=0.2)  # 增加底部间距，避免标题被截断

# 保存图片（可选）
plt.savefig('radar.png', dpi=300, bbox_inches='tight')
plt.show()