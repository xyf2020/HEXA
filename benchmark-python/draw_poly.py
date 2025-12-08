import matplotlib.pyplot as plt
import numpy as np
import math

# 设置全局字体（英文支持）
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

def draw_radar_subplot(ax, data_subset, dimensions, colors=None):
    """
    在指定的子图ax上绘制雷达图
    :param ax: 子图对象
    :param data_subset: 当前子图的数据集 [(Entity name, [values]), ...]
    :param dimensions: 维度轴名称列表
    :param colors: 颜色列表
    """
    n_dim = len(dimensions)
    
    # ------------------- 数据变换与归一化 -------------------
    transformed_data = []
    _min_index_size_log = 0
    _min_index_time_log = 0
    for name, values in data_subset:
        # 对数变换
        index_size_log = -(values[0])
        _min_index_size_log = min(_min_index_size_log,index_size_log)
        # print(values[0],index_size_log)
        index_time_log = -np.log2(values[1])
        _min_index_time_log=min(_min_index_time_log,index_time_log)
        qps_vals = values[2:]
        transformed_data.append([name, index_size_log, index_time_log, *qps_vals])
    for i in range(len(transformed_data)):
        transformed_data[i][1]+= 0-_min_index_size_log*1.2
        transformed_data[i][2]+=1-_min_index_time_log
    # 按轴归一化（除以最大值）
    for axis_idx in range(1, n_dim + 1):
        axis_values = [row[axis_idx] for row in transformed_data]
        axis_max = max(axis_values)
        if axis_max < 1e-8:
            normalized_axis = [0.5 for _ in axis_values]
        else:
            normalized_axis = [x / axis_max for x in axis_values]
        for i, val in enumerate(normalized_axis):
            transformed_data[i][axis_idx] = val
    normalized_data = [(row[0], row[1:]) for row in transformed_data]
    
    # ------------------- 绘制子图 -------------------
    angles = np.linspace(0, 2 * np.pi, n_dim, endpoint=False).tolist()
    angles += angles[:1]
    
    # 移除圆形边框
    ax.spines['polar'].set_visible(False)
    
    # 绘制轴线
    for angle in angles[:-1]:
        ax.plot([angle, angle], [0, 1.0], color='black', linewidth=1.2, alpha=0.7)
    
    # 绘制多边形
    if colors is None:
        colors = plt.cm.Set3(np.linspace(0, 1, len(data_subset)))
    
    for i, (entity_name, values) in enumerate(normalized_data):
        values_closed = values + values[:1]
        ax.plot(angles, values_closed, color=colors[i], linewidth=3, label=entity_name)
        ax.fill(angles, values_closed, color=colors[i], alpha=0.25)
    
    # ------------------- 子图样式配置 -------------------
    # 轴标签
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(dimensions, fontsize=10, fontweight='bold')
    for i, label in enumerate(ax.get_xticklabels()):
        label.set_rotation(angles[i] * 180 / np.pi + 90)
    
    # Y轴刻度
    ax.set_yticks(np.linspace(0, 1.0, 5))
    ax.set_yticklabels([f'{x:.1f}' for x in np.linspace(0, 1.0, 5)], fontsize=9)
    ax.set_rlabel_position(20)
    
    # 网格
    ax.grid(True, alpha=0.2, linestyle='--', linewidth=1.0)
    
    # 图例
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=8, frameon=True, shadow=True)

def draw_multi_subplot_radar(all_data_groups, dimension_groups, dataset_name_groups, figsize=(20, 15), subplot_cols=2):
    """
    绘制多子图雷达图
    :param all_data_groups: 数据集列表，每个元素是一组数据 [(Entity name, [values]), ...]
    :param dimension_groups: 每个子图的维度轴名称列表
    :param dataset_name_groups: 每个子图的数据集名称列表
    :param figsize: 大图尺寸
    :param subplot_cols: 子图列数
    """
    n_groups = len(all_data_groups)
    subplot_rows = math.ceil(n_groups / subplot_cols)  # 自动计算行数
    
    # 创建大图和子图网格
    fig, axes = plt.subplots(subplot_rows, subplot_cols, figsize=figsize, 
                             subplot_kw=dict(polar=True))
    axes = axes.flatten()  # 展平axes数组（适配单行/单列情况）
    
    # 为每个子图绘制数据
    for i, (data_group, ax) in enumerate(zip(all_data_groups, axes)):
        draw_radar_subplot(ax, data_group, dimension_groups[i])
        # 使用数据集名称作为子图标题
        ax.set_title(dataset_name_groups[i], fontsize=14, fontweight='bold', pad=20)
    
    # 隐藏多余的子图（如果有）
    for ax in axes[n_groups:]:
        ax.set_visible(False)
    
    # 大图标题
    # fig.suptitle('Multi-group Performance Comparison', fontsize=22, fontweight='bold', y=0.98)
    
    # 调整子图间距
    plt.tight_layout()
    plt.savefig("multi_subplot_radar.png", dpi=150, bbox_inches='tight')
    plt.show()

# ------------------- 示例：多组数据 -------------------
if __name__ == "__main__":
    # 维度轴名称（按数据集分组）
    spacev1b_dimensions = [
        '-index size',
        '-log2(index time)',
        'QPS|recall@1=0.7',
        'QPS|recall@10=0.85',
        'QPS|recall@100=0.9'
    ]
    bigann1b_dimensions = [
        '-index size',
        '-log2(index time)',
        'QPS|recall@1=0.95',
        'QPS|recall@10=0.95',
        'QPS|recall@100=0.95'
    ]
    dimension_groups=[
        spacev1b_dimensions,
        bigann1b_dimensions
    ]
    
    # 数据集名称列表
    dataset_name_groups = ["spacev1b","bigann1b"]
    
    # 第一组数据
    spacevb1_data  = [
        ('mine', [145441190492, 2517, 1693, 2240, 1314]),  # [index size, index time, QPS1, QPS2, QPS3]
        ('mine+cps', [79086629832, 2517+665, 1229, 1674, 959]),
        ('hnsw', [260235021782 - 100000000000, 318484, 158, 244, 168])
    ]
    # 第二组数据
    bigann1b_data = [
        ('mine', [175706279940, 2663,4729, 3772, 2492]),  # [index size, index time, QPS1, QPS2, QPS3]
        ('mine+cps', [93944304160, 574+2663, 4311, 3050, 1962]),
        ('hnsw', [312199238646 - 128000000000,128666, 282, 172, 76])
    ]
    
    # 所有数据集组合
    all_data_groups = [spacevb1_data, bigann1b_data]
    
    # 绘制多子图（传入dataset_name_groups参数）
    draw_multi_subplot_radar(
        all_data_groups=all_data_groups,
        dimension_groups=dimension_groups,
        dataset_name_groups=dataset_name_groups,  # 新增参数
        figsize=(24, 12),
        subplot_cols=len(all_data_groups)
    )