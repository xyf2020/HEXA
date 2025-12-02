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
    for name, values in data_subset:
        # 对数变换
        index_size_log = -np.log10(values[0])
        index_time_log = np.log10(values[1])
        if index_time_log < 0:
            index_time_log = abs(index_time_log)
        qps_vals = values[2:]
        transformed_data.append([name, index_size_log, index_time_log, *qps_vals])
    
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

def draw_multi_subplot_radar(all_data_groups, dimension_groups, figsize=(20, 15), subplot_cols=2):
    """
    绘制多子图雷达图
    :param all_data_groups: 数据集列表，每个元素是一组数据 [(Entity name, [values]), ...]
    :param dimensions: 维度轴名称列表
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
        ax.set_title(f'Group {i+1}', fontsize=14, fontweight='bold', pad=20)
    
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
    # 维度轴名称（全局统一）
    deep1b_dimensions = [
        'index size',
        'index time',
        'QPS|recall@1=0.7',
        'QPS|recall@10=0.85',
        'QPS|recall@100=0.9'
    ]
    bigann1b_dimensions = [
        'index size',
        'index time',
        'QPS|recall@1=0.7',
        'QPS|recall@10=0.85',
        'QPS|recall@100=0.9'
    ]
    dimension_groups=[
        deep1b_dimensions,
        bigann1b_dimensions
    ]
    
    # 第一组数据
    deepb1_data = [
        ('Scheme A', [0.005, 0.8, 0.85, 0.72, 0.91]),  # [index size, index time, QPS1, QPS2, QPS3]
        ('Scheme B', [0.012, 0.35, 0.78, 0.89, 0.65]),
        ('Scheme C', [0.008, 0.52, 0.92, 0.79, 0.83])
    ]
    
    # 第二组数据
    bigann1b_data = [
        ('Scheme D', [0.003, 0.68, 0.81, 0.85, 0.78]),  # [index size, index time, QPS1, QPS2, QPS3]
        ('Scheme E', [0.007, 0.42, 0.88, 0.75, 0.87]),
        ('Scheme F', [0.015, 0.28, 0.72, 0.91, 0.62])
    ]
    
    
    # 所有数据集组合
    all_data_groups = [deepb1_data, bigann1b_data]
    
    # 绘制多子图
    draw_multi_subplot_radar(
        all_data_groups=all_data_groups,
        dimension_groups=dimension_groups,
        figsize=(24, 12),
        subplot_cols=len(all_data_groups)  # 每行3个子图
    )