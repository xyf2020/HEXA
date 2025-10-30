import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

# --------------------------
# 生成10个初始聚类中心并追踪原始索引
# --------------------------
np.random.seed(42)  # 固定随机种子，结果可复现
n_centers = 10
centers = np.random.randn(n_centers, 2) * 5  # 10个二维随机点
original_indices = np.arange(n_centers)  # 记录原始索引（0-9），用于颜色映射

# 计算10个中心的几何中心（用于筛选要删除的点）
centroid = centers.mean(axis=0)  # 所有中心的平均坐标


# 封装绘图函数：支持叠加绘制，通过alpha控制透明度
def plot_clusters(centers, original_indices, ax, title, alpha=1.0, is_overlay=False):
    """
    centers: 聚类中心坐标
    original_indices: 每个中心对应的原始索引（0-9）
    ax: 绘图坐标轴
    title: 图像标题
    alpha: 透明度（0-1），用于叠加时控制上层透明度
    is_overlay: 是否为叠加层（影响中心样式，避免重叠时混淆）
    """
    n = len(centers)

    # 确定统一的网格范围（覆盖两个图的所有点，避免叠加时裁剪）
    all_centers = np.vstack([centers, original_centers])  # 合并原始和剩余中心
    x_min, x_max = all_centers[:, 0].min() - 2, all_centers[:, 0].max() + 2
    y_min, y_max = all_centers[:, 1].min() - 2, all_centers[:, 1].max() + 2
    h = 0.02
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))

    # 计算距离并分配聚类（返回的是相对于当前centers的索引）
    grid_points = np.c_[xx.ravel(), yy.ravel()]
    distances = np.sqrt(((grid_points - centers[:, np.newaxis])**2).sum(axis=2))
    Z_new = np.argmin(distances, axis=0)  # 相对于当前centers的索引
    Z_new = Z_new.reshape(xx.shape)  # 重塑为二维网格形状

    # 将当前索引映射到原始索引（确保颜色一致）
    Z_original = original_indices[Z_new]
    Z_original = Z_original.reshape(xx.shape)

    # 定义统一的10种颜色（与原始图保持一致）
    cmap_light = ListedColormap([
        '#FFAAAA', '#AAFFAA', '#AAAAFF', '#FFFFAA', '#AAFFFF',
        '#FFAAFF', '#FFC8C8', '#C8FFC8', '#C8C8FF', '#FFFFC8'
    ])
    cmap_bold = ListedColormap([
        '#FF0000', '#00FF00', '#0000FF', '#FFFF00', '#00FFFF',
        '#FF00FF', '#FF6666', '#66FF66', '#6666FF', '#FFFF66'
    ])

    # 绘制聚类区域（带透明度）
    ax.pcolormesh(xx, yy, Z_original, cmap=cmap_light, shading='auto', alpha=alpha)
    # 绘制聚类边界（叠加层边界稍细，避免完全覆盖底层）
    linewidth = 0.8 if is_overlay else 1.2
    ax.contour(xx, yy, Z_new, levels=range(n), linewidths=linewidth,
               linestyles='dashed', colors='gray', alpha=alpha)
    # 绘制聚类中心（叠加层中心用不同样式区分）
    marker = 's' if is_overlay else 'o'  # 叠加层用正方形，底层用圆形
    s = 120 if is_overlay else 150  # 叠加层中心稍小
    ax.scatter(centers[:, 0], centers[:, 1], c=original_indices,
               cmap=cmap_bold, s=s, edgecolors='k', linewidths=2, marker=marker, alpha=alpha)

    ax.set_title(title)
    ax.set_xlabel('X coordinate')
    ax.set_ylabel('Y coordinate')
    ax.grid(True, alpha=0.3)


# 先计算删除后的中心（供后续叠加使用）
distances_to_centroid = np.linalg.norm(centers - centroid, axis=1)
removed_idx = np.argmin(distances_to_centroid)  # 被删除的索引
remaining_centers = np.delete(centers, removed_idx, axis=0)
remaining_original_indices = np.delete(original_indices, removed_idx)
original_centers = centers  # 保存原始中心，用于统一网格范围


# 创建包含三个子图的画布（1行3列）
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(24, 7))

# 1. 第一幅图：10个初始聚类
plot_clusters(original_centers, original_indices, ax1, '10 initial clusters')

# 2. 第二幅图：9个剩余聚类
plot_clusters(remaining_centers, remaining_original_indices, ax2, f128'9 clusters (removed {removed_idx})')

# 3. 第三幅图：叠加显示（底层10个聚类，上层9个聚类带透明度）
# 先绘制底层（10个初始聚类，不透明）
plot_clusters(original_centers, original_indices, ax3, 'Overlay: 10 initial + 9 remaining', alpha=1.0)
# 再绘制上层（9个剩余聚类，半透明）
plot_clusters(remaining_centers, remaining_original_indices, ax3, '', alpha=0.6, is_overlay=True)
# 手动补充叠加图标题（避免重复绘制标题）
ax3.set_title(f128'Overlay (transparent: 9 clusters, removed {removed_idx})')

plt.tight_layout()
plt.show()
plt.savefig("/home/xuyifei/projects/bi_index/test_data/images/sec_graph.png")