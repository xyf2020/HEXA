import matplotlib.pyplot as plt
import numpy as np

# ---------------------- 1. 整理两个子图的数据 ----------------------
# 子图1数据
# Mine (子图1)
mine1_recall = np.array([0.837759, 0.956943, 0.983966, 0.991695, 0.995504, 0.99796, 0.998801])
mine1_dist = np.array([245.332, 264.676, 283.882, 302.759, 322.128, 361.04, 419.801])

# Tagore (子图1)
tagore1_recall = np.array([0.612479, 0.820103, 0.901828, 0.961232, 0.980873, 0.991589, 0.995533, 0.997275, 0.99836])
tagore1_dist = np.array([187.801, 209.311, 228.816, 264.493, 298.376, 347.879, 396.489, 444.569, 507.997])

# 子图2数据
# Mine (子图2)
mine2_recall = np.array([0.732407, 0.919645, 0.967155, 0.983899, 0.99084, 0.996137, 0.99813, 0.998885])
mine2_dist = np.array([265.106, 293.863, 318.444, 341.766, 364.566, 409.603, 476.333, 585.46])

# Tagore (子图2)
tagore2_recall = np.array([0.509621, 0.850287, 0.927687, 0.956816, 0.975291, 0.986499, 0.990606, 0.993473, 0.994473, 0.994938])
tagore2_dist = np.array([190.508, 245.414, 288.496, 327.959, 384.192, 474.058, 560.859, 728.489, 889.679, 1045.61])

# ---------------------- 2. 转换为对数刻度（1-recall的log10值） ----------------------
mine1_x = -np.log10(1 - mine1_recall)
tagore1_x = -np.log10(1 - tagore1_recall)
mine2_x = -np.log10(1 - mine2_recall)
tagore2_x = -np.log10(1 - tagore2_recall)

# ---------------------- 3. 创建两个子图的布局 ----------------------
# 1行2列的子图，设置合适的总尺寸
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# ---------------------- 4. 绘制第一个子图 ----------------------
# 绘制曲线：保持原样式（Mine圆形标记，Tagore方形标记）
ax1.plot(mine1_x, mine1_dist, marker='o', linewidth=2, label='Mine', color='#1f77b4')
ax1.plot(tagore1_x, tagore1_dist, marker='s', linewidth=2, label='Tagore', color='#ff7f0e')

# 设置x轴刻度和标签（与原代码一致）
x_ticks = [1, 2, 3]
x_tick_labels = ['$1-10^{-1}$', '$1-10^{-2}$', '$1-10^{-3}$']
ax1.set_xticks(x_ticks)
ax1.set_xticklabels(x_tick_labels, fontsize=12)

# x轴范围限制（对应recall 0.9~0.999）
ax1.set_xlim(0.99, 3.01)
ax1.set_ylabel('average distance computation', fontsize=12)
ax1.set_xlabel('recall', fontsize=12)
# 修改第一个子图标题为 sift1m
ax1.set_title('sift1m', fontsize=14)
ax1.legend(fontsize=12)
ax1.grid(True, alpha=0.3)

# ---------------------- 5. 绘制第二个子图 ----------------------
# 绘制曲线：样式与第一个子图保持一致
ax2.plot(mine2_x, mine2_dist, marker='o', linewidth=2, label='Mine', color='#1f77b4')
ax2.plot(tagore2_x, tagore2_dist, marker='s', linewidth=2, label='Tagore', color='#ff7f0e')

# 统一x轴设置
ax2.set_xticks(x_ticks)
ax2.set_xticklabels(x_tick_labels, fontsize=12)
ax2.set_xlim(0.99, 3.01)
ax2.set_ylabel('average distance computation', fontsize=12)
ax2.set_xlabel('recall', fontsize=12)
# 修改第二个子图标题为 deep1m
ax2.set_title('deep1m', fontsize=14)
ax2.legend(fontsize=12)
ax2.grid(True, alpha=0.3)

# ---------------------- 6. 整体美化与保存 ----------------------
# 调整子图间距，避免重叠
plt.tight_layout()
# 保存图片（建议先保存再显示，避免显示后保存空白图）
plt.savefig("cmp_on_nsg.png", dpi=300, bbox_inches='tight')
# 显示图片
plt.show()