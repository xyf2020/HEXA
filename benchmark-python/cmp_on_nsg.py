import matplotlib.pyplot as plt
import numpy as np

fig_size=(7.0,3.8)

# ---------------------- 1. 整理数据 ----------------------
# 第一个图（sift1m）数据
mine1_recall = np.array([0.837759, 0.956943, 0.983966, 0.991695, 0.995504, 0.99796, 0.998801])
mine1_dist = np.array([245.332, 264.676, 283.882, 302.759, 322.128, 361.04, 419.801])
tagore1_recall = np.array([0.612479, 0.820103, 0.901828, 0.961232, 0.980873, 0.991589, 0.995533, 0.997275, 0.99836])
tagore1_dist = np.array([187.801, 209.311, 228.816, 264.493, 298.376, 347.879, 396.489, 444.569, 507.997])

# 第二个图（deep1m）数据
mine2_recall = np.array([0.732407, 0.919645, 0.967155, 0.983899, 0.99084, 0.996137, 0.99813, 0.998885])
mine2_dist = np.array([265.106, 293.863, 318.444, 341.766, 364.566, 409.603, 476.333, 585.46])
tagore2_recall = np.array([0.509621, 0.850287, 0.927687, 0.956816, 0.975291, 0.986499, 0.990606, 0.993473, 0.994473, 0.994938])
tagore2_dist = np.array([190.508, 245.414, 288.496, 327.959, 384.192, 474.058, 560.859, 728.489, 889.679, 1045.61])

# ---------------------- 2. 转换为对数刻度（1-recall的log10值） ----------------------
mine1_x = -np.log10(1 - mine1_recall)
tagore1_x = -np.log10(1 - tagore1_recall)
mine2_x = -np.log10(1 - mine2_recall)
tagore2_x = -np.log10(1 - tagore2_recall)

mine1_dist /=100
tagore1_dist/=100
mine2_dist /=100
tagore2_dist /=100

# ---------------------- 3. 绘制包含两个子图的图片（sift1m与deep1m） ----------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=fig_size)
x_ticks = [1, 2, 3]
x_tick_labels = ['$1-10^{-1}$', '$1-10^{-2}$', '$1-10^{-3}$']

ax1.plot(mine1_x, mine1_dist,  linewidth=2, label='Mine', color='#1f77b4')
ax1.plot(tagore1_x, tagore1_dist,  linewidth=2, label='Tagore-NSG', color='#ff7f0e')
ax1.set_xticks(x_ticks)
ax1.set_xticklabels(x_tick_labels, fontsize=10)
ax1.set_xlim(0.99, 3.01)
ax1.set_ylabel(r'#Computation ($\times 10^2$)', fontsize=12,labelpad=2)
ax1.set_xlabel('Recall@1', fontsize=12)
ax1.grid(True, alpha=0.3)
ax1.text(0.5, -0.22, '(a) SIFT1M', transform=ax1.transAxes, ha='center', va='top', fontsize=12, fontweight='bold')

ax2.plot(mine2_x, mine2_dist,  linewidth=2, label='Mine', color='#1f77b4')
ax2.plot(tagore2_x, tagore2_dist, linewidth=2, label='Tagore-NSG', color='#ff7f0e')
ax2.set_xticks(x_ticks)
ax2.set_xticklabels(x_tick_labels, fontsize=10)
ax2.set_xlim(0.99, 3.01)
ax2.set_ylabel(r'#Computation ($\times 10^2$)', fontsize=12,labelpad=0.0)
ax2.set_xlabel('Recall@1', fontsize=12)
ax2.grid(True, alpha=0.3)
ax2.text(0.5, -0.22, '(b) DEEP1M', transform=ax2.transAxes, ha='center', va='top', fontsize=12, fontweight='bold')

handles, labels = ax1.get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', ncol=2, fontsize=12,
           bbox_to_anchor=(0.5, 0.96), borderaxespad=0.2)
fig.subplots_adjust(top=0.86, bottom=0.28, wspace=0.3)
plt.savefig("cmp_on_nsg.png", dpi=300, bbox_inches='tight',pad_inches=0.02)
plt.close(fig)

# 可选：如果需要显示图片，取消下面两行注释
# plt.show()
