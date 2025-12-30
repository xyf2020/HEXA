import matplotlib.pyplot as plt
import numpy as np

# 1. 定义实验数据
nGPU = [1, 2, 3, 4]
build_time = [907, 457, 306, 233]
# 计算 1/build graph time
inverse_time = 1 / np.array(build_time)

# 2. 创建画布和双Y轴
fig, ax1 = plt.subplots(figsize=(8, 5), dpi=100)
# 共享x轴，创建右侧y轴
ax2 = ax1.twinx()

# 3. 绘制左侧柱状图（build graph time）
bar_color = '#1f77b4'
bars = ax1.bar(nGPU, build_time, color=bar_color, width=0.5, label='Build Graph Time')
# 给柱状图添加数值标签（保留）
for bar in bars:
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2., height + 10,
             f'{height}', ha='center', va='bottom', fontsize=10)

# 4. 绘制右侧折线图（1/build graph time）
line_color = '#ff7f0e'
line = ax2.plot(nGPU, inverse_time, color=line_color, marker='o', linewidth=2, 
                markersize=6, label='1/Build Graph Time')
# 移除折线图数值标签：删除/注释掉以下原有的数值标签绘制逻辑
# for x, y in zip(nGPU, inverse_time):
#     ax2.text(x, y + 0.0001, f'{y:.6f}', ha='center', va='bottom', fontsize=10)

# 5. 设置坐标轴标签和标题
ax1.set_xlabel('Number of GPU (nGPU)', fontsize=12, fontweight='bold')
ax1.set_ylabel('Build Graph Time (sec)', fontsize=12, color=bar_color, fontweight='bold')
ax2.set_ylabel('1/Build Graph Time (1/sec)', fontsize=12, color=line_color, fontweight='bold')
plt.title('nGPU vs Build Graph Time & 1/Build Graph Time', fontsize=14, fontweight='bold')

# 6. 设置坐标轴刻度颜色和范围
ax1.tick_params(axis='y', labelcolor=bar_color)
ax2.tick_params(axis='y', labelcolor=line_color)
# 设置x轴刻度为整数
ax1.set_xticks(nGPU)

# 计算并设置左侧Y轴范围：上限 = 最大值 * 1.1，下限保持0
left_max = max(build_time)
ax1.set_ylim(0, left_max * 1.1)  # 左侧上限增加10%（907*1.1=997.7）

# 计算并设置右侧Y轴范围：上限 = 最大值 * 1.2，下限保持0
right_max = max(inverse_time)
ax2.set_ylim(0, right_max * 1.2)  # 右侧上限增加20%（≈0.00429*1.2≈0.00515）

# 7. 合并图例
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right', fontsize=10)

# 8. 调整布局并保存/显示图表
plt.tight_layout()
# 保存图片（可替换为自己的路径）- 已注释
plt.savefig('ngpu_build_time.png', bbox_inches='tight')
plt.show()