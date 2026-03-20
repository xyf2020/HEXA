import matplotlib.pyplot as plt

plt.rcParams["font.size"] = 12
# --- 1. 准备数据 ---
# 第一组数据: Sift100m
x_coords_sift = [0.8, 0.85, 0.87, 0.9, 0.92, 0.95, 0.97]
y_coords_sift = [0.747, 0.7778, 0.8381, 0.8643, 0.918, 0.94, 0.9658]

# 第二组数据: deep100m (新增数据)
x_coords_deep = [0.8, 0.85, 0.87, 0.9, 0.92, 0.95, 0.97]
y_coords_deep = [0.7636, 0.823, 0.8686, 0.8919, 0.9239, 0.9431, 0.9722]

# --- 2. 创建图形并绘制 ---
fig, ax = plt.subplots(figsize=(3.7,3.4))

# 绘制第一组散点图 (Sift100m)
ax.scatter(x=x_coords_sift, y=y_coords_sift, c='blue', s=50, alpha=0.7, label='SIFT100M')

# 绘制第二组散点图 (deep100m)
# 使用不同的颜色(c='green')和形状(marker='s'代表方形)来区分
ax.scatter(x=x_coords_deep, y=y_coords_deep, c='green', s=50, alpha=0.7, label='DEEP100M')

# --- 3. 设置坐标轴范围 ---
ax.set_xlim(0.725, 1.0)
ax.set_ylim(0.725, 1.0)
ax.set_xticks([0.8, 0.9, 1.0])
ax.set_yticks([0.8, 0.9, 1.0])
ax.set_aspect('equal', adjustable='box')

# 绘制y=x的参考线
min_val, max_val = ax.get_xlim()
ax.plot([min_val, max_val], [min_val, max_val], linestyle='--', color='red')

# --- 4. 美化图表 ---
ax.set_xlabel('Expected Recall@10', fontsize=12)
ax.set_ylabel('Actual Recall@10', fontsize=12)
ax.legend(loc='best', fontsize=12)
ax.grid(True, linestyle='--', alpha=0.6)

# --- 5. 显示和保存图形 ---
plt.tight_layout(rect=(0.02, 0.02, 0.98, 0.98))
plt.savefig("expect_recall_to_actual.png", dpi=300, bbox_inches="tight", pad_inches=0.04)
plt.show()
