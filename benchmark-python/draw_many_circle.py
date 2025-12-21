import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from sklearn.cluster import KMeans
from scipy.spatial import Voronoi, voronoi_plot_2d
import warnings
warnings.filterwarnings('ignore')  # 屏蔽无关警告

# ===================== 核心参数配置 =====================
num_circles = 200  # 圆圈数量
diameter = 7       # 圆圈直径
radius = diameter / 2  # 半径
min_center_distance = 2 * diameter  # 圆心最小距离=2倍直径
canvas_size = (500, 500)  # 画布尺寸
bg_color = 'white'  # 背景色
circle_color = 'black'  # 圆圈颜色
line_width = 2      # 圆圈线条宽度
n_clusters = 5      # 聚类数量
boundary_color = 'black'  # 边界线颜色
boundary_linewidth = 3    # 边界线宽度
line_style = '-'     # 强制所有线条为实线

# ===================== 初始化画布 =====================
fig, ax = plt.subplots(figsize=(12, 12), dpi=100)
ax.set_xlim(0, canvas_size[0])
ax.set_ylim(0, canvas_size[1])
ax.set_aspect('equal')  # 保证比例不拉伸
ax.axis('off')          # 隐藏坐标轴
fig.patch.set_facecolor(bg_color)

# ===================== 生成满足约束的圆心坐标 =====================
valid_centers = []
print("正在生成符合约束的圆圈圆心...")
while len(valid_centers) < num_circles:
    # 随机生成圆心（确保圆圈完全在画布内）
    x = np.random.uniform(radius, canvas_size[0] - radius)
    y = np.random.uniform(radius, canvas_size[1] - radius)
    
    # 检查圆心距离是否≥2倍直径
    is_valid = True
    for (cx, cy) in valid_centers:
        dist = np.sqrt((x - cx)**2 + (y - cy)**2)
        if dist < min_center_distance:
            is_valid = False
            break
    if is_valid:
        valid_centers.append((x, y))

# 转换为numpy数组（方便聚类）
centers_array = np.array(valid_centers)

# ===================== KMeans聚类（8类） =====================
print(f"正在对{num_circles}个节点进行KMeans聚类（{n_clusters}类）...")
kmeans = KMeans(n_clusters=n_clusters, random_state=42)
cluster_labels = kmeans.fit_predict(centers_array)
cluster_centers = kmeans.cluster_centers_  # 提取8个类的质心坐标

# ===================== 绘制KMeans决策边界（Voronoi图，强制实线） =====================
# 计算质心的Voronoi图（聚类的真实边界）
vor = Voronoi(cluster_centers)

# 先清空默认的Voronoi绘图样式，强制所有线条为实线
voronoi_plot_2d(
    vor, ax=ax,
    show_vertices=False,    # 隐藏顶点
    show_points=False,      # 隐藏质心点
    line_colors=boundary_color,
    line_width=boundary_linewidth,
    line_alpha=1.0,         # 不透明
    linestyle=line_style    # 强制实线
)

# 二次确认：遍历所有线条，强制设置为实线（防止默认样式覆盖）
for line in ax.lines:
    line.set_linestyle(line_style)
    line.set_color(boundary_color)
    line.set_linewidth(boundary_linewidth)

# 裁剪超出画布的边界线（仅保留600x600范围内的部分）
for collection in ax.collections:
    collection.set_clip_box(ax.bbox)
    collection.set_clip_on(True)
for line in ax.lines:
    line.set_clip_box(ax.bbox)
    line.set_clip_on(True)

# ===================== 绘制所有圆圈（顶层显示，强制实线） =====================
for (x, y) in valid_centers:
    circle = Circle(
        (x, y), radius, 
        fill=False, 
        edgecolor=circle_color, 
        linewidth=line_width,
        linestyle=line_style,  # 圆圈轮廓也强制实线
        zorder=2  # 图层高于边界线，避免被遮挡
    )
    ax.add_patch(circle)

# ===================== 调整边界线范围（确保完全在画布内） =====================
ax.set_xlim(0, canvas_size[0])
ax.set_ylim(0, canvas_size[1])

# ===================== 保存图片 =====================
plt.tight_layout(pad=0)
plt.savefig(
    'random_circles.png',  # 固定文件名
    dpi=300,               # 高清分辨率
    bbox_inches='tight',   # 裁剪空白边距
    facecolor=bg_color,    # 背景色匹配PPT
    edgecolor='none'       # 无边缘色
)
plt.close()

# ===================== 输出验证信息 =====================
print("✅ 所有操作完成！")
print(f"📄 图片保存为：random_circles.png")
print(f"📊 聚类结果：共{num_circles}个节点，分为{n_clusters}类")
print(f"📏 约束验证：")
print(f"   - 圆圈直径：{diameter}px")
print(f"   - 圆心最小距离：{min_center_distance}px（2倍直径）")
print(f"   - 线条样式：所有线条（圆圈+边界线）均为黑色实线，无虚线")
print(f"   - 边界线宽度：{boundary_linewidth}px，圆圈线宽：{line_width}px")