import matplotlib.pyplot as plt
import numpy as np

# 修复后的X轴标签（用LaTeX语法 $10^n$ 表示指数）
x_labels = [
    "1~10", 
    r"$10$~$10^2$", 
    r"$10^2$~$10^3$", 
    r"$10^3$~$10^4$", 
    r"$10^4$~$10^5$", 
    r"$10^5$~$10^6$"  # 关键：LaTeX语法渲染10^5、10^6
]

# 模拟数据（贴合你的图表）
tagore_nsg = [0, 0.011, 0.043, 0.037, 0.03, 0.033]
mine = [0, 0.011, 0, 0.001, 0.001, 0.002]
tagore_avg = 0.032  # Tagore平均值
mine_avg = 0.002    # Mine平均值

# 绘图逻辑
fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(x_labels))
width = 0.35

# 绘制柱状图
ax.bar(x - width/2, tagore_nsg, width, label='Tagore nsg', color='#1f77b4')
ax.bar(x + width/2, mine, width, label='Mine', color='#ff7f0e')

# 添加平均值参考线
ax.axhline(tagore_avg, color='#1f77b4', linestyle='--', label='Tagore average')
ax.axhline(mine_avg, color='#ff7f0e', linestyle='--', label='Mine average')

# 设置X轴标签（生效LaTeX渲染）
ax.set_xticks(x)
ax.set_xticklabels(x_labels)
ax.set_xlabel('X Range')
ax.set_ylabel('Y Value')
ax.set_title('Comparison of Two Series with Average Reference Lines')
ax.legend()

# 可选：指定支持的字体（避免中文/特殊字符乱码）
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

plt.show()
plt.savefig('cmp_on_nsg.png')