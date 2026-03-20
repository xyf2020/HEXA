import matplotlib.pyplot as plt
import numpy as np

# 1. 整理提取到的数据（与之前日志提取结果一致）
recall = [0.70888, 0.77257, 0.84873, 0.90331, 0.95131]  # x轴：recall@10
t1 = [58.1125, 66.9232, 69.0474, 77.2173, 103.019]     # 上层：t1
t2 = [1071.8, 1287.89, 1430.77, 1804.98, 3266.73]      # 中层：t2
t3 = [660.07, 846.814, 1497.13, 1885.39, 4341.86]     # 下层：t3

# 时间数据除以1000，转换为千秒（ks）单位
t1_ks = [x / 1000 for x in t1]
t2_ks = [x / 1000 for x in t2]
t3_ks = [x / 1000 for x in t3]

# 2. 配置图表样式（仅保留负号正常显示）
plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示异常
fig, ax = plt.subplots(figsize=(3.7,3.4))

# 3. 绘制累计堆叠图（核心修改：更换为马卡龙配色）
data_stack = [t3_ks, t2_ks, t1_ks]
labels = ["Global CDompetition", "Local Traverse", "Subgraph Selection"]
# 马卡龙配色（对应t3→t2→t1，视觉上t1→t2→t3为：蜜桃粉→薄荷绿→天空蓝）
colors = ["#87CEEB", "#98FB98", "#FFC0CB"]  
ax.stackplot(
    recall,          
    data_stack,      
    labels=labels,   
    colors=colors,   
    alpha=0.8,       
    edgecolor="black"
)

# 4. 添加图表标注（全英文，保持原有逻辑）
# ax.set_title("Recall vs Cumulative Time (t1/t2/t3 Stacked)", fontsize=14, pad=20)
ax.set_xlabel("Recall@10", fontsize=12)
ax.set_ylabel("Latency (ms)", fontsize=12)
ax.set_xlim(min(recall), max(recall))
ax.grid(True, alpha=0.3, linestyle="--")

# 图例反转，匹配视觉顺序
handles, labels = ax.get_legend_handles_labels()
ax.legend(handles[::-1], labels[::-1], loc="upper left")

# 5. 显示图表
plt.tight_layout()
plt.show()
plt.savefig("time_details.png", dpi=300, bbox_inches="tight", pad_inches=0.04)