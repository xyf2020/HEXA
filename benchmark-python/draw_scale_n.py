import matplotlib.pyplot as plt
import numpy as np
import re
# 注释中文字体设置（无需中文显示）
# plt.rcParams['font.sans-serif'] = ['SimHei']
# plt.rcParams['axes.unicode_minus'] = False
# 0. 提取趋势
def extract_two_numbers_from_line(file_path):
    """
    从指定文件的每一行中，提取 '数字/... ...数字vec' 格式中的两个数字。

    :param file_path: 要读取的文件的路径。
    :return: 一个列表，其中每个元素是一个包含两个提取出的数字的元组 (float, float)。
    """
    # 定义正则表达式模式
    # (\d+)      : 第一个捕获组，匹配一个或多个数字（斜杠前的整数）
    # /          : 匹配字面上的斜杠
    # .*         : 匹配斜杠和第二个数字之间的任意字符（非贪婪模式）
    # (\d+\.?\d*): 第二个捕获组，匹配整数或小数（vec前的数字）
    # vec        : 匹配字面上的 'vec' 字符串
    pattern = r'(\d+)/.*?(\d+\.?\d*)vec'
    
    results = []
    
    try:
        # 使用 with open 语句安全地读取文件
        with open(file_path, 'r', encoding='utf-8') as file:
            # 逐行读取文件
            for line in file:
                # 使用 re.search() 在当前行查找匹配项
                match = re.search(pattern, line)
                
                # 如果找到匹配项
                if match:
                    # 从匹配对象中提取两个捕获组的内容
                    # group(1) 是第一个括号 () 的内容
                    # group(2) 是第二个括号 () 的内容
                    num1_str = match.group(1)
                    num2_str = match.group(2)
                    
                    # 将字符串转换为浮点数
                    num1_float = float(num1_str)
                    num2_float = float(num2_str)
                    
                    # 将提取出的数字对添加到结果列表中
                    results.append((num1_float, num2_float))
                    
    except FileNotFoundError:
        print(f"错误：文件 '{file_path}' 未找到。")
    except Exception as e:
        print(f"读取文件时发生错误：{e}")
    unique_pairs = []
# 2. 创建一个空集合用于记录已经出现过的第一个元素
    seen_first_elements = set()

# 3. 遍历原始列表
    for pair in results:
        # 取出当前元组的第一个元素
        first_element = pair[0]
        # 4. 如果该元素没有在集合中出现过
        if first_element not in seen_first_elements:
            # 将该元组添加到结果列表中
            unique_pairs.append(pair)
            # 将该元素添加到集合中，以便后续判断
            seen_first_elements.add(first_element)
    return unique_pairs

# --- 使用示例 ---

# 1. 准备所有数据
x_labels = ['$1.0\\times 10^8$', '$5.5\\times 10^8$', '$1.0\\times 10^9$']
assign_data = [27, 103, 471]
build_graph_data = [233, 1559, 2762]
total_data = np.add(assign_data, build_graph_data).tolist()  # Calculate total time
x = np.arange(len(x_labels))
width = 0.6


# faiss_time = [15599, 140786, 318484]
faiss_time = [18240,71220,139440,221160,318480]
faiss_time = [t*128666/max(faiss_time) for t in faiss_time]
faiss_x = [1,3.25,5.5,7.75,10]
faiss_x = [(t-min(faiss_x))*(len(x_labels)-1)/(max(faiss_x)-min(faiss_x)) for t in faiss_x]
print(x,faiss_x)
# 2. 计算y轴目标范围
# Left y-axis (custom method): max value +30%, min=0
ax1_max = max(total_data) * 1.35
ax1_min = 0
# Right y-axis (FAISS): max value +10%, min=0
ax2_max = max(faiss_time) * 1.03
ax2_min = 0

# 3. Create canvas and dual y-axis
fig, ax1 = plt.subplots(figsize=(5.8, 3.4))
ax2 = ax1.twinx()

# 4. Draw stacked bar chart (left y-axis ax1)
rects1 = ax1.bar(x, assign_data, width, label='Data Partition', color='#1f77b4')
rects2 = ax1.bar(x, build_graph_data, width, bottom=assign_data, label='Subgraph Construction', color='#ff7f0e')

# 5. Draw FAISS line chart (right y-axis ax2)
line = ax2.plot(faiss_x, faiss_time, color='#2ca02c', marker='o', linewidth=2, markersize=8, label='HNSW Construction Time')

# 6. Set left y-axis (ax1) style + range
ax1.set_xticks(x)
ax1.set_xlabel('Number of Vectors', fontsize=12, labelpad=-1)
ax1.set_xticklabels(x_labels, fontsize=12)
# 左侧y轴标题改为黑色
ax1.set_ylabel('HEXA Construction Time (s)', fontsize=12, color='black')
# 左侧y轴刻度文字改为黑色
ax1.tick_params(axis='y', labelcolor='black')
ax1.set_ylim(ax1_min, ax1_max)
ax1.set_yticks([0,1000, 2000,3000,4000])
ax1.set_yticklabels([0,1000,2000,3000,4000])
# ax1.set_title('Time Comparison (Custom Method vs FAISS Method)', fontsize=14, pad=15)

# 7. Set right y-axis (ax2) style + range
# 右侧y轴标题改为折线同款绿色（#2ca02c）
ax2.set_ylabel('HNSW Construction Time (s)', fontsize=12, color='#2ca02c')
# 右侧y轴刻度文字改为同款绿色
ax2.tick_params(axis='y', labelcolor='#2ca02c',which='both',color='#2ca02c')
ax2.spines['right'].set_color('#2ca02c')
# 取消科学计数法：删除/注释掉之前的ticklabel_format配置行
ax2.set_ylim(ax2_min, ax2_max)
ax2.set_yticks([0,5e4, 1e5])
ax2.set_yticklabels(['0','$5\\times 10^4$', '$1\\times 10^5$'])

# 8. Label total time on top of bars
for i, total in enumerate(total_data):
    ax1.text(x[i], total + 80, f'{total} s', ha='center', fontsize=12, fontweight='bold')

# 9. Label percentage in the center of orange bars
build_percent = [round((bg / total) * 100, 1) for bg, total in zip(build_graph_data, total_data)]
for i in range(len(x)):
    y_pos = assign_data[i] + build_graph_data[i] / 2
    ax1.text(x[i], y_pos, f'{build_percent[i]}%', ha='center', va='center', 
            fontsize=11, color='white', fontweight='bold')

# 10. Merge legends
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left')

# Adjust layout
fig.tight_layout()

# Show chart
plt.show()

# Optional: Save high-resolution image
plt.savefig('scale-n.png', dpi=300, bbox_inches='tight',pad_inches=0.03)
