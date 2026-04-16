import matplotlib
matplotlib.use('Agg') # 解决 Qt 报错弹窗问题
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# ==========================================
# 1. 配置中文字体 (请根据你的系统修改)
# ==========================================
# Windows 用户通用黑体
plt.rcParams['font.sans-serif'] = ['SimHei'] 
# 修复负号显示问题
plt.rcParams['axes.unicode_minus'] = False 

# 全局字体大小设置，体现学术感
plt.rcParams.update({'font.size': 11})

# ==========================================
# 2. 录入数据 (严格按照 image_3.png)
# ==========================================
data = {
    'Experimental Group': ['G1:\nBaseline', 'G2:\nSpatial', 'G3:\nMemory', 'G4:\nReverse', 'G5:\nComplete'],
    'Enabled Modules': ['无', '空间匹配', '时间记忆缓冲', '反向建座', '抗干扰+防劫持'],
    '漏报事件 (次)': [5, 3, 2, 2, 2],
    '误报事件 (次)': [4, 6, 4, 3, 0],
    '异常闪烁 (次)': [3, 3, 2, 2, 2],
    '平均响应延迟 (秒)': [4, 2, 3, 2, 1]
}

df = pd.DataFrame(data)

# ==========================================
# 3. 绘图：多视角簇状柱状图
# ==========================================
# 创建一个 1行2列 的子图布局
fig, axs = plt.subplots(1, 2, figsize=(15, 7), gridspec_kw={'width_ratios': [2, 1]})

# --- 子图 1: 计数指标对比 (次) ---
# 选取需要对比的计数列
count_cols = ['漏报事件 (次)', '误报事件 (次)', '异常闪烁 (次)']
df_count = df.set_index('Experimental Group')[count_cols]

# 绘制簇状柱状图
colors = ['#1f77b4', '#d62728', '#ff7f0e'] # 冷暖色对比
df_count.plot(kind='bar', ax=axs[0], color=colors, edgecolor='black', rot=0, alpha=0.9)

# 设置子图1样式
axs[0].set_title('图A：各项错误统计指标对比 (数量越低越好)', fontsize=14, fontweight='bold', pad=15)
axs[0].set_ylabel('Count (次)', fontweight='bold')
axs[0].set_xlabel('消融实验组别', fontweight='bold')
axs[0].legend(title='指标 (消融受控)', loc='upper right')
axs[0].grid(axis='y', linestyle='--', alpha=0.5)

# 在柱子上添加数据标签
for container in axs[0].containers:
    axs[0].bar_label(container, fmt='%d', fontsize=10, fontweight='bold')


# --- 子图 2: 时间指标对比 (秒) ---
# 选取时间列
df_time = df.set_index('Experimental Group')['平均响应延迟 (秒)']

# 绘制单柱状图，使用一种干净的颜色
df_time.plot(kind='bar', ax=axs[1], color='#2ca02c', edgecolor='black', rot=0, alpha=0.8)

# 设置子图2样式
axs[1].set_title('图B：系统响应速度对比 (延时越低越好)', fontsize=14, fontweight='bold', pad=15)
axs[1].set_ylabel('Duration (秒)', fontweight='bold')
axs[1].set_xlabel('消融实验组别', fontweight='bold')
axs[1].grid(axis='y', linestyle='--', alpha=0.5)

# 在柱子上添加数据标签
axs[1].bar_label(axs[1].containers[0], fmt='%ds', fontsize=10, fontweight='bold')


# ==========================================
# 4. 完成与保存
# ==========================================
plt.tight_layout()

# 保存为 300dpi 高清图，适合插入 Word
save_path = 'ablation_multi_view_chart.png'
plt.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"✅ 高清多视角消融实验图已生成：{save_path}")
