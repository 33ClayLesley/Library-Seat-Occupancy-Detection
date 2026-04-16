import matplotlib
# 解决 Qt 报错弹窗问题，强制后台静默渲染
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# 1. 配置中文字体
# ==========================================
plt.rcParams['font.sans-serif'] = ['SimHei'] 
plt.rcParams['axes.unicode_minus'] = False 

# ==========================================
# 2. 准备数据 (仅保留最具对比性的首尾两组)
# ==========================================
# 指标标签
labels = np.array(['漏报 (次)', '误报 (次)', '异常闪烁 (次)', '响应延迟 (秒)'])

# G1 (原生脆弱系统) 和 G5 (终极稳健系统) 的真实数据
stats_g1 = np.array([5, 4, 3, 4]) 
stats_g2 = np.array([3, 6, 3, 2]) 
stats_g3 = np.array([2, 4, 2, 3]) 
stats_g4 = np.array([2, 3, 2, 2]) 
stats_g5 = np.array([2, 0, 2, 1]) 

# 为了让雷达图闭合成一个完整的圈，把第一个数据追加到末尾
angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
stats_g1 = np.concatenate((stats_g1, [stats_g1[0]]))
stats_g2 = np.concatenate((stats_g2, [stats_g2[0]]))
stats_g3 = np.concatenate((stats_g3, [stats_g3[0]]))
stats_g4 = np.concatenate((stats_g4, [stats_g4[0]]))
stats_g5 = np.concatenate((stats_g5, [stats_g5[0]]))
angles += angles[:1]

# ==========================================
# 3. 绘图：5组雷达图
# ==========================================
fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

# 画5根线（为了防止太乱，中间的三组只画线不填充）
ax.plot(angles, stats_g1, color='gray', linewidth=1.5, linestyle='--', label='G1: Baseline')
ax.fill(angles, stats_g1, color='gray', alpha=0.1)

ax.plot(angles, stats_g2, color='#1f77b4', linewidth=1.5, linestyle='-.', label='G2: + Spatial')
ax.plot(angles, stats_g3, color='#ff7f0e', linewidth=1.5, linestyle=':', label='G3: + Memory')
ax.plot(angles, stats_g4, color='#9467bd', linewidth=1.5, linestyle='-', label='G4: + Reverse')

# 终极版依然用粗绿线加重显示
ax.plot(angles, stats_g5, color='#2ca02c', linewidth=2.5, marker='o', label='G5: Full System')
ax.fill(angles, stats_g5, color='#2ca02c', alpha=0.3)

# ==========================================
# 4. 图表细节精修 (学术排版感)
# ==========================================
# 设置坐标轴零点在正上方，顺时针排列
ax.set_theta_offset(np.pi / 2) 
ax.set_theta_direction(-1) 

# 设置外圈的指标名称
ax.set_thetagrids(np.degrees(angles[:-1]), labels, fontsize=13, fontweight='bold')

# 设置内部的雷达圈刻度网格
ax.set_rlabel_position(180) # 将数字刻度移到左侧，避免挡住图形
plt.yticks([1, 2, 3, 4, 5, 6], ["1", "2", "3", "4", "5", "6"], color="dimgray", size=10)
plt.ylim(0, 7) # 固定最大刻度，防止图形顶到边缘

# 标题和图例
plt.title('系统升级前后多维稳健性对比雷达图\n(覆盖面积越小、越接近中心代表性能越优)', fontsize=16, fontweight='bold', pad=25)
plt.legend(loc='upper right', bbox_to_anchor=(1.15, 1.1), fontsize=11)

# 背景网格线优化
ax.grid(True, linestyle='-.', alpha=0.6)

# ==========================================
# 5. 保存并结束
# ==========================================
plt.tight_layout()
save_path_radar = 'robustness_radar_chart_final.png'
plt.savefig(save_path_radar, dpi=300, bbox_inches='tight')
print(f"✅ 雷达图已生成：{save_path_radar}")