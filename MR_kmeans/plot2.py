"""
 * @description: 绘图脚本2，用于单独绘制 MapReduce KMeans
 * @author: Cuiyutong
 * @date: 2025/12/11 13:56
"""

import pandas as pd
import matplotlib.pyplot as plt
import os

# ============================================
# 读取并筛选数据
# ============================================
df = pd.read_csv("mapper&chunk_experiment_results.csv")

# 过滤 Experiment_Type = mapper_experiment
df_sel = df[df["Experiment_Type"] == "chunk_experiment"]

# 按 Mapper 分组，计算均值
group_mapper_time = df_sel.groupby("Chunks").agg({
    "MR_Time": "mean"
}).reset_index()

group_mapper_sse = df_sel.groupby("Chunks").agg({
    "MR_SSE": "mean"
}).reset_index()

# 创建保存目录
save_dir = "figures"
os.makedirs(save_dir, exist_ok=True)

# ============================================
# 图 1：MR_Time 随 Mapper 数量变化
# ============================================
plt.figure(figsize=(10, 6))

plt.plot(
    group_mapper_time["Chunks"], group_mapper_time["MR_Time"],
    marker="o", linewidth=2.5, markersize=8,
    label="MR_Time"
)

plt.title("Time vs Chunks", fontsize=16, fontweight='bold')
plt.xlabel("Chunks", fontsize=14)
plt.ylabel("Time(s)", fontsize=14)

plt.grid(True, linestyle="--", alpha=0.5)
plt.xticks(group_mapper_time["Chunks"], fontsize=12)
plt.yticks(fontsize=12)
plt.legend(fontsize=13, loc="upper right")

plt.tight_layout()

# 保存图片
plt.savefig(os.path.join(save_dir, "time_vs_chunks.png"), dpi=300)
plt.show()

# ============================================
# 图 2：MR_SSE 随 Mapper 数量变化
# ============================================
plt.figure(figsize=(10, 6))

plt.plot(
    group_mapper_sse["Chunks"], group_mapper_sse["MR_SSE"],
    marker="s", linewidth=2.5, markersize=8,
    label="MR_SSE"
)

plt.title("SSE vs Chunks", fontsize=16, fontweight='bold')
plt.xlabel("Chunks", fontsize=14)
plt.ylabel("SSE", fontsize=14)

plt.grid(True, linestyle="--", alpha=0.5)
plt.xticks(group_mapper_sse["Chunks"], fontsize=12)
plt.yticks(fontsize=12)
plt.legend(fontsize=13, loc="upper right")

plt.tight_layout()

# 保存图片
plt.savefig(os.path.join(save_dir, "sse_vs_chunks.png"), dpi=300)
plt.show()
