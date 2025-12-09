"""
 * @description: 绘图脚本1，用于对比传统 KMeans 与 MapReduce KMeans
 * @author: Cuiyutong
 * @date: 2025/12/11 10:25
"""

import pandas as pd
import matplotlib.pyplot as plt
import os

# ============================================
# 读取并筛选数据
# ============================================
df = pd.read_csv("contrast_experiment_results.csv")
save_dir = "figures"
os.makedirs(save_dir, exist_ok=True)

# 过滤 Features=2 且 K=5
df_sel = df[(df["K"] == 5) & (df["Samples"] == 50000)]

# 按 Samples 分组，计算均值
group_time = df_sel.groupby("Features").agg({
    "KMeans_Time": "mean",
    "MR_Time": "mean"
}).reset_index()

group_sse = df_sel.groupby("Features").agg({
    "KMeans_SSE": "mean",
    "MR_SSE": "mean"
}).reset_index()

# ============================================
# 图 1：运行时间折线图
# ============================================
plt.figure(figsize=(10, 6))

plt.plot(
    group_time["Features"], group_time["KMeans_Time"],
    marker="o", linewidth=2.5, markersize=8,
    label="Traditional KMeans"
)
plt.plot(
    group_time["Features"], group_time["MR_Time"],
    marker="s", linewidth=2.5, markersize=8,
    label="MapReduce KMeans"
)

plt.title("Time vs Features(Samples=50000, K=5)", fontsize=16, fontweight='bold')
plt.xlabel("Features", fontsize=14)
plt.ylabel("Time(s)", fontsize=14)

plt.grid(True, linestyle="--", alpha=0.5)
plt.xticks(group_time["Features"], fontsize=12)
plt.yticks(fontsize=12)
plt.legend(fontsize=13, loc="upper left")

plt.tight_layout()
plt.savefig(os.path.join(save_dir, "time_vs_features.png"), dpi=300)
plt.show()

# ============================================
# 图 2：SSE 折线图
# ============================================
plt.figure(figsize=(10, 6))

plt.plot(
    group_sse["Features"], group_sse["KMeans_SSE"],
    marker="o", linewidth=2.5, markersize=8,
    label="Traditional KMeans"
)
plt.plot(
    group_sse["Features"], group_sse["MR_SSE"],
    marker="s", linewidth=2.5, markersize=8,
    label="MapReduce KMeans"
)

plt.title("SSE vs Features(Samples=50000, K=5)", fontsize=16, fontweight='bold')
plt.xlabel("Features", fontsize=14)
plt.ylabel("SSE", fontsize=14)

plt.grid(True, linestyle="--", alpha=0.5)
plt.xticks(group_sse["Features"], fontsize=12)
plt.yticks(fontsize=12)
plt.legend(fontsize=13, loc="upper left")

plt.tight_layout()
plt.savefig(os.path.join(save_dir, "sse_vs_features.png"), dpi=300)
plt.show()


