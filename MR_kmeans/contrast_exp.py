"""
 * @description: 实验脚本：重复运行 5 次，用于对比传统 KMeans 与 MapReduce KMeans
 * @author: Cuiyutong
 * @date: 2025/12/07 0:26
"""

import numpy as np
import os
import csv
import time

from utils import generate_dataset, compute_sse
from kmeans import KMeans
from kmeans_mr import MapReduceKMeans


CSV_FILE = "contrast_experiment_results.csv"

# ============================================================
# 写入 CSV
# ============================================================
def write_to_csv(rows):
    file_exists = os.path.exists(CSV_FILE)

    # 打开并追加写入
    with open(CSV_FILE, mode='a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)

        # 如果文件刚创建，需要写表头
        if not file_exists:
            writer.writerow([
                "Index",
                "KMeans_Time", "KMeans_SSE",
                "MR_Time", "MR_SSE",
                "Samples", "Features", "K", "Mappers", "Chunks"
            ])

        # 写入多行数据
        for row in rows:
            writer.writerow(row)


# ============================================================
# 单次实验
# ============================================================
def run_single_experiment(idx, n_samples=10000, n_features=2, k=5, n_mappers=8, n_chunks=None, seed=None):
    # 生成数据
    data = generate_dataset(
        n_samples=n_samples,
        n_features=n_features,
        n_clusters=k,
        cluster_std=1.2,
        random_state=seed
    )

    # -----------------------------
    # 传统 KMeans
    # -----------------------------
    km = KMeans(k=k)
    t0 = time.time()
    centroids, labels = km.fit(data)
    time_kmeans = time.time() - t0
    sse_kmeans = compute_sse(data, labels, centroids)

    # -----------------------------
    # MapReduce KMeans
    # -----------------------------
    km_mr = MapReduceKMeans(k=k, n_mappers=n_mappers, n_chunks=n_chunks, verbose=False)

    t0 = time.time()
    centroids_mr, labels_mr, _ = km_mr.fit(data)
    time_mr = time.time() - t0
    sse_mr = compute_sse(data, labels_mr, centroids_mr)

    return {
        "idx": idx,
        "time_kmeans": time_kmeans,
        "sse_kmeans": sse_kmeans,
        "time_mr": time_mr,
        "sse_mr": sse_mr,
        "samples": n_samples,
        "features": n_features,
        "k": k,
        "mappers": n_mappers,
        "chunks": n_chunks
    }


# ============================================================
# 多次实验
# ============================================================
def run_experiments(repeat=5):
    results = []

    print("====== 实验开始 ======")

    for i in range(repeat):
        print(f"\n---- 第 {i + 1}/{repeat} 次实验 ----")

        result = run_single_experiment(
            idx=i + 1,
            n_samples=50000,
            n_features=6,
            k=5,
            n_mappers=8,
            n_chunks=32,
            seed=np.random.randint(0, 10000)
        )
        results.append(result)

        print(f"KMeans:        time={result['time_kmeans']:.4f}s   SSE={result['sse_kmeans']:.2f}")
        print(f"MapReduce KM:  time={result['time_mr']:.4f}s   SSE={result['sse_mr']:.2f}")

    # ==========================================
    # 写入 CSV
    # ==========================================
    csv_rows = []
    for r in results:
        csv_rows.append([
            r["idx"],
            f"{r['time_kmeans']:.6f}",
            f"{r['sse_kmeans']:.4f}",
            f"{r['time_mr']:.6f}",
            f"{r['sse_mr']:.4f}",
            r["samples"],
            r["features"],
            r["k"],
            r["mappers"],
            r["chunks"]
        ])

    write_to_csv(csv_rows)

    print("\n结果已写入 CSV 文件：", CSV_FILE)

    return results


if __name__ == "__main__":
    run_experiments(repeat=5)

