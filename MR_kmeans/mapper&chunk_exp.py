"""
 * @description: 实验脚本：研究不同 mapper 数量和 chunk 数量对 MapReduce KMeans 的影响
 * @author: Cuiyutong
 * @date: 2025/12/07 17:19
"""

import time
import csv
import os

from utils import generate_dataset, compute_sse
from kmeans_mr import MapReduceKMeans

CSV_FILE = "mapper&chunk_experiment_results1.csv"


# ============================================================
# 写入 CSV（自动追加）
# ============================================================
def write_to_csv(rows):
    file_exists = os.path.exists(CSV_FILE)

    with open(CSV_FILE, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        # 如果文件不存在，写入标题行
        if not file_exists:
            writer.writerow([
                "Index",
                "Mapper", "Chunks",
                "Run_Index",
                "MR_Time", "MR_SSE",
                "Samples", "Features", "K",
                "Experiment_Type"
            ])

        for row in rows:
            writer.writerow(row)


# ============================================================
# 单次实验运行
# ============================================================
def run_single_experiment(mapper, chunks, data, k):
    km_mr = MapReduceKMeans(
        k=k,
        n_mappers=mapper,
        n_chunks=chunks,
        verbose=False
    )

    t0 = time.time()
    centroids, labels, _ = km_mr.fit(data)
    t_cost = time.time() - t0

    sse = compute_sse(data, labels, centroids)

    return t_cost, sse


# ============================================================
# ① 实验：固定 chunk 策略，改变 mapper 数量
# ============================================================
def experiment_mappers(mapper_list, repeat, data, k, index_counter, rows):
    print("\n====== 实验类型：Mapper 数量影响 ======\n")

    for mapper in mapper_list:
        chunks = mapper * 4   # 默认策略，你可以改

        print(f"\n>>> 测试 mapper={mapper}, chunks={chunks}")

        for r in range(1, repeat + 1):
            print(f"  - 运行第 {r}/{repeat} 次...")

            t, sse = run_single_experiment(
                mapper=mapper,
                chunks=chunks,
                data=data,
                k=k
            )

            print(f"    Time={t:.4f}s  SSE={sse:.2f}")

            rows.append([
                index_counter,
                mapper,
                chunks,
                r,
                f"{t:.6f}",
                f"{sse:.4f}",
                len(data),
                data.shape[1],
                k,
                "mapper_experiment"
            ])
            index_counter += 1

    return index_counter


# ============================================================
# ② 实验：固定 mapper 数量，改变 chunks 数量
# ============================================================
def experiment_chunks(chunk_list, repeat, fixed_mapper, data, k, index_counter, rows):
    print("\n====== 实验类型：Chunk 数量影响 ======\n")
    print(f"固定 mapper={fixed_mapper}")

    for chunks in chunk_list:
        print(f"\n>>> 测试 chunks={chunks}")

        for r in range(1, repeat + 1):
            print(f"  - 运行第 {r}/{repeat} 次...")

            t, sse = run_single_experiment(
                mapper=fixed_mapper,
                chunks=chunks,
                data=data,
                k=k
            )

            print(f"    Time={t:.4f}s  SSE={sse:.2f}")

            rows.append([
                index_counter,
                fixed_mapper,
                chunks,
                r,
                f"{t:.6f}",
                f"{sse:.4f}",
                len(data),
                data.shape[1],
                k,
                "chunk_experiment"
            ])
            index_counter += 1

    return index_counter


# ============================================================
# 主入口：根据需求自由组合实验
# ============================================================
def main():
    # ------------------------
    # 生成数据集（只一次）
    # ------------------------
    n_samples = 50000
    n_features = 2
    k = 5

    print(f">>> 生成数据集 samples={n_samples}, features={n_features}, k={k}")
    data = generate_dataset(
        n_samples=n_samples,
        n_features=n_features,
        n_clusters=k,
        cluster_std=1.2,
        random_state=42
    )

    rows = []
    index_counter = 1

    # =======================================
    # 执行 mapper 数量实验
    # =======================================
    mapper_list = [1, 2, 4, 8, 16]
    repeat = 5

    index_counter = experiment_mappers(mapper_list, repeat, data, k, index_counter, rows)

    # =======================================
    # 执行 chunk 数量实验
    # =======================================
    chunk_list = [8, 16, 32, 64, 128]
    fixed_mapper = 8

    index_counter = experiment_chunks(chunk_list, repeat, fixed_mapper, data, k, index_counter, rows)

    # =======================================
    # 写入 CSV
    # =======================================
    write_to_csv(rows)
    print("\n实验完成！结果已写入：", CSV_FILE)

if __name__ == "__main__":
    main()
