"""
 * @description: MapRuduce各阶段时间占比
 * @author: Cuiyutong
 * @date: 2025/12/10 20:16
"""

from utils import generate_dataset, compute_sse, Timer, visualize_clusters
from kmeans_mr import MapReduceKMeans


def main():
    # -------------------------------
    # 生成数据
    # -------------------------------
    n_samples = 50000
    n_features = 2
    k = 5
    data = generate_dataset(n_samples=n_samples, n_features=n_features, n_clusters=k,cluster_std=1.2)

    print("=== 数据集信息 ===")
    print(f"样本数: {n_samples}, 维度: {n_features}, 聚类数: {k}")
    print()


    n_mappers = 8
    km_mr = MapReduceKMeans(k=k, n_mappers=n_mappers, n_chunks=n_mappers * 4)

    timer = Timer()
    timer.start()
    centroids_mr, labels_mr, stats_mr = km_mr.fit(data)
    time_mr = timer.stop()

    sse_mr = compute_sse(data, labels_mr, centroids_mr)

    print("=== MapReduce(multiprocessing) 版本 KMeans ===")
    print(f"Mapper 数量: {n_mappers}")
    print(f"运行时间: {time_mr:.4f} 秒")
    print(f"SSE: {sse_mr:.4f}")

    print("----- 阶段时间占比 -----")
    print(f"Map:     {stats_mr['map_ratio']:.4f}")
    print(f"Shuffle: {stats_mr['shuffle_ratio']:.4f}")
    print(f"Reduce:  {stats_mr['reduce_ratio']:.4f}")


    if n_features == 2:
        print("\n显示聚类结果图")
        visualize_clusters(data, labels_mr, centroids_mr, title="MapReduce KMeans")


if __name__ == "__main__":
    main()
