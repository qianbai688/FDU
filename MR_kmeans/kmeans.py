"""
 * @description: 串行版本的 K-Means，用于与 MapReduce 版本进行对比。
 * @author: Cuiyutong
 * @date: 2025/12/3 16:32
"""

import numpy as np
from utils import euclidean_distance

class KMeans:
    def __init__(self, k=3, max_iter=100, tol=1e-4):
        self.k = k
        self.max_iter = max_iter
        self.tol = tol

        self.centroids = None
        self.labels = None

    # -------------------------------------------------------------
    # 初始化中心（随机选择 k 个点）
    # -------------------------------------------------------------
    def _init_centroids(self, data):
        indices = np.random.choice(len(data), self.k, replace=False)
        return data[indices]

    # -------------------------------------------------------------
    # 将每个样本分配到最近的中心
    # -------------------------------------------------------------
    def _assign_clusters(self, data):
        labels = []

        for point in data:
            distances = [euclidean_distance(point, c) for c in self.centroids]
            labels.append(np.argmin(distances))

        return np.array(labels)

    # -------------------------------------------------------------
    # 根据样本均值更新中心
    # -------------------------------------------------------------
    def _update_centroids(self, data, labels):
        new_centroids = np.zeros_like(self.centroids)

        for i in range(self.k):
            cluster_points = data[labels == i]

            if len(cluster_points) == 0:
                # 避免空簇：随机重新初始化
                new_centroids[i] = data[np.random.randint(0, len(data))]
            else:
                new_centroids[i] = np.mean(cluster_points, axis=0)

        return new_centroids

    # -------------------------------------------------------------
    # 主流程：fit
    # -------------------------------------------------------------
    def fit(self, data):
        self.centroids = self._init_centroids(data)

        for iteration in range(self.max_iter):
            labels = self._assign_clusters(data)
            new_centroids = self._update_centroids(data, labels)

            # 判断收敛
            shift = np.linalg.norm(self.centroids - new_centroids)

            self.centroids = new_centroids
            self.labels = labels

            if shift < self.tol:
                break

        return self.centroids, self.labels

    # -------------------------------------------------------------
    # 预测新的数据点属于哪个 cluster
    # -------------------------------------------------------------
    def predict(self, data):
        labels = []

        for point in data:
            distances = [euclidean_distance(point, c) for c in self.centroids]
            labels.append(np.argmin(distances))

        return np.array(labels)
