"""
 * @description: 工具函数模块，包含数据生成、可视化和辅助函数
 * @author: Cuiyutong
 * @date: 2025/12/3 14:20
"""

import numpy as np
from sklearn.datasets import make_blobs
import matplotlib.pyplot as plt
import time


# -----------------------------------------
# 基础工具：计时器
# -----------------------------------------
class Timer:

    def __init__(self):
        self.start_time = None

    def start(self):
        self.start_time = time.time()

    def stop(self):
        return time.time() - self.start_time


# -----------------------------------------
# 数据相关
# -----------------------------------------
def generate_dataset(n_samples=1000, n_features=2, n_clusters=3, cluster_std=1, random_state=None):
    X, _ = make_blobs(
        n_samples=n_samples,
        n_features=n_features,
        centers=n_clusters,
        cluster_std=cluster_std,
        random_state=random_state
    )
    return X


def load_dataset_from_csv(path):
    return np.loadtxt(path, delimiter=',')


def chunk_data(data, n_chunks):
    chunks = []
    size = len(data)
    chunk_size = size // n_chunks

    for i in range(n_chunks):
        start = i * chunk_size

        # 最后一个 chunk 包含剩余所有元素
        if i == n_chunks - 1:
            end = size
        else:
            end = (i + 1) * chunk_size

        chunks.append(data[start:end])

    return chunks


# -----------------------------------------
# 数学工具
# -----------------------------------------
def euclidean_distance(a, b):
    return np.linalg.norm(a - b)


def compute_sse(data, labels, centroids):
    sse = 0.0
    for i, point in enumerate(data):
        center = centroids[labels[i]]
        sse += np.sum((point - center) ** 2)
    return sse


# -----------------------------------------
# 可视化（二维数据）
# -----------------------------------------
def visualize_clusters(data, labels, centroids=None, title="Clustering Result"):
    if data.shape[1] != 2:
        print("⚠ visualize_clusters 仅支持2维数据。")
        return

    plt.figure(figsize=(6, 6))

    # 绘制数据点
    plt.scatter(data[:, 0], data[:, 1], c=labels, s=20, cmap='viridis')

    # 绘制中心点
    if centroids is not None:
        plt.scatter(centroids[:, 0], centroids[:, 1], c='red', s=100, marker='X')

    plt.title(title)
    plt.show()
