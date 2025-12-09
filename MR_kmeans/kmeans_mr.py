"""
 * @description: MapReduce 版本的 K-Means
 * @author: Cuiyutong
 * @date: 2025/12/4 15:48
"""

import numpy as np
from multiprocessing import Pool
from collections import defaultdict
from utils import chunk_data, euclidean_distance
import time

def map_task(args):
    data_chunk, centroids = args
    results = []

    for point in data_chunk:
        distances = [euclidean_distance(point, c) for c in centroids]
        cid = np.argmin(distances)
        results.append((cid, point))

    return results


class MapReduceKMeans:
    def __init__(self, k=3, n_mappers=4, n_chunks=None, max_iter=100, tol=1e-3, verbose=True):
        self.k = k
        self.n_mappers = n_mappers
        self.n_chunks = n_chunks
        self.max_iter = max_iter
        self.tol = tol
        self.verbose = verbose

        self.centroids = None
        self.labels = None

    def _init_centroids(self, data):
        indices = np.random.choice(len(data), self.k, replace=False)
        return data[indices]

    def _map_phase(self, data_chunks, centroids):
        args_list = [(chunk, centroids) for chunk in data_chunks]
        with Pool(self.n_mappers) as pool:
            mapper_outputs = pool.map(map_task, args_list)
        return mapper_outputs

    def _shuffle_phase(self, mapper_outputs):
        buckets = defaultdict(list)
        for output in mapper_outputs:
            for cid, point in output:
                buckets[cid].append(point)
        return buckets

    def _reduce_phase(self, buckets, data_dim):
        new_centroids = np.zeros((self.k, data_dim))
        for cid in range(self.k):
            cluster_points = buckets[cid]
            if len(cluster_points) == 0:
                new_centroids[cid] = np.random.randn(data_dim)
            else:
                new_centroids[cid] = np.mean(cluster_points, axis=0)
        return new_centroids

    def fit(self, data):
        n_samples, data_dim = data.shape
        centroids = self._init_centroids(data)

        # 时间统计列表
        time_map_list = []
        time_shuffle_list = []
        time_reduce_list = []

        t_total_start = time.time()

        for iteration in range(self.max_iter):

            # -----------------------------------------------------
            # Map 阶段
            # -----------------------------------------------------
            t0 = time.time()
            n_chunks = self.n_chunks if self.n_chunks is not None else self.n_mappers
            data_chunks = chunk_data(data, n_chunks)
            mapper_outputs = self._map_phase(data_chunks, centroids)
            time_map_list.append(time.time() - t0)

            # -----------------------------------------------------
            # Shuffle 阶段
            # -----------------------------------------------------
            t0 = time.time()
            buckets = self._shuffle_phase(mapper_outputs)
            time_shuffle_list.append(time.time() - t0)

            # -----------------------------------------------------
            # Reduce 阶段
            # -----------------------------------------------------
            t0 = time.time()
            new_centroids = self._reduce_phase(buckets, data_dim)
            time_reduce_list.append(time.time() - t0)

            # 中心移动距离
            shift = np.linalg.norm(new_centroids - centroids)

            if self.verbose:
                print(f"Iteration {iteration + 1}")
                print(f"  Center shift: {shift:.6f}\n")

            centroids = new_centroids

            if shift < self.tol:
                if self.verbose:
                    print(f"Converged at iteration {iteration + 1}, shift={shift:.6f}")
                break

        total_time = time.time() - t_total_start

        self.centroids = centroids
        self.labels = self.predict(data)

        # ---------------------------------------------------------
        # 统计字典
        # ---------------------------------------------------------
        stats = {
            "total_time": total_time,
            "map_time": sum(time_map_list),
            "shuffle_time": sum(time_shuffle_list),
            "reduce_time": sum(time_reduce_list),
            "map_ratio": sum(time_map_list) / total_time,
            "shuffle_ratio": sum(time_shuffle_list) / total_time,
            "reduce_ratio": sum(time_reduce_list) / total_time,
            "n_iters": len(time_map_list)
        }

        return centroids, self.labels, stats

    def predict(self, data):
        labels = []
        for point in data:
            distances = [euclidean_distance(point, c) for c in self.centroids]
            labels.append(np.argmin(distances))
        return np.array(labels)
