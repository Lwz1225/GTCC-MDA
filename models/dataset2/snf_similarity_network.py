"""SNF fusion and weighted mutual-KNN used by fold-specific preprocessing."""


from __future__ import annotations


import numpy as np


EPS = np.finfo(np.float64).eps


def _transition_matrix(similarity: np.ndarray) -> np.ndarray:
    """构造 SNF 状态矩阵：对角线为 0.5，其余权重每行合计约为 0.5。"""
    w = similarity.copy()
    np.fill_diagonal(w, 0.0)
    row_sum = w.sum(axis=1)
    p = w / np.maximum(2.0 * row_sum[:, None], EPS)  # 行归一化，使得除对角线元素之外的其他元素之和为1/2
    np.fill_diagonal(p, 0.5) # 对角线元素置为0.5，这样每一行的之和就为1了
    return p


def _knn_transition(similarity: np.ndarray, k: int) -> np.ndarray:
    """构造 SNF 扩散使用的局部 KNN 行随机矩阵。"""
    n = similarity.shape[0]
    k = min(k, n - 1)
    w = similarity.copy()
    np.fill_diagonal(w, -np.inf)
    neighbors = np.argpartition(w, n - k, axis=1)[:, -k:] # 获取每一行最大的K个元素
    local = np.zeros_like(similarity)
    rows = np.arange(n)[:, None]
    local[rows, neighbors] = similarity[rows, neighbors]
    return local / np.maximum(local.sum(axis=1, keepdims=True), EPS)


def snf(similarities: list[np.ndarray], k: int = 20, iterations: int = 20) -> np.ndarray:
    """使用 Similarity Network Fusion 融合两个或多个相似性矩阵。"""
    if len(similarities) < 2:
        raise ValueError("SNF requires at least two similarity matrices")
    shape = similarities[0].shape
    if any(matrix.shape != shape for matrix in similarities):
        raise ValueError("All similarity matrices for one entity must have equal shape")
    if not 1 <= k < shape[0]:
        raise ValueError(f"k must satisfy 1 <= k < {shape[0]}; got {k}")
    if iterations < 1:
        raise ValueError("iterations must be positive")

    # 只做对称化以消除浮点误差，不对输入做 Min-Max 缩放。
    views = [(matrix + matrix.T) / 2.0 for matrix in similarities]
    states = [_transition_matrix(matrix) for matrix in views] # 调用_transition_matrix 的函数，将相似性矩阵归一化为行和为1的概率转移矩阵
    local_states = [_knn_transition(matrix, k) for matrix in views] # 调用 _knn_transition 函数，对每个矩阵只保留前K个最相似的邻居，然后归一化为转移矩阵。
    view_count = len(states)

    for _ in range(iterations):
        total = np.sum(states, axis=0)
        updated = []
        for index in range(view_count):
            other_mean = (total - states[index]) / (view_count - 1)
            propagated = local_states[index] @ other_mean @ local_states[index].T
            updated.append(_transition_matrix(propagated))
        states = updated

    fused = np.mean(states, axis=0)
    fused = (fused + fused.T) / 2.0
    # SNF 状态是概率尺度，因此节点数较多时非对角值通常在 1/n 量级。
    # 将对角线恢复为 1；非对角元素保留连续权重和相对大小。
    np.fill_diagonal(fused, 1.0)
    return fused


def weighted_mutual_knn(similarity: np.ndarray, k: int = 20) -> np.ndarray:
    """构建加权 Mutual-KNN 网络，并为孤立节点补一条最强正权重边。"""
    n = similarity.shape[0]
    if not 1 <= k < n:
        raise ValueError(f"k must satisfy 1 <= k < {n}; got {k}")

    scores = similarity.copy()
    np.fill_diagonal(scores, -np.inf)
    neighbors = np.argpartition(scores, n - k, axis=1)[:, -k:]
    directed = np.zeros((n, n), dtype=bool)
    directed[np.arange(n)[:, None], neighbors] = True
    mutual = directed & directed.T # 只有当两个节点互相将对方选为近邻时，边才保留连接 mij=dij*dji

    graph = np.where(mutual, similarity, 0.0)
    graph = (graph + graph.T) / 2.0
    np.fill_diagonal(graph, 0.0)

    # 严格 Mutual-KNN 可能产生孤立节点，因此为孤立节点补上最强连接。
    isolated = np.flatnonzero(np.count_nonzero(graph, axis=1) == 0)
    for node in isolated:
        neighbor = int(np.argmax(scores[node]))
        weight = max(float(similarity[node, neighbor]), float(similarity[neighbor, node]))
        if weight > 0:
            graph[node, neighbor] = weight
            graph[neighbor, node] = weight
    return graph
