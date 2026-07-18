"""
协同过滤推荐引擎
================
实现 User-based CF 和 Item-based CF 两种推荐策略。

数学原理
--------

【余弦相似度】
两个向量 A 和 B 的余弦相似度定义为：
    cos(A, B) = (A · B) / (||A|| × ||B||)

值域 [-1, 1]，1 表示方向完全一致（兴趣完全相同），0 表示无关。
在推荐场景中，我们先把评分"中心化"（减去该用户的平均分），
这样能消除"有人打分偏高、有人打分偏低"的系统偏差。

【User-based CF 推荐流程】
1. 构建 user-item 评分矩阵（行=用户，列=电影）
2. 计算目标用户与所有其他用户的余弦相似度
3. 取相似度最高的 K 个邻居
4. 对目标用户未看过的电影，用邻居的（中心化）评分加权平均做预测
   预测公式：pred(u, i) = μ_u + Σ(sim(u,v) × (r_{v,i} - μ_v)) / Σ|sim(u,v)|
5. 按预测分降序，输出 Top-N

【Item-based CF 推荐流程】
1. 转置矩阵（行=电影，列=用户）
2. 计算目标电影与所有其他电影的余弦相似度
3. 返回相似度最高的 N 部电影
"""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


class MovieRecommender:
    """
    基于协同过滤的电影推荐引擎

    初始化时自动构建 user-item 评分矩阵，后续所有推荐查询都复用该矩阵。
    """

    def __init__(self, ratings_df: pd.DataFrame, movies_df: pd.DataFrame):
        """
        参数：
            ratings_df : 包含 userId, movieId, rating 列的 DataFrame
            movies_df  : 包含 movieId, title, genres 列的 DataFrame
        """
        self.ratings = ratings_df
        self.movies = movies_df.set_index("movieId")

        # ---- 构建 user-item 评分矩阵 ----
        # 透视表：行索引 = userId，列索引 = movieId，值 = rating
        self.user_item_matrix = ratings_df.pivot_table(
            index="userId", columns="movieId", values="rating"
        )
        self.users = self.user_item_matrix.index.values       # 所有用户 ID 列表
        self.movie_ids = self.user_item_matrix.columns.values  # 所有电影 ID 列表

        # 建立 userId → 矩阵行号 的映射（后续按行号在 numpy 数组上操作更快）
        self.user_idx_map = {uid: i for i, uid in enumerate(self.users)}
        self.movie_idx_map = {mid: i for i, mid in enumerate(self.movie_ids)}

        # ---- 中心化：每个用户的评分减去自己的平均分 ----
        # 目的：消除"乐观用户"（平均 4.5）和"严格用户"（平均 2.5）之间的系统偏差
        self.user_means = self.user_item_matrix.mean(axis=1).values  # shape (n_users,)
        centered = self.user_item_matrix.values - self.user_means[:, np.newaxis]
        # 未评分的项（NaN）填 0 —— 在余弦相似度计算中不影响结果
        self.centered_matrix = np.nan_to_num(centered, nan=0.0)

        self.n_users, self.n_items = self.centered_matrix.shape

        print(f"[recommender] 矩阵构建完成：{self.n_users} 用户 × {self.n_items} 电影")
        sparsity = np.count_nonzero(self.centered_matrix) / (self.n_users * self.n_items)
        print(f"[recommender] 矩阵密度（含未评分项填 0）：{sparsity:.4%}")

    # =====================================================================
    #  内部工具方法
    # =====================================================================

    def _get_user_vector(self, user_id: int):
        """返回指定用户在中心化矩阵中的行向量（1D numpy array）"""
        idx = self.user_idx_map.get(user_id)
        if idx is None:
            raise ValueError(f"用户 {user_id} 不存在于评分数据中")
        return self.centered_matrix[idx]

    def _get_movie_vector(self, movie_id: int):
        """返回指定电影在中心化矩阵中的列向量（1D numpy array）"""
        idx = self.movie_idx_map.get(movie_id)
        if idx is None:
            raise ValueError(f"电影 {movie_id} 不存在于评分数据中")
        return self.centered_matrix[:, idx]

    def _cosine_similarity(self, vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        """
        计算两个向量之间的余弦相似度。

        数学公式：
            cos(a, b) = (a·b) / (||a|| × ||b||)

        由于矩阵已经中心化且未评分项填 0，实际上只会在两人"共同评过"
        的电影上产生非零贡献 —— 这正是协同过滤的核心思想。
        """
        dot = np.dot(vec_a, vec_b)
        norm_a = np.linalg.norm(vec_a)
        norm_b = np.linalg.norm(vec_b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    def _pearson_similarity(self, vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        """
        皮尔逊相关系数（备选相似度度量）

        公式：
            r = Σ((a_i-μ_a)(b_i-μ_b)) / sqrt(Σ(a_i-μ_a)² × Σ(b_i-μ_b)²)

        与"先中心化再做余弦相似度"在数学上等价于在共同评分项上计算
        皮尔逊相关。这里提供一个显式实现供参考。
        """
        # 找出两人都有评分的电影索引
        mask_a = vec_a != 0
        mask_b = vec_b != 0
        common = mask_a & mask_b
        if common.sum() < 2:
            return 0.0
        a_common = vec_a[common]
        b_common = vec_b[common]
        # 在共同评分上再做一次中心化（与矩阵级的中心化略有不同）
        a_centered = a_common - a_common.mean()
        b_centered = b_common - b_common.mean()
        return self._cosine_similarity(a_centered, b_centered)

    # =====================================================================
    #  User-based CF
    # =====================================================================

    def _find_similar_users(self, user_id: int, k: int = 30, min_common: int = 5):
        """
        寻找与目标用户最相似的 K 个邻居。

        步骤：
        1. 取目标用户的评分向量
        2. 遍历所有其他用户，计算余弦相似度
        3. 过滤掉共同评分项过少的用户（min_common 约束）
        4. 按相似度降序取前 K 个

        返回：
            list of (neighbor_user_id, similarity_score)
        """
        target_vec = self._get_user_vector(user_id)
        neighbors = []

        for uid, idx in self.user_idx_map.items():
            if uid == user_id:
                continue
            other_vec = self.centered_matrix[idx]
            # 检查共同评分项数量
            common_count = np.sum((target_vec != 0) & (other_vec != 0))
            if common_count < min_common:
                continue
            sim = self._cosine_similarity(target_vec, other_vec)
            if sim > 0:
                neighbors.append((uid, sim))

        # 按相似度降序排序
        neighbors.sort(key=lambda x: x[1], reverse=True)
        return neighbors[:k]

    def recommend_for_user(self, user_id: int, k: int = 30, top_n: int = 10) -> pd.DataFrame:
        """
        User-based CF 推荐 —— 为指定用户生成个性化推荐列表。

        算法流程（对应 README 中的核心流程 2~6）：
        1. 找出 K 个最相似邻居
        2. 聚合邻居的高分电影，计算加权预测分
           公式：pred(u, i) = μ_u + Σ sim(u, v) × (r_{v,i} - μ_v) / Σ |sim(u, v)|
        3. 排除用户已看过的电影
        4. 按预测分降序，取 Top-N

        参数：
            user_id : 目标用户 ID
            k       : 邻居数量（默认 30）
            top_n   : 推荐电影数量

        返回：
            DataFrame，列：movieId, title, genres, score（推荐分）
        """
        target_idx = self.user_idx_map[user_id]
        target_mean = self.user_means[target_idx]

        # 标记用户已看过的电影（原始评分矩阵中非 NaN 的位置）
        rated_mask = ~self.user_item_matrix.iloc[target_idx].isna().values

        # ---- Step 1: 找邻居 ----
        neighbors = self._find_similar_users(user_id, k=k)
        if not neighbors:
            return pd.DataFrame(columns=["movieId", "title", "genres", "score"])

        # ---- Step 2: 加权预测评分 ----
        # 对所有未评电影，用邻居评分加权平均
        predictions = np.zeros(self.n_items)
        sim_sum = np.zeros(self.n_items)

        for neighbor_id, sim in neighbors:
            nb_idx = self.user_idx_map[neighbor_id]
            nb_centered = self.centered_matrix[nb_idx]
            nb_rated = nb_centered != 0
            predictions[nb_rated] += sim * nb_centered[nb_rated]
            sim_sum[nb_rated] += np.abs(sim)

        # 避免除以零
        valid = sim_sum > 0
        predictions[valid] = predictions[valid] / sim_sum[valid]
        # 加回目标用户的平均分
        predictions[valid] += target_mean

        # ---- Step 3: 排除已看过的电影 ----
        predictions[rated_mask] = -999

        # ---- Step 4: Top-N ----
        top_indices = np.argsort(predictions)[::-1][:top_n]
        top_scores = predictions[top_indices]

        # 只保留有效预测（score > 0）
        valid = top_scores > 0
        top_indices = top_indices[valid]
        top_scores = top_scores[valid]

        # 组装结果
        result = []
        for i, score in zip(top_indices, top_scores):
            movie_id = self.movie_ids[i]
            if movie_id in self.movies.index:
                row = self.movies.loc[movie_id]
                result.append({
                    "movieId": int(movie_id),
                    "title": row["title"],
                    "genres": row["genres"],
                    "score": round(float(score), 2)
                })

        return pd.DataFrame(result, columns=["movieId", "title", "genres", "score"])

    # =====================================================================
    #  Item-based CF
    # =====================================================================

    def _find_similar_movies(self, movie_id: int, k: int = 50) -> list:
        """
        寻找与目标电影评分模式最相似的 K 部电影。

        原理：把矩阵转置，电影视为"用户"，用户视为"物品"。
        两部电影的相似度 = 在看过这两部电影的用户评分上计算余弦相似度。

        返回：
            list of (movie_id, similarity_score)，按相似度降序
        """
        target_vec = self._get_movie_vector(movie_id)
        similar_movies = []

        for mid, idx in self.movie_idx_map.items():
            if mid == movie_id:
                continue
            other_vec = self.centered_matrix[:, idx]
            common_count = np.sum((target_vec != 0) & (other_vec != 0))
            if common_count < 5:
                continue
            sim = self._cosine_similarity(target_vec, other_vec)
            if sim > 0:
                similar_movies.append((mid, sim))

        similar_movies.sort(key=lambda x: x[1], reverse=True)
        return similar_movies[:k]

    def recommend_by_movie(self, movie_name: str, top_n: int = 10) -> pd.DataFrame:
        """
        Item-based CF 推荐 —— 输入电影名，返回最相似的电影列表。

        使用场景：用户喜欢某部电影 → 想知道还有哪些电影与它风格接近。

        参数：
            movie_name : 电影标题（支持模糊匹配，含英文大小写不敏感）
            top_n      : 返回的相似电影数量

        返回：
            DataFrame，列：movieId, title, genres, score（相似度）
        """
        # 模糊匹配电影名（大小写不敏感）
        match = self.movies[
            self.movies["title"].str.lower().str.contains(movie_name.lower(), na=False)
        ]
        if match.empty:
            raise ValueError(f"未找到包含 '{movie_name}' 的电影，请检查拼写")

        # 如果匹配到多部，取第一部（通常是精确度最高的）
        target = match.iloc[0]
        target_movie_id = target.name  # index = movieId
        print(f"[recommender] Item-based CF: 匹配到目标电影 → {target['title']} (ID={target_movie_id})")

        similar = self._find_similar_movies(target_movie_id, k=top_n * 2)

        result = []
        for mid, sim in similar[:top_n]:
            row = self.movies.loc[mid]
            result.append({
                "movieId": int(mid),
                "title": row["title"],
                "genres": row["genres"],
                "score": round(float(sim), 4)
            })

        return pd.DataFrame(result, columns=["movieId", "title", "genres", "score"])

    # =====================================================================
    #  辅助接口
    # =====================================================================

    def get_user_count(self) -> int:
        return self.n_users

    def get_movie_count(self) -> int:
        return self.n_items

    def get_user_rated_movies(self, user_id: int) -> pd.DataFrame:
        """
        返回指定用户评分过的电影列表（用于前端展示用户历史）。
        """
        user_ratings = self.ratings[self.ratings["userId"] == user_id][["movieId", "rating"]]
        result = user_ratings.merge(
            self.movies.reset_index(), on="movieId", how="inner"
        ).sort_values("rating", ascending=False)
        return result[["movieId", "title", "genres", "rating"]]

    def search_movies(self, keyword: str, limit: int = 20) -> pd.DataFrame:
        """
        按关键词搜索电影（供前端输入框使用）。
        """
        mask = self.movies["title"].str.lower().str.contains(keyword.lower(), na=False)
        result = self.movies[mask].head(limit).reset_index()
        return result[["movieId", "title", "genres"]]


if __name__ == "__main__":
    from data_loader import load_and_preprocess

    print("=" * 60)
    print("推荐引擎自测")
    print("=" * 60)

    ratings, movies = load_and_preprocess()
    engine = MovieRecommender(ratings, movies)

    # ---- User-based CF 测试 ----
    test_user = ratings["userId"].iloc[0]  # 取第一个用户
    print(f"\n>>> 对用户 {test_user} 做 User-based CF 推荐（K=30）:")
    recs = engine.recommend_for_user(test_user, k=30, top_n=10)
    print(recs.to_string(index=False))

    # ---- Item-based CF 测试 ----
    print(f"\n>>> Item-based CF: 搜索与 'Toy Story' 相似的电影:")
    try:
        item_recs = engine.recommend_by_movie("Toy Story", top_n=10)
        print(item_recs.to_string(index=False))
    except ValueError as e:
        print(f"错误: {e}")
