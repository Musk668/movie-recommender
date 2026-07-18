"""
数据加载与预处理模块
=====================
负责读取 MovieLens 数据集（ratings.csv + movies.csv），
做必要的清洗和过滤，返回干净可用的 DataFrame。
"""

import os
import pandas as pd


DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "ml-latest-small")


def load_ratings(path: str = None) -> pd.DataFrame:
    """
    加载评分数据 ratings.csv

    字段说明：
    - userId   : 用户 ID（1 ~ 610）
    - movieId  : 电影 ID（1 ~ 193609，中间有缺失）
    - rating   : 评分（0.5 ~ 5.0，步长 0.5）
    - timestamp: Unix 时间戳（这里用不到）

    返回：
        pd.DataFrame，列: userId, movieId, rating, timestamp
    """
    if path is None:
        path = os.path.join(DATA_DIR, "ratings.csv")
    df = pd.read_csv(path)
    print(f"[data_loader] 加载评分数据：{df.shape[0]} 条记录，"
          f"{df['userId'].nunique()} 位用户，{df['movieId'].nunique()} 部电影")
    return df


def load_movies(path: str = None) -> pd.DataFrame:
    """
    加载电影信息 movies.csv

    字段说明：
    - movieId : 电影 ID
    - title   : 电影标题（含年份）
    - genres  : 类型标签，以 | 分隔（如 Adventure|Comedy）

    返回：
        pd.DataFrame，列: movieId, title, genres
    """
    if path is None:
        path = os.path.join(DATA_DIR, "movies.csv")
    df = pd.read_csv(path)
    print(f"[data_loader] 加载电影数据：{df.shape[0]} 部电影")
    return df


def filter_sparse(ratings: pd.DataFrame,
                  min_user_ratings: int = 10,
                  min_movie_ratings: int = 5) -> pd.DataFrame:
    """
    过滤掉评分数量过少的用户和电影，降低矩阵稀疏度。

    为什么要做这一步？
    —— 如果一个用户只评了 2 部电影，那他跟任何用户重叠的评分项都很
       少，计算出的相似度不可靠。同理，一部电影如果只有 3 个评分，
       也很难稳定地出现在推荐里。

    参数：
        ratings         : 原始评分 DataFrame
        min_user_ratings: 用户最少评分数量，低于此值的用户被丢弃
        min_movie_ratings: 电影最少被评次数，低于此值的电影被丢弃

    返回：
        过滤后的 ratings DataFrame
    """
    original_len = len(ratings)

    # 过滤评分过少的用户
    user_counts = ratings["userId"].value_counts()
    valid_users = user_counts[user_counts >= min_user_ratings].index
    ratings = ratings[ratings["userId"].isin(valid_users)]

    # 过滤评分过少的电影
    movie_counts = ratings["movieId"].value_counts()
    valid_movies = movie_counts[movie_counts >= min_movie_ratings].index
    ratings = ratings[ratings["movieId"].isin(valid_movies)]

    print(f"[data_loader] 稀疏过滤：{original_len} → {len(ratings)} 条记录 "
          f"(去掉评分<{min_user_ratings}的用户和评分<{min_movie_ratings}的电影)")
    return ratings


def load_and_preprocess(min_user_ratings: int = 10,
                        min_movie_ratings: int = 5):
    """
    一站式加载 + 预处理，返回项目其他模块直接可用的数据。

    返回：
        ratings : pd.DataFrame（过滤后）
        movies  : pd.DataFrame（完整电影信息，未过滤）
    """
    ratings = load_ratings()
    movies = load_movies()
    ratings = filter_sparse(ratings, min_user_ratings, min_movie_ratings)
    return ratings, movies


if __name__ == "__main__":
    # 快速测试：跑一遍看看数据规模
    r, m = load_and_preprocess()
    print(f"\n最终数据：{len(r)} 条评分，"
          f"{r['userId'].nunique()} 位用户，{r['movieId'].nunique()} 部电影")
    print(f"评分密度：{len(r) / (r['userId'].nunique() * r['movieId'].nunique()):.4%}")
    print(f"\n前 5 条评分：\n{r.head()}")
    print(f"\n前 5 部电影：\n{m.head()}")
