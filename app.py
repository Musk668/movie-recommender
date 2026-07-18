"""
Flask 后端主入口
================
提供 REST API 和前端页面渲染。

API 端点：
  GET  /                          → 渲染前端页面
  GET  /api/recommend/user/<id>   → User-based CF 推荐（参数：k, top_n）
  GET  /api/recommend/item/<name> → Item-based CF 推荐（参数：top_n）
  GET  /api/user/<id>/rated       → 查询用户评分历史
  GET  /api/search/<keyword>      → 电影名模糊搜索
  GET  /api/stats                 → 数据集统计信息
"""

from flask import Flask, render_template, request, jsonify
from data_loader import load_and_preprocess
from recommender import MovieRecommender

app = Flask(__name__)

# ---- 应用启动时加载数据并初始化推荐引擎（全局单例） ----
print("[app] 正在加载 MovieLens 数据集...")
ratings, movies = load_and_preprocess()
print("[app] 正在初始化推荐引擎...")
engine = MovieRecommender(ratings, movies)
print("[app] 初始化完成，服务已就绪！")


# =====================================================================
#  前端页面
# =====================================================================

@app.route("/")
def index():
    """渲染主页面"""
    return render_template("index.html")


# =====================================================================
#  REST API
# =====================================================================

@app.route("/api/recommend/user/<int:user_id>")
def api_recommend_user(user_id: int):
    """
    User-based CF 推荐

    查询参数：
        k      : 邻居数量，默认 30
        top_n  : 推荐数量，默认 10
    """
    k = request.args.get("k", 30, type=int)
    top_n = request.args.get("top_n", 10, type=int)

    try:
        result = engine.recommend_for_user(user_id, k=k, top_n=top_n)
        return jsonify({
            "user_id": user_id,
            "k": k,
            "count": len(result),
            "recommendations": result.to_dict(orient="records")
        })
    except ValueError as e:
        return jsonify({"error": str(e)}), 404
    except Exception as e:
        return jsonify({"error": f"内部错误: {str(e)}"}), 500


@app.route("/api/recommend/item/<path:movie_name>")
def api_recommend_item(movie_name: str):
    """
    Item-based CF 推荐（电影名搜索）

    查询参数：
        top_n : 推荐数量，默认 10
    """
    top_n = request.args.get("top_n", 10, type=int)

    try:
        result = engine.recommend_by_movie(movie_name, top_n=top_n)
        return jsonify({
            "query": movie_name,
            "count": len(result),
            "recommendations": result.to_dict(orient="records")
        })
    except ValueError as e:
        return jsonify({"error": str(e)}), 404
    except Exception as e:
        return jsonify({"error": f"内部错误: {str(e)}"}), 500


@app.route("/api/user/<int:user_id>/rated")
def api_user_rated(user_id: int):
    """查询用户评分历史"""
    try:
        result = engine.get_user_rated_movies(user_id)
        return jsonify({
            "user_id": user_id,
            "count": len(result),
            "rated_movies": result.to_dict(orient="records")
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 404


@app.route("/api/search/<keyword>")
def api_search(keyword: str):
    """电影名模糊搜索"""
    result = engine.search_movies(keyword)
    return jsonify({
        "query": keyword,
        "count": len(result),
        "movies": result.to_dict(orient="records")
    })


@app.route("/api/stats")
def api_stats():
    """返回数据集统计信息（供前端展示）"""
    return jsonify({
        "users": engine.get_user_count(),
        "movies": engine.get_movie_count(),
        "ratings": len(ratings),
        "sparsity": f"{len(ratings) / (engine.n_users * engine.n_items):.4%}"
    })


# =====================================================================
#  启动入口
# =====================================================================

if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("  电影推荐系统 — 协同过滤演示")
    print("  访问 http://127.0.0.1:5000 开始使用")
    print("=" * 50 + "\n")
    app.run(host="127.0.0.1", port=5000, debug=True)
