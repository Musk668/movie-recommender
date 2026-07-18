# 基于协同过滤的电影推荐系统

MovieLens 数据集 + User-based CF + Item-based CF，纯 Python 实现，适合 AI 方向实习简历。

## 项目概述

使用 MovieLens ml-latest-small 数据集（610 用户，9724 部电影，10 万条评分），基于**协同过滤（Collaborative Filtering）**算法实现两种推荐模式：

| 模式 | 输入 | 输出 | 原理 |
|------|------|------|------|
| **User-based CF** | 用户 ID | 为该用户推荐可能喜欢的 Top-10 电影 | 找相似用户 → 聚合邻居高分 |
| **Item-based CF** | 电影名 | 最相似的 Top-10 电影 | 找评分模式相似的电影 |

## 协同过滤算法原理

### 核心思想

**"物以类聚，人以群分"** —— 如果用户 A 和用户 B 在历史上的评分模式很接近（比如都对科幻片打高分、对恐怖片打低分），那么 A 喜欢的电影，B 大概率也会喜欢。

### User-based CF 计算流程

```
1. 构建 user-item 评分矩阵（行=用户, 列=电影, 值=评分）
   ┌─────────┬────┬────┬────┬────┐
   │         │M1  │M2  │M3  │M4  │
   ├─────────┼────┼────┼────┼────┤
   │ User 1  │ 5  │ 3  │ ∅  │ 4  │
   │ User 2  │ 4  │ ∅  │ 2  │ 5  │
   │ User 3  │ ∅  │ 4  │ 3  │ ∅  │
   └─────────┴────┴────┴────┴────┘

2. 中心化（减去每个用户的平均分）
   目的：消除"乐观用户"（平均 4.5 分）和"严格用户"（平均 2.5 分）的系统偏差

3. 计算目标用户与所有其他用户的余弦相似度
   cos(A,B) = (A·B) / (||A|| × ||B||)
   → 只受两人"共同评过的"电影影响（未评分项填充 0，点积不产生贡献）

4. 取相似度最高的 K 个邻居（默认 K=30）

5. 用邻居的评分加权预测未看过的电影
   pred(u,i) = μ_u + Σ sim(u,v) × (r_{v,i} - μ_v) / Σ |sim(u,v)|

   其中：μ_u 是用户 u 的平均分，r_{v,i} 是邻居 v 对电影 i 的评分

6. 按预测分降序，取 Top-N 推荐
```

### Item-based CF 计算流程

```
1. 将矩阵转置（行=电影, 列=用户）
2. 计算目标电影与所有电影的余弦相似度
3. 返回相似度最高的 N 部电影
```

### 为什么用余弦相似度而不是皮尔逊？

两者在"先中心化再算余弦"时是等价的。我们选用余弦相似度因为计算效率更高、更直观。

## 项目结构

```
movie-recommender/
├── app.py              # Flask 主入口，提供 REST API
├── recommender.py      # 推荐引擎核心（矩阵构建、相似度计算、推荐生成）
├── data_loader.py      # 数据加载与预处理
├── requirements.txt    # Python 依赖
├── data/
│   └── ml-latest-small/ # MovieLens 数据集（ratings.csv + movies.csv）
├── templates/
│   └── index.html      # 前端页面
└── static/
    ├── style.css       # 样式表
    └── app.js          # 前端交互逻辑
```

## 部署步骤

### 1. 环境准备

```bash
# 确保 Python 3.9+ 已安装
python --version

# 克隆项目或直接进入项目目录
cd movie-recommender
```

### 2. 创建虚拟环境（推荐）

```bash
# 创建虚拟环境
python -m venv venv

# 激活虚拟环境
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate
```

### 3. 安装依赖

```bash
pip install -r requirements.txt
```

### 4. 下载数据集

```bash
# 使用 PowerShell（Windows）
Invoke-WebRequest -Uri "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip" -OutFile "data\ml-latest-small.zip"
Expand-Archive -LiteralPath "data\ml-latest-small.zip" -DestinationPath "data" -Force

# 或使用 curl（macOS/Linux）
curl -L -o data/ml-latest-small.zip https://files.grouplens.org/datasets/movielens/ml-latest-small.zip
unzip data/ml-latest-small.zip -d data/
```

### 5. 启动服务

```bash
python app.py
```

### 6. 打开浏览器

访问 **http://127.0.0.1:5000**

- 在「User-based CF」标签输入用户 ID（如 `1`），点击"获取推荐"
- 在「Item-based CF」标签输入电影名（如 `Toy Story`），点击"查找相似电影"

## API 文档

| 端点 | 方法 | 说明 |
|------|------|------|
| `/` | GET | 前端页面 |
| `/api/recommend/user/<user_id>` | GET | User-based CF 推荐（参数：k, top_n） |
| `/api/recommend/item/<movie_name>` | GET | Item-based CF 推荐（参数：top_n） |
| `/api/user/<user_id>/rated` | GET | 查询用户评分历史 |
| `/api/search/<keyword>` | GET | 电影名模糊搜索 |
| `/api/stats` | GET | 数据集统计信息 |

### 示例请求

```bash
# User-based CF：为用户 1 推荐 10 部电影
curl "http://127.0.0.1:5000/api/recommend/user/1?k=30&top_n=10"

# Item-based CF：查找与 Toy Story 相似的电影
curl "http://127.0.0.1:5000/api/recommend/item/Toy%20Story?top_n=10"
```

## 技术栈

- **语言**: Python 3.9+
- **Web 框架**: Flask
- **数据处理**: Pandas, NumPy
- **科学计算**: SciPy（稀疏矩阵）
- **前端**: 原生 HTML/CSS/JS（无框架）
- **数据集**: MovieLens ml-latest-small
- **算法**: 协同过滤（User-based CF + Item-based CF），余弦相似度

## 许可证

MIT
