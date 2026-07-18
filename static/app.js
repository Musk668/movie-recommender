/**
 * 电影推荐系统 — 前端交互逻辑
 * ==================================
 * 负责：Tab 切换、API 调用、结果渲染、错误处理
 */

document.addEventListener("DOMContentLoaded", () => {

    // ================================================================
    //  全局元素引用
    // ================================================================
    const tabs = document.querySelectorAll(".tab");
    const panels = document.querySelectorAll(".panel");

    // User CF
    const btnUserRecommend = document.getElementById("btn-user-recommend");
    const userIdInput = document.getElementById("user-id-input");
    const userKInput = document.getElementById("user-k-input");
    const userNInput = document.getElementById("user-n-input");
    const userResultSection = document.getElementById("user-result-section");
    const userResultList = document.getElementById("user-result-list");
    const userRatedSection = document.getElementById("user-rated-section");
    const userRatedList = document.getElementById("user-rated-list");

    // Item CF
    const btnItemRecommend = document.getElementById("btn-item-recommend");
    const movieNameInput = document.getElementById("movie-name-input");
    const itemNInput = document.getElementById("item-n-input");
    const itemResultSection = document.getElementById("item-result-section");
    const itemResultList = document.getElementById("item-result-list");
    const targetMovieName = document.getElementById("target-movie-name");

    // ================================================================
    //  Tab 切换
    // ================================================================
    tabs.forEach(tab => {
        tab.addEventListener("click", () => {
            tabs.forEach(t => t.classList.remove("active"));
            panels.forEach(p => p.classList.remove("active"));
            tab.classList.add("active");
            const targetId = "panel-" + tab.dataset.tab;
            document.getElementById(targetId).classList.add("active");
        });
    });

    // ================================================================
    //  工具函数
    // ================================================================
    function showLoading(el) {
        el.innerHTML = '<div class="loading-state">⏳ 正在计算推荐结果...</div>';
    }

    function showError(el, msg) {
        el.innerHTML = `<div class="error-state">❌ ${escapeHtml(msg)}</div>`;
    }

    function escapeHtml(str) {
        const div = document.createElement("div");
        div.textContent = str;
        return div.innerHTML;
    }

    function renderMovieCards(container, movies, showRatingCol) {
        if (!movies || movies.length === 0) {
            container.innerHTML = '<div class="empty-state">没有找到推荐结果</div>';
            return;
        }
        container.innerHTML = movies.map((m, i) => {
            const rankHtml = showRatingCol
                ? `<div class="movie-rank">${i + 1}</div>`
                : "";
            const ratingCol = showRatingCol && m.rating !== undefined
                ? `<span class="rating-stars">⭐ ${Number(m.rating).toFixed(1)}</span>`
                : "";
            return `
                <div class="movie-card">
                    ${rankHtml}
                    <div class="movie-info">
                        <div class="movie-title">${escapeHtml(m.title)}${ratingCol}</div>
                        <div class="movie-genres">${escapeHtml(m.genres)}</div>
                    </div>
                    <div class="movie-score">
                        ${m.score ?? ""}
                        <div class="label">${showRatingCol ? "推荐分" : "相似度"}</div>
                    </div>
                </div>`;
        }).join("");
    }

    // ================================================================
    //  User-based CF
    // ================================================================
    btnUserRecommend.addEventListener("click", async () => {
        const userId = userIdInput.value.trim();
        const k = userKInput.value.trim() || 30;
        const topN = userNInput.value.trim() || 10;

        if (!userId) {
            userResultSection.style.display = "block";
            showError(userResultList, "请输入用户 ID");
            return;
        }

        userResultSection.style.display = "block";
        showLoading(userResultList);

        btnUserRecommend.disabled = true;
        btnUserRecommend.textContent = "计算中...";

        try {
            const resp = await fetch(
                `/api/recommend/user/${userId}?k=${k}&top_n=${topN}`
            );
            const data = await resp.json();

            if (!resp.ok) {
                showError(userResultList, data.error || "请求失败");
                userRatedSection.style.display = "none";
            } else {
                renderMovieCards(userResultList, data.recommendations, false);

                // 同时加载用户评分历史
                loadUserRated(userId);
            }
        } catch (err) {
            showError(userResultList, `网络错误: ${err.message}`);
        } finally {
            btnUserRecommend.disabled = false;
            btnUserRecommend.textContent = "获取推荐";
        }
    });

    async function loadUserRated(userId) {
        userRatedSection.style.display = "block";
        try {
            const resp = await fetch(`/api/user/${userId}/rated`);
            const data = await resp.json();
            if (resp.ok) {
                renderMovieCards(userRatedList, data.rated_movies, true);
            }
        } catch (e) {
            // 静默失败
        }
    }

    // ================================================================
    //  Item-based CF
    // ================================================================
    btnItemRecommend.addEventListener("click", async () => {
        const movieName = movieNameInput.value.trim();
        const topN = itemNInput.value.trim() || 10;

        if (!movieName) {
            itemResultSection.style.display = "block";
            showError(itemResultList, "请输入电影名称");
            return;
        }

        itemResultSection.style.display = "block";
        showLoading(itemResultList);
        targetMovieName.textContent = "...";

        btnItemRecommend.disabled = true;
        btnItemRecommend.textContent = "搜索中...";

        try {
            const resp = await fetch(
                `/api/recommend/item/${encodeURIComponent(movieName)}?top_n=${topN}`
            );
            const data = await resp.json();

            if (!resp.ok) {
                showError(itemResultList, data.error || "请求失败");
            } else {
                targetMovieName.textContent = data.query;
                renderMovieCards(itemResultList, data.recommendations, false);
            }
        } catch (err) {
            showError(itemResultList, `网络错误: ${err.message}`);
        } finally {
            btnItemRecommend.disabled = false;
            btnItemRecommend.textContent = "查找相似电影";
        }
    });

    // ================================================================
    //  加载统计信息
    // ================================================================
    (async () => {
        try {
            const resp = await fetch("/api/stats");
            const data = await resp.json();
            document.getElementById("stats").textContent =
                `数据集：${data.users} 用户 | ${data.movies} 部电影 | ${data.ratings.toLocaleString()} 条评分 | 密度 ${data.sparsity}`;
        } catch (e) {
            // 静默
        }
    })();

});
