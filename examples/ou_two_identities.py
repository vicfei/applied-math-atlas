#!/usr/bin/env python3
"""OU 过程的多重身份：DDPM 先验 / Vasicek 利率 / 精确反向采样（oracle score）.

配套 docs/diffusion-to-bsm.zh-CN.md 第 3、5 节的可运行化身。仅依赖 numpy。

三个部分对应同一门随机微积分的三次出场：

Part A（金融侧 · Vasicek）
    dX = θ(μ−X)dt + σdW 的路径模拟与平稳分布 N(μ, σ²/2θ) 的实证对照。
    Vasicek (1977) 的短期利率模型就是 OU 本身。

Part B（LLM 侧 · DDPM 先验）
    把"数据分布"（两组高斯混合）在前向 OU 下腐蚀到平稳态——
    这正是 DDPM/VP-SDE 的前向过程（Song et al., 2021）。
    线性 SDE 保持混合高斯性，边际参数全部闭式（见讲义第 5 节）。

Part C（主题 5 · 精确反向 SDE 采样）
    混合高斯的 score 有闭式（分量 score 按后验责任加权），
    因此无需训练任何网络即可精确执行 Anderson (1982) 逆向 SDE。
    按递增逆向时间 τ = T − t（t = T − τ）参数化时：
        dX = [σ²·∇log p_{T−τ}(X) − θ(μ−X)]dτ + σ dW̄
    从平稳分布出发反向积分，恢复原始混合分布。
    自检之一：平稳态下 OU 时间可逆，上式漂移退化为 θ(μ−X)（与正向一致）。
    机器人侧的 Diffusion Policy 做的正是这件事，只是 score 换成了
    以观测为条件的神经网络（讲义第 6 节）。

用法：python3 examples/ou_two_identities.py
"""

from __future__ import annotations

import numpy as np

# ---- 前向过程参数（三个身份共用）----
THETA = 1.0   # 均值回复速率
MU = 0.0      # 长期均值
SIGMA = 2.0   # 扩散系数 → 平稳方差 σ²/2θ = 2.0

# ---- "数据分布"：两组高斯混合 ----
W = np.array([0.3, 0.7])          # 分量权重
M0 = np.array([-2.0, 3.0])        # 分量均值
V0 = np.array([0.5, 1.0])         # 分量方差

T = 5.0                          # 前向积分时长（e^{-θT}≈0.7%，足够腐蚀）
SEED = 20261210


def sample_data(rng: np.random.Generator, n: int) -> np.ndarray:
    comp = rng.choice(len(W), size=n, p=W)
    return M0[comp] + np.sqrt(V0[comp]) * rng.standard_normal(n)


def marginal_mixture(t: float) -> tuple[np.ndarray, np.ndarray]:
    """前向 OU 下 p_t 的分量参数（讲义第 3 节的仿射演化，闭式精确）。"""
    decay, var_gain = np.exp(-THETA * t), (1.0 - np.exp(-2 * THETA * t)) * SIGMA**2 / (2 * THETA)
    return MU + (M0 - MU) * decay, V0 * decay**2 + var_gain


def mixture_score(x: np.ndarray, t: float) -> np.ndarray:
    """oracle score ∇log p_t(x)：分量 score 按后验责任 softmax 加权（讲义第 5 节）。"""
    m_t, v_t = marginal_mixture(t)
    log_resp = np.log(W) - 0.5 * np.log(v_t) - (x[..., None] - m_t) ** 2 / (2 * v_t)
    resp = np.exp(log_resp - log_resp.max(axis=-1, keepdims=True))
    resp /= resp.sum(axis=-1, keepdims=True)
    comp_scores = -(x[..., None] - m_t) / v_t
    return (resp * comp_scores).sum(axis=-1)


def ascii_hist(samples: np.ndarray, lo: float, hi: float, width: int = 56, bins: int = 48) -> None:
    counts, _ = np.histogram(np.clip(samples, lo, hi), bins=bins, range=(lo, hi))
    peak = counts.max()
    for c, b in zip(counts, np.linspace(lo, hi, bins, endpoint=False)):
        bar = "#" * int(round(width * c / peak))
        print(f"  {b:+6.1f} |{bar}")


def main() -> None:
    rng = np.random.default_rng(SEED)
    stat_var = SIGMA**2 / (2 * THETA)
    print("=" * 62)
    print(f"OU: dX = {THETA}·({MU}−X)dt + {SIGMA}·dW   平稳分布 N({MU}, {stat_var:.1f})")
    print("=" * 62)

    # ---- Part A: Vasicek 视角——路径 + 平稳分布实证 ----
    print("\n[Part A] Vasicek：路径模拟与平稳分布对照")
    n_paths, steps_a = 50, 600
    dt_a = 0.02
    x = np.full(n_paths, MU - 1.5)  # 从偏离长期均值处出发，观察回拉
    for _ in range(steps_a):
        x += THETA * (MU - x) * dt_a + SIGMA * np.sqrt(dt_a) * rng.standard_normal(n_paths)
        if _ % 120 == 0:
            print(f"  t={_ * dt_a:4.1f}  路径均值 {x.mean():+.2f}  路径方差 {x.var():.2f}")
    n_stat = 200_000
    y = np.full(n_stat, MU - 1.5)
    for _ in range(steps_a):
        y += THETA * (MU - y) * dt_a + SIGMA * np.sqrt(dt_a) * rng.standard_normal(n_stat)
    print(f"  长跑实证: 均值 {y.mean():+.3f} (理论 {MU})  方差 {y.var():.3f} (理论 {stat_var})")
    assert abs(y.mean() - MU) < 0.05 and abs(y.var() - stat_var) < 0.2, "平稳分布不符"
    print("  PASS: 经验平稳分布与 N(μ, σ²/2θ) 吻合")

    # ---- Part B: DDPM 先验视角——前向腐蚀数据分布 ----
    print("\n[Part B] DDPM 先验：混合分布被前向 OU 腐蚀")
    for t in (0.0, 0.5, 2.0, T):
        m_t, v_t = marginal_mixture(t)
        print(f"  t={t:3.1f}  分量均值 {np.round(m_t, 2)}  分量方差 {np.round(v_t, 2)}")
    print("  → t=T 时各分量均收敛到 μ=0、方差收敛到 σ²/2θ：先验 N(0,2) 已知（讲义第 5 节）")

    # ---- Part C: 精确反向 SDE 采样（oracle score）----
    print("\n[Part C] 反向 SDE：从 N(0,2) 出发精确恢复数据混合分布")
    n = 200_000
    x_T = MU + np.sqrt(stat_var) * rng.standard_normal(n)   # 从平稳态出发
    steps_c = 400
    dt_c = T / steps_c
    x = x_T
    ts = np.linspace(T, 0.0, steps_c, endpoint=False)       # 时间倒走
    for t in ts:
        # 逆向时间递增参数化：drift = g²·∇log p_t − f（见文件头注释的自检）
        drift = SIGMA**2 * mixture_score(x, t) - THETA * (MU - x)
        x = x + drift * dt_c + SIGMA * np.sqrt(dt_c) * rng.standard_normal(n)

    data = sample_data(rng, n)
    m0, v0 = M0, V0
    log_r = np.log(W) - 0.5 * np.log(v0) - (x[:, None] - m0) ** 2 / (2 * v0)
    r = np.exp(log_r - log_r.max(axis=1, keepdims=True))
    r /= r.sum(axis=1, keepdims=True)
    w_rec = r.mean(axis=0)

    print(f"  恢复均值 {x.mean():+.3f} vs 数据 {data.mean():+.3f}")
    print(f"  恢复方差 {x.var():.3f} vs 数据 {data.var():.3f}")
    print(f"  恢复混合权重 {np.round(w_rec, 3)} vs 真值 {W}")
    print("\n  数据分布（上）与反向恢复分布（下）的 ASCII 对照：")
    ascii_hist(data, -6, 8)
    print("  " + "-" * 56)
    ascii_hist(x, -6, 8)

    ok = (
        abs(x.mean() - data.mean()) < 0.05
        and abs(x.var() - data.var()) < 0.15
        and np.all(np.abs(w_rec - W) < 0.02)
    )
    assert ok, "反向采样未通过数值自检"
    print("\n  PASS: 无网络、纯闭式 score 的反向 SDE 恢复了原始混合分布")
    print("  （机器人侧的 Diffusion Policy = 同一机械，score 换成条件网络）")


if __name__ == "__main__":
    main()
