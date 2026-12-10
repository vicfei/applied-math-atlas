# 从扩散模型到 BSM：同一门随机微积分（配套讲义）

> [Applied Math Atlas](../README.zh-CN.md) 配套推导 · 对应 [主题 1](../README.zh-CN.md#主题-1--随机过程与-sde)。
> 一个引擎（Itô 引理），三次出场（DDPM / BSM / Diffusion Policy）。
>
> **阅读门槛**：本科概率论 + 微积分。不假设先修随机分析；每个"教科书常略过"的步骤都显式写出。
> 全文数学定界采用紧贴的 `$…$` / `$$…$$`（GitHub 渲染要求）。

## 0. 引子

三个看似不相干的事实：

1. DDPM 的前向加噪过程，取连续时间极限后是一个 OU 型随机微分方程；
2. Black-Scholes-Merton 的定价 PDE，推导的全部机械就是一次 Itô 引理加一次无套利论证；
3. Diffusion Policy 让机器人从一个"多模态"的动作分布里采样，用的正是 1 的逆向。

本文把三者放在同一门随机微积分下走一遍。读完你应当能：手推 BSM PDE、说清 VP-SDE 与 OU 的关系、并理解 [OU 双身份示例](../examples/ou_two_identities.py) 里"无需训练的精确反向采样"为什么成立。

## 1. 对象与记号

**Brown 运动** $W_t$：连续路径、独立增量、$W_t - W_s \sim N(0, t-s)$。它的一条核心性质是**二次变差**：

$$
\sum_{i}(W_{t_{i+1}} - W_{t_i})^2 \;\to\; t \quad (\text{网格加细时})
$$

直觉：每步增量方差为 $\Delta t$，增量的**平方**均值也是 $\Delta t$ 量级——平方不再可忽略。这决定了下面所有"二阶项"的存在。

**Itô 过程**：形如

$$
dX_t = f(X_t,t)\,dt + g(X_t,t)\,dW_t
$$

的随机过程。记号 $dW$ 应理解为离散化 $W_{t+\Delta} - W_t$ 的极限记法。

## 2. 引擎：Itô 引理（一维）

设 $X_t$ 为 Itô 过程、$h \in C^2$。则

$$
dh(X_t,t) = \Big(h_t + f\,h_x + \tfrac12 g^2 h_{xx}\Big)dt + g\,h_x\,dW_t
$$

与普通链式法则的差异就是 $\tfrac12 g^2 h_{xx}dt$ 这一项——它来自二次变差：泰勒展开到二阶时 $(dW)^2 \approx dt$ 不再是高阶小量。**记住这句话就够了：Itô 引理 = 链式法则 + 二次变差修正。**

## 3. 原型：OU 过程

$$
dX_t = \theta(\mu - X_t)\,dt + \sigma\,dW_t, \qquad \theta>0
$$

线性 SDE，精确解存在（变异常数法）：

$$
X_t = \mu + (X_0-\mu)e^{-\theta t} + \sigma\int_0^t e^{-\theta(t-s)}\,dW_s
$$

均值与方差满足常微分方程（方差方程由 Itô isometry 给出）：

$$
\frac{dm}{dt} = \theta(\mu - m), \qquad \frac{dv}{dt} = -2\theta v + \sigma^2
$$

令 $dv/dt = 0$ 得**平稳分布**：

$$
X_\infty \sim N\!\Big(\mu,\; \frac{\sigma^2}{2\theta}\Big)
$$

三个数字值得记住：均值回复速率 $\theta$、长期均值 $\mu$、平稳方差 $\sigma^2/2\theta$。OU 是后面所有故事的物理载体。

## 4. 第一次出场：BSM 的定价 PDE

**假设清单**（每一条都是推导的一部分，不是装饰）：

| # | 假设 | 用在哪 |
|---|------|--------|
| A1 | 标的服从几何 Brown 运动 $dS = \mu S\,dt + \sigma S\,dW$（$\mu,\sigma$ 常数） | Itô 展开 |
| A2 | 可连续交易、无摩擦（无手续费/无税、可 fractional shares） | 自融资 + 精确对冲 |
| A3 | 无套利 | 组合收益 = 无风险收益 |
| A4 | 无风险利率 $r$ 常数 | 终值折现 |

设期权价值 $V(S,t)$（$C^2$ in $S$、$C^1$ in $t$）。构造组合 $\Pi = V - \Delta \cdot S$（卖 $\Delta$ 份标的对冲一份期权）。对 $V$ 用 Itô 引理：

$$
dV = \Big(V_t + \mu S V_S + \tfrac12\sigma^2 S^2 V_{SS}\Big)dt + \sigma S V_S\,dW
$$

于是

$$
d\Pi = \Big(V_t + \mu S V_S + \tfrac12\sigma^2 S^2 V_{SS} - \Delta\,\mu S\Big)dt + \sigma S\,(V_S - \Delta)\,dW
$$

**关键一步（delta 对冲）**：取 $\Delta = V_S$，随机项归零：

$$
d\Pi = \Big(V_t + \tfrac12\sigma^2 S^2 V_{SS}\Big)dt
$$

组合已无风险。由 A3（无套利）+ A4：无风险组合必须赚无风险利率，$d\Pi = r\Pi\,dt = r(V - SV_S)\,dt$。移项即 **BSM 偏微分方程**：

$$
\boxed{\;V_t + rS V_S + \tfrac12\sigma^2 S^2 V_{SS} - rV = 0\;}
$$

**注意 $\mu$ 消失了**：定价与标的的预期漂移无关。这不是巧合而是结构性的——对冲消掉了风险，剩下的只能按无风险利率生长。"风险中性测度"是对这一现象的测度论表述（Girsanov 变换把漂移换成 $rS$，期望贴现即得解），本仓计划用一篇专门讲义处理测度变换，此处按下不表。

## 5. 第二次出场：扩散模型的 SDE 统一

DDPM 的前向马尔可夫链（$x_t = \sqrt{1-\beta_t}\,x_{t-1} + \sqrt{\beta_t}\,\epsilon$）在 $\beta_t \to \beta(t)\,dt$ 的连续极限下化为 **VP-SDE**（Song et al., 2021）：

$$
dx = -\tfrac12\beta(t)\,x\,dt + \sqrt{\beta(t)}\,dW
$$

这正是 $\mu=0,\ \theta=\beta/2$ 的 OU 过程（时间变体系数）。由第 3 节立即得到两个设计动机：

- **平稳分布存在且已知**：$\beta$ 恒定时平稳分布为 $N(0,1)$——前向把任何数据分布腐蚀为标准正态，这就是"先验已知"的生成模型；
- **边际高斯、闭式可算**：线性 SDE 保持高斯性，$p_t(x\mid x_0)$ 有精确公式，训练目标（噪声预测/score 回归）才成为良定义的监督学习。

**score 与逆向 SDE**。定义 score $s(x,t) = \nabla_x \log p_t(x)$。Anderson (1982) 的时间反演给出：前向 SDE 的逆向也是 SDE，且漂移只需在前向漂移上减去 $g^2 \nabla_x \log p_t$。对 VP-SDE：

$$
dx = \Big[-\tfrac12\beta(t)\,x - \beta(t)\,\nabla_x\log p_t(x)\Big]dt + \sqrt{\beta(t)}\,d\bar W
$$

$\bar W$ 是逆向时间的 Brown 运动。**注意积分方向的约定**：上式沿 Song et al. 的写法，$dt$ 取逆向定向（从 $T$ 积到 $0$）；若改用递增的逆向时间变量 $\tau = T-t$，漂移变为 $g^2\nabla_x\log p_{T-\tau} - f$——两种写法等价，但混用会得到符号相反的漂移（[配套示例](../examples/ou_two_identities.py) 采用后者实现，并附一个平稳态可逆性自检）。训练一个网络近似 $\nabla_x\log p_t$（score matching / 噪声预测的等价形式），从 $x_T \sim N(0,1)$ 积分到 $t=0$，就完成了生成。DDIM 则对应确定性版本——**概率流 ODE**，采样不再需要随机项。

**Oracle 演示的合法性**（[示例](../examples/ou_two_identities.py) 的内核）：OU 是线性 SDE，若数据分布是 $K$ 个高斯的混合，则每个分量独立做第 3 节的仿射演化，$p_t$ 仍是 $K$ 分量混合高斯，参数全部闭式；score 是各分量 score 按后验责任（softmax 权重）的平均。于是**不训练任何网络也能精确执行逆向 SDE**——这是把"采样 = 反向积分"握在手里最便宜的方式。

## 6. 第三次出场：Diffusion Policy

Chi et al. (2023) 把机器人操作策略 $\pi(a \mid o)$ 的动作块（action chunk）$a \in \mathbb{R}^{T \times d}$ 当作"数据"做 DDPM：前向加噪到标准正态，网络以观测为条件学去噪，执行时采样。为什么不用高斯策略？因为操作任务的动作分布是**多模态**的（绕左绕右都行），单高斯会输出"平均动作"（两头不通吃）；扩散分布天然多模态。数学上，这就是第 5 节的全部机械换了一个数据空间——所以本仓把它作为主题 1 的机器人侧形态，而不另立门户。

## 7. 前提与边界清单

| 前提 / 边界 | 使用位置 | 备注 |
|-------------|----------|------|
| 二次变差 $(dW)^2 = dt$ | Itô 引理；BSM 的 $(dS)^2$ 项 | 全文引擎的引擎 |
| A1–A4（GBM、连续交易、无套利、常数 r） | 第 4 节 | 放松任何一条即得另一门学科（随机波动率、交易成本、离散对冲） |
| $\mu$ 从定价中消失 | 第 4 节结论 | 风险中性测度的现象面；测度变换留待专门讲义 |
| 前向边际高斯 | 第 5 节 | 仅线性 SDE 成立；一般 SDE 需训练 score |
| oracle score 闭式 | 第 5 节 / 示例 | 仅高斯混合数据 + 线性 SDE 成立；教学演示用 |
| 本文未覆盖 | 反向 SDE 的严格推导（Anderson 定理）、Fokker-Planck 方程、Girsanov | 按"深度跟随学习进度"原则，留给后续讲义与笔记 |

## 8. 延伸阅读

- [Score-Based Generative Modeling through SDEs](https://arxiv.org/abs/2011.13456) — 第 5 节的系统化来源。
- Shreve《Stochastic Calculus for Finance II》第 3–4 章 — 第 1–2 节的定理级底座。
- Björk《Arbitrage Theory in Continuous Time》 — 第 4 节之后的标准路径。
- [Diffusion Policy](https://arxiv.org/abs/2303.04137) — 第 6 节的完整展开。
- [OU 双身份示例](../examples/ou_two_identities.py) — 本文第 3/5 节的可运行化身。
