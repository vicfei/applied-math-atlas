<div align="center">

# 🧭 Applied Math Atlas

**同一门数学，三个世界：大模型 · 量化金融 · 具身智能**

扩散模型与期权定价共享同一门随机微积分；RLHF 与 Merton 组合问题住在同一个贝尔曼方程里；
Diffusion Policy 让同一套采样理论第三次出场。
这是一张跨三个世界的应用数学学习地图——以"**从你已经懂的门进陌生的门**"为路径，
以可运行的代码与诚实的自测为界碑。

[English](README.md) · 简体中文

[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)
[![arXiv digest](https://img.shields.io/badge/arXiv%20digest-daily-blue.svg)](digest/README.md)

</div>

---

## 这是什么

- **一位工程师的三域学习地图（learning in public）**：作者的主业横跨 LLM 平台、量化项目贡献与机器人兴趣，本仓是这个人轨迹的数学主线。深度跟随真实学习进度推进——机器人特有主题当前是 Phase 2 骨架，学到哪、填到哪，学习笔记在 [`notes/`](notes/) 公开流动。
- **一张跨域对照图，而非三份资料堆**：组织单位是"数学主题"而不是"领域"。同一主题在三个领域的形态并排放置，桥梁是主角。
- **不硬凑**：矩阵里的空格是真的空——牵强的联系不如没有联系。
- **姊妹仓库**：[awesome-rl-roadmap](https://github.com/vicfei/awesome-rl-roadmap)（从 PPO 到 GRPO 的 RL 工程师路线图）。RL 数学在那边已成体系（含[贝尔曼方程完整推导讲义](https://github.com/vicfei/awesome-rl-roadmap/blob/main/docs/bellman-equations.zh-CN.md)），本仓直接交叉引用、不重复建设。

> v0.1 · 七主题 × 三域，约 80 条精选条目 + 配套推导讲义 + 可运行示例 + [三域 arXiv 日报](digest/README.md)。

## 三域矩阵（本仓的地图）

| 数学主题 | 🤖 LLM / 大模型 | 💰 量化金融 | 🦾 机器人 / 具身 |
|---------|----------------|------------|-----------------|
| 1. 随机过程 / SDE | 扩散模型前向/逆向、score matching | BSM、Vasicek、Heston/SABR | Diffusion Policy |
| 2. 最优控制 / 动态规划 | 贝尔曼方程、RLHF 的 KL 正则目标 | Merton 问题、HJB | LQR、MPC、iLQR/DDP |
| 3. 滤波 / 状态估计 | — | Kalman（配对交易、OU 估计） | Kalman/EKF、粒子滤波、SLAM |
| 4. 凸优化 | 损失函数与正则的几何 | Markowitz 边界、对偶 | 轨迹优化（QP 形态） |
| 5. 蒙特卡洛 / 采样 | 反向 SDE 采样、MCMC、重要性采样 | 定价、方差缩减、Greeks | 粒子滤波重采样 |
| 6. 几何 / 李群 | — | — | SE(3)、螺旋理论（Phase 2） |
| 7. 部分可观测决策 | POMDP 与 RL 的信息状态 | — | 操作与感知不确定性 |

**主题 2 是主干**：贝尔曼方程同时住在 RL、Merton 问题与 iLQR 里——它也是作者已掌握的部分，是通往另外两个世界的现成桥梁。

## 怎么用（作者的默认路线）

已知：LLM 工程 + RL 数学（贝尔曼推导已过）。增量在金融与机器人侧，所以顺序是"从已知门进未知门"：

1. **主题 2**（你已懂一半——另一半的名字叫 HJB）→ 2. **主题 1**（随机微积分：从扩散模型进 BSM，配[讲义](docs/diffusion-to-bsm.zh-CN.md) + [OU 双身份示例](examples/ou_two_identities.py)）→ 3. **主题 5**（反向 SDE 本就是蒙特卡洛的亲戚）→ 4. **主题 3**（滤波）→ 5. **主题 4**（三域里最熟门熟路）→ 6. **主题 7**（POMDP）→ 7. **主题 6**（几何/SE(3)，随学习进度展开）。

每站读完先做"出口自测"，全过再走——答不上的就是 `notes/` 里待划掉的清单项。

---

## 主题 1 · 随机过程与 SDE

**目标：** 掌握 Itô 框架下随机微积分的最小完备集——Brown 运动、Itô 积分与引理、线性 SDE（以 OU 过程为原型）——并用它同时看懂扩散模型与利率/期权模型。
**出口自检：** 能手推 Itô 引理并说清与普通链式法则的差异项（二次变差）从哪来；能从 delta 对冲出发推出 BSM PDE；能说清 DDPM 前向为什么选 OU 型过程（平稳分布存在且已知）。

**一侧一形态**

- LLM 侧：DDPM 的前向加噪就是离散化的 OU 型 SDE；生成是对逆向 SDE 的积分；训练目标（score matching）是逆向漂移的回归。
- 金融侧：Vasicek 利率模型就是 OU 过程本身；BSM 的标的路径是几何 Brown 运动；随机波动率（Heston/SABR）是它的下一站。
- 机器人侧：Diffusion Policy 把"动作序列生成"放进同一数学——对噪声动作做迭代去噪。

**📚 读**

- 📝 [本仓配套讲义《从扩散模型到 BSM：同一门随机微积分》](docs/diffusion-to-bsm.zh-CN.md) — 本站主线，含假设清单与两域推导。
- [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)（DDPM, 2020）— 离散原型，先读懂再连续化。
- [Score-Based Generative Modeling through SDEs](https://arxiv.org/abs/2011.13456)（Song et al., 2021）— **本站中心文献**：把扩散统一进 SDE 视角。
- [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502)（DDIM, 2020）— 确定性采样器 = 概率流 ODE 的离散化。
- [Yang Song 的 score-based 系列博客](https://yang-song.net/) — 从直觉到公式的最佳过渡。
- [Lilian Weng: What are Diffusion Models?](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/) — 图文最友好的总览。
- Shreve《Stochastic Calculus for Finance II》— 连续时间随机分析的严谨底座（Itô 积分/引理的定理级 treatment）。
- Björk《Arbitrage Theory in Continuous Time》— 从随机分析到定价的最短路径，金融侧主线教材。
- Vasicek (1977)、Black-Scholes (1973) 原始论文 — 讲义已覆盖推导，原文选读。
- [Diffusion Policy](https://arxiv.org/abs/2303.04137)（Chi et al., 2023）— 扩散模型在机器人操作策略上的出场。

**⚡ 跑**

- [examples/ou_two_identities.py](examples/ou_two_identities.py) — OU 过程的多重身份一次看清：DDPM 先验（把混合分布腐蚀到平稳态）、Vasicek 利率路径、以及 **oracle score 下的精确反向采样**（无需训练神经网络，纯 numpy）。

---

## 主题 2 · 最优控制与动态规划（主干）

**目标：** 把离散贝尔曼方程（已掌握）升级为连续时间/连续状态的 HJB，并看它在两个陌生世界的出场：Merton 组合问题与 LQR/MPC。
**出口自检：** 能写出贝尔曼方程与 HJB 的逐项对应；能解释 LQR 为什么有解析解（Riccati 方程）；能说清 RLHF 的 KL 正则目标与随机最优控制的形式亲缘。

**一侧一形态**

- LLM 侧：贝尔曼期望/最优方程（见姊妹仓讲义）；RLHF 目标本质是"KL 正则化的控制问题"（参考策略 = 正则项的中心）。
- 金融侧：Merton 问题（1969）——连续时间下最大化终身消费效用，解 HJB 得最优组合权重；高频做市的库存模型（Avellaneda-Stoikov）是其现代变体。
- 机器人侧：LQR 是"线性动力学 + 二次代价"下的精确动态规划；MPC 是滚动求解的近似；iLQR/DDP 是其非线性推广。

**📚 读**

- 📝 [姊妹仓讲义：贝尔曼方程完整推导](https://github.com/vicfei/awesome-rl-roadmap/blob/main/docs/bellman-equations.zh-CN.md) — 本站的已建成的地基，先过出口自测。
- [roadmap Stage 1–2](https://github.com/vicfei/awesome-rl-roadmap) — DP 手感与 GridWorld 可运行示例的交叉引用。
- Bertsekas《Dynamic Programming and Optimal Control》I & II — DP/控制的百科全书，按需查阅。
- Merton (1969) "Lifetime Portfolio Selection under Uncertainty" — 连续时间组合问题原型，短文。
- Avellaneda & Stoikov (2008) — 高频做市库存模型，随机控制在小尺度交易上的出场。
- [Tedrake《Underactuated Robotics》](https://underactuated.mit.edu)（免费在线）LQR/MPC 章 — 机器人侧最佳入口。
- Tassa et al. (2012) iLQR 论文 — 局部轨迹优化的经典，DDP 家族的现代形态。
- Rawlings, Mayne & Diehl《Model Predictive Control》— MPC 的标准教材（选读）。

**⚡ 跑**

- [姊妹仓 GridWorld 示例](https://github.com/vicfei/awesome-rl-roadmap/blob/main/examples/stage1_gridworld.py) — 离散 DP 的手感。
- （Phase 2）`examples/` 倒立摆 LQR：作者学到该站时补——预埋在 `notes/` 清单里。

---

## 主题 3 · 滤波与状态估计

**目标：** 理解"带噪声观测下的递归贝叶斯推断"框架：Kalman 滤波是其在高斯线性下的封闭解，粒子滤波是一般情形的蒙特卡洛近似。
**出口自检：** 能从高斯贝叶斯共轭推导一维 Kalman 增益；能说清什么时候必须放弃 Kalman 用粒子滤波；能把"配对交易的对冲比率估计"翻译成状态估计语言。

**一侧一形态**

- 金融侧：配对交易的动态对冲比率（Kalman 回归）、OU 参数的在线估计、 regime-switching 模型的隐状态推断。
- 机器人侧：状态估计是机器人学的半壁江山——EKF-SLAM、粒子滤波定位（Monte Carlo Localization）、传感器融合。
- LLM 侧：—（牵强的联系不设；隐状态语言模型的理论亲缘留给主题 7）。

**📚 读**

- [rlabbe《Kalman and Bayesian Filters in Python》](https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python)（免费在线书 + notebook）— **首选入口**，推导与代码并行。
- Thrun, Burgard & Fox《Probabilistic Robotics》滤波与定位各章 — 机器人侧经典。
- Ernest Chan《Algorithmic Trading》Kalman 均值回归对冲章 — 金融侧最实用的出场。
- （Phase 2 预埋）[Solà et al. "A Micro Lie Theory for State Estimation"](https://arxiv.org/abs/1812.01537) — 滤波 × 李群的接口，与主题 6 汇合处。

---

## 主题 4 · 凸优化

**目标：** 把"损失函数为什么这样设计"的几何直觉（凸性、强对偶、正则项的几何意义）与两边的经典问题（Markowitz、轨迹 QP）接到同一框架。
**出口自检：** 能写出 KKT 条件并说明 Slater 条件的角色；能解释交叉熵作为 MLE 的凸性来源；能把 Markowitz 与轨迹优化都写成标准 QP 形态。

**一侧一形态**

- LLM 侧：损失曲面与泛化的几何叙事、正则项（L1/L2/KL）作为约束或先验的几何。
- 金融侧：Markowitz 组合选择（1952）是最早的大众化凸优化应用之一；对偶变量有直接的经济含义（影子价格）。
- 机器人侧：MPC 每步求解的 QP；碰撞约束下的轨迹优化。

**📚 读**

- [Boyd & Vandenberghe《Convex Optimization》](https://web.stanford.edu/~boyd/cvxbook/)（免费官方 PDF）— 三域通用的地基教材。
- Markowitz (1952) "Portfolio Selection" — 一页纸的原始论文。
- Tedrake 书轨迹优化相关章（与主题 2 交叉引用）。
- Boyd 的 EE364 课程视频（可选加速器）。

---

## 主题 5 · 蒙特卡洛与采样

**目标：** 统一"采样即计算"的视角：正向是模拟（路径、粒子），逆向是推断（重要性权重、反向 SDE）；方差缩减是贯穿金融与生成的共同手艺。
**出口自检：** 能写出欧式期权的 MC 估计量与 1/√N 收敛；能解释重要性采样与测度变换的形式亲缘；能指出 DDIM 与概率流 ODE 的对应。

**一侧一形态**

- LLM 侧：Langevin 动力学与 score 的关系（主题 1 延伸）；重要性采样在离线 RL 与 RLHF 中的出场。
- 金融侧：路径模拟定价、Greeks 的 pathwise/likelihood-ratio 估计、方差缩减（对偶变量、控制变量、分层）、拟蒙特卡洛。
- 机器人侧：粒子滤波的重采样步骤就是系统性重采样器本身。

**📚 读**

- Robert & Casella《Monte Carlo Statistical Methods》— 采样理论百科（选读）。
- Glasserman《Monte Carlo Methods in Financial Engineering》— 金融侧标准教材，方差缩减一章必读。
- Score SDE 论文的采样相关节（与主题 1 交叉引用）— 反向 SDE/概率流 ODE 就是采样器。

**⚡ 跑**

- [OU 双身份示例](examples/ou_two_identities.py) 的 Part C 就是一次"精确 score 下的 Euler-Maruyama 积分"——把"采样即反向积分"握在手里。

---

## 主题 6 · 几何与李群（Phase 2 骨架）

> **状态声明**：作者尚未学到此站。当前只立骨架与书单；深度将随学习进度在 `notes/` 流入后填充——这是本仓"深度跟随真实学习进度"原则的第一次实践。

**一侧一形态**：机器人独有重镇——SE(3)/SO(3) 上的位姿表示与积分、螺旋理论、指数坐标；SLAM 的因子图几何。

**📚 读（预埋）**

- [Lynch & Park《Modern Robotics》](http://modernrobotics.northwestern.edu/)（免费 PDF + 视频）— 螺旋理论现代教材。
- [Murray, Li & Sastry《A Mathematical Introduction to Robotic Manipulation》](https://www.cds.caltech.edu/~murray/books/MLS/pdf/mls94-complete.pdf)（免费 PDF）— 李群视角的经典。
- [Solà et al. "A Micro Lie Theory"](https://arxiv.org/abs/1812.01537) — 为状态估计读者写的最小李理论。

**出口自检（预埋）**：SE(3)/SO(3) 的定义与指数/对数映射；刚体运动为什么不用欧拉角积分（奇异与非交换）。

---

## 主题 7 · 部分可观测决策

**目标：** 理解 POMDP 框架：信念状态把部分可观测问题归约为全观测 MDP；它与"智能体的记忆"（RNN/Transformer 处理历史）的关系。
**出口自检：** 能说明信念状态的归约论证；能把"带噪声传感器的操作任务"写成 POMDP 形式；能联系 RL 中用序列模型处理部分可观测的工程实践。

**一侧一形态**

- LLM/RL 侧：POMDP 是 RL 的一般形态；信息状态理论；序列模型作为信念状态的近似器。
- 机器人侧：操作与感知不确定性下的规划（在线 POMDP 求解）。
- 金融侧：—（做市库存问题的可观测性处理已归主题 2，不重复）。

**📚 读**

- Sutton & Barto POMDP 章（[roadmap Stage 1](https://github.com/vicfei/awesome-rl-roadmap) 交叉引用）。
- Kaelbling, Littman & Cassandra (1998) "Planning and Acting in Partially Observable Stochastic Domains" — POMDP 经典综述。
- Silver & Veness (2010) POMCP — 蒙特卡洛在线规划，与主题 5 汇合。

---

## 学习笔记（learning in public）

`notes/` 是本仓的活水：每篇笔记对应一次真实学习，划掉的待办就是进度条。当前起点见 [notes/2026-12-10-kickoff.md](notes/2026-12-10-kickoff.md)。

## 保持前沿

- **本仓库 [arXiv 三域日报](digest/README.md)** — 每个工作日自动抓取 cs.LG / q-fin.PR / q-fin.CP / cs.RO 的新论文，按"数学主题 × 领域"双维打标签，按周累积成档。
- 姊妹仓 [awesome-rl-roadmap 的 RL 日报](https://github.com/vicfei/awesome-rl-roadmap/blob/main/digest/README.md) 覆盖 RL-for-LLM 方向，与本仓互补。

## 贡献

欢迎 PR：新增条目必须有一句话"为什么重要"——裸链接不收；矩阵空格不硬凑；机器人 Phase 2 区欢迎"立碑式"的优质书单条目，深水区条目将随作者学习进度启用。见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 致谢与许可

- 本仓的跨域组织方式受益于三个领域众多教材作者与开源社区（Boyd、Tedrake、rlabbe、Mathlib 社区等）的工作，致谢所有被链接资源的作者。
- 代码与内容均以 [MIT](LICENSE) 协议发布。
