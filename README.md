<div align="center">

# 🧭 Applied Math Atlas

**One mathematics, three worlds: LLMs · Quant Finance · Embodied AI**

Diffusion models and option pricing share one stochastic calculus; RLHF and
the Merton problem live inside the same Bellman equation; Diffusion Policy
gives the same sampling theory its third appearance.
This is a cross-world learning map of applied mathematics — the path runs
"**from the door you know into the door you don't**", with runnable code
and honest self-checks as the milestones.

English · [简体中文](README.zh-CN.md)

[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)
[![arXiv digest](https://img.shields.io/badge/arXiv%20digest-daily-blue.svg)](digest/README.md)

</div>

---

## What this is

- **One engineer's three-world learning map (learning in public)**: the author's work spans LLM platforms, quant-project contributions, and a robotics interest; this repo is the mathematical spine of that trajectory. Depth follows real learning progress — robotics-specific themes are currently Phase-2 skeletons that fill in as the author studies, with notes flowing openly in [`notes/`](notes/).
- **A cross-domain map, not three link piles**: the organizing unit is the *mathematical theme*, not the field. The same theme appears side by side in all three worlds; the bridge is the protagonist.
- **No forced bridges**: empty cells in the matrix are genuinely empty — a strained connection is worse than none.
- **Sister repo**: [awesome-rl-roadmap](https://github.com/vicfei/awesome-rl-roadmap) (the engineer's path from PPO to GRPO). RL math is already systematized there — including [a complete derivation of the Bellman equations](https://github.com/vicfei/awesome-rl-roadmap/blob/main/docs/bellman-equations.md) — and this repo cross-links instead of duplicating.

> v0.1 · seven themes × three worlds, ~80 curated entries + companion derivations + runnable examples + a [three-domain arXiv digest](digest/README.md).

## The three-world matrix (the map)

| Theme | 🤖 LLMs | 💰 Quant finance | 🦾 Robotics / embodied |
|-------|---------|------------------|------------------------|
| 1. Stochastic processes / SDEs | Diffusion forward/reverse, score matching | BSM, Vasicek, Heston/SABR | Diffusion Policy |
| 2. Optimal control / DP | Bellman equations, KL-regularized RLHF | Merton problem, HJB | LQR, MPC, iLQR/DDP |
| 3. Filtering / state estimation | — | Kalman (pairs trading, OU estimation) | Kalman/EKF, particle filters, SLAM |
| 4. Convex optimization | Geometry of losses and regularizers | Markowitz frontier, duality | Trajectory optimization (QP form) |
| 5. Monte Carlo / sampling | Reverse-SDE sampling, MCMC, importance sampling | Pricing, variance reduction, Greeks | Particle-filter resampling |
| 6. Geometry / Lie groups | — | — | SE(3), screw theory (Phase 2) |
| 7. Decisions under partial observability | POMDPs and information states in RL | — | Manipulation & perception uncertainty |

**Theme 2 is the spine**: the Bellman equation simultaneously lives in RL, the Merton problem, and iLQR — and it is the part the author has already mastered, the ready-made bridge into the other two worlds.

## How to use it (the author's default route)

Known: LLM engineering + RL math (Bellman derivation passed). The increments are finance and robotics, so the order goes "from the known door into the unknown":

1. **Theme 2** (you know half of it — the other half is called HJB) → 2. **Theme 1** (stochastic calculus: from diffusion models into BSM, with the [notes](docs/diffusion-to-bsm.md) and the [OU two-identities example](examples/ou_two_identities.py)) → 3. **Theme 5** (reverse SDEs are cousins of Monte Carlo anyway) → 4. **Theme 3** (filtering) → 5. **Theme 4** (the most familiar of the three worlds) → 6. **Theme 7** (POMDPs) → 7. **Theme 6** (geometry/SE(3), unfolds with learning progress).

Pass each theme's exit check before moving on — anything you can't answer becomes an unchecked item on the `notes/` list.

---

## Theme 1 · Stochastic processes & SDEs

**Goal:** own the minimal complete kit of Itô-calculus stochastic analysis — Brownian motion, the Itô integral and lemma, linear SDEs with the OU process as prototype — and use it to read diffusion models and rate/option models at the same time.
**Exit check:** derive Itô's lemma by hand and say where the correction term (quadratic variation) comes from; derive the BSM PDE from delta hedging; explain why DDPM's forward process is OU-shaped (stationary distribution exists and is known).

**One theme, three forms**

- LLM side: DDPM's forward noising is a discretized OU-type SDE; generation integrates the reverse SDE; the training objective (score matching) regresses the reverse drift.
- Finance side: the Vasicek short-rate model *is* the OU process; BSM's underlying follows geometric Brownian motion; stochastic volatility (Heston/SABR) is the next station.
- Robotics side: Diffusion Policy places action-sequence generation into the same mathematics — iterative denoising of noisy action trajectories.

**📚 Read**

- 📝 [This repo's companion notes: From Diffusion Models to Black-Scholes — One Stochastic Calculus](docs/diffusion-to-bsm.md) — the station's spine, with derivations for both worlds and an assumptions checklist.
- [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239) (DDPM, 2020) — the discrete prototype; understand it before continuum-izing.
- [Score-Based Generative Modeling through SDEs](https://arxiv.org/abs/2011.13456) (Song et al., 2021) — **the central reference**: unifies diffusion into the SDE view.
- [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502) (DDIM, 2020) — deterministic sampler = discretized probability-flow ODE.
- [Yang Song's score-based blog series](https://yang-song.net/) — the best bridge from intuition to formulas.
- [Lilian Weng: What are Diffusion Models?](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/) — the friendliest illustrated overview.
- Shreve, *Stochastic Calculus for Finance II* — the rigorous foundation (theorem-grade Itô integral/lemma).
- Björk, *Arbitrage Theory in Continuous Time* — the shortest path from stochastic analysis to pricing; the finance-side backbone.
- Vasicek (1977) and Black-Scholes (1973) originals — covered by the companion notes; read optionally.
- [Diffusion Policy](https://arxiv.org/abs/2303.04137) (Chi et al., 2023) — diffusion models' robotics debut.

**⚡ Run**

- [examples/ou_two_identities.py](examples/ou_two_identities.py) — see the OU process's several identities at once: DDPM prior (corrupting a mixture to stationarity), Vasicek rate paths, and **exact reverse sampling with an oracle score** (no neural network, pure numpy).

---

## Theme 2 · Optimal control & dynamic programming (the spine)

**Goal:** upgrade the discrete Bellman equations (already mastered) to continuous time/state — HJB — and watch it appear in two unfamiliar worlds: the Merton problem and LQR/MPC.
**Exit check:** write the term-by-term correspondence between the Bellman equation and HJB; explain why LQR admits a closed-form solution (Riccati); articulate the kinship between KL-regularized RLHF and stochastic optimal control.

**One theme, three forms**

- LLM side: the Bellman expectation/optimality equations (see the sister repo's notes); the RLHF objective is essentially a KL-regularized control problem (reference policy = regularizer center).
- Finance side: the Merton problem (1969) — continuous-time lifetime consumption-utility maximization, solved via HJB for optimal portfolio weights; the Avellaneda-Stoikov market-making inventory model is its modern variant.
- Robotics side: LQR is exact dynamic programming under linear dynamics and quadratic cost; MPC solves it on a rolling horizon; iLQR/DDP generalize to nonlinear dynamics.

**📚 Read**

- 📝 [Sister repo: complete derivation of the Bellman equations](https://github.com/vicfei/awesome-rl-roadmap/blob/main/docs/bellman-equations.md) — the already-built foundation; pass its exit check first.
- [roadmap Stages 1–2](https://github.com/vicfei/awesome-rl-roadmap) — DP hands-on feel and the GridWorld example.
- Bertsekas, *Dynamic Programming and Optimal Control* I & II — the DP/control encyclopedia; consult as needed.
- Merton (1969), "Lifetime Portfolio Selection under Uncertainty" — the continuous-time portfolio prototype; short.
- Avellaneda & Stoikov (2008) — the market-making inventory model; stochastic control on small-scale trading.
- [Tedrake, *Underactuated Robotics*](https://underactuated.mit.edu) (free online), LQR/MPC chapters — the best robotics-side entry.
- Tassa et al. (2012), iLQR — the modern classic of local trajectory optimization (DDP family).
- Rawlings, Mayne & Diehl, *Model Predictive Control* — the standard MPC text (selective reading).

**⚡ Run**

- [Sister repo's GridWorld example](https://github.com/vicfei/awesome-rl-roadmap/blob/main/examples/stage1_gridworld.py) — discrete-DP hands-on.
- (Phase 2) cart-pole LQR in `examples/` — added when the author reaches that station; pre-seeded in the `notes/` checklist.

---

## Theme 3 · Filtering & state estimation

**Goal:** understand "recursive Bayesian inference under noisy observations": the Kalman filter as the closed-form Gaussian-linear case, particle filters as the Monte Carlo approximation for everything else.
**Exit check:** derive the 1-D Kalman gain from Gaussian conjugacy; say when you must abandon Kalman for particles; translate "estimating the hedge ratio in pairs trading" into state-estimation language.

**One theme, three forms**

- Finance side: dynamic hedge ratios in pairs trading (Kalman regression), online OU parameter estimation, hidden-state inference in regime-switching models.
- Robotics side: state estimation is half the field — EKF-SLAM, particle-filter localization (Monte Carlo Localization), sensor fusion.
- LLM side: — (no forced bridge; the theoretical kinship of latent-state language models belongs to Theme 7).

**📚 Read**

- [rlabbe, *Kalman and Bayesian Filters in Python*](https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python) (free online book + notebooks) — **the preferred entry**, derivations and code in parallel.
- Thrun, Burgard & Fox, *Probabilistic Robotics*, filtering & localization chapters — the robotics classic.
- Ernest Chan, *Algorithmic Trading*, Kalman mean-reversion hedging chapter — the most practical finance-side appearance.
- (Phase 2, pre-seeded) [Solà et al., "A Micro Lie Theory for State Estimation"](https://arxiv.org/abs/1812.01537) — where filtering meets Lie groups; the confluence with Theme 6.

---

## Theme 4 · Convex optimization

**Goal:** connect the geometric intuition of "why losses are designed this way" (convexity, strong duality, the geometry of regularizers) with the classic problems on both sides (Markowitz, trajectory QPs) under one frame.
**Exit check:** write the KKT conditions and the role of Slater's condition; explain the convexity of cross-entropy as MLE; cast both Markowitz and trajectory optimization as standard QPs.

**One theme, three forms**

- LLM side: the geometry of loss surfaces and generalization narratives; regularizers (L1/L2/KL) as constraints or priors.
- Finance side: Markowitz portfolio selection (1952), one of the earliest mass-market convex-optimization applications; dual variables carry direct economic meaning (shadow prices).
- Robotics side: the QP solved at every MPC step; trajectory optimization under collision constraints.

**📚 Read**

- [Boyd & Vandenberghe, *Convex Optimization*](https://web.stanford.edu/~boyd/cvxbook/) (free official PDF) — the foundation for all three worlds.
- Markowitz (1952), "Portfolio Selection" — the one-page original.
- Tedrake's trajectory-optimization chapters (cross-ref with Theme 2).
- Boyd's EE364 lecture videos (optional accelerator).

---

## Theme 5 · Monte Carlo & sampling

**Goal:** unify the "sampling is computation" view: forward is simulation (paths, particles), backward is inference (importance weights, reverse SDEs); variance reduction is the shared craft of finance and generation.
**Exit check:** write the MC estimator and 1/√N convergence for a European option; explain the kinship of importance sampling and measure changes; point out the DDIM ↔ probability-flow ODE correspondence.

**One theme, three forms**

- LLM side: Langevin dynamics and the score (Theme 1 extension); importance sampling in offline RL and RLHF.
- Finance side: path simulation for pricing, pathwise/likelihood-ratio Greeks, variance reduction (antithetic, control variates, stratification), quasi-MC.
- Robotics side: the particle filter's resampling step is the systematic resampler itself.

**📚 Read**

- Robert & Casella, *Monte Carlo Statistical Methods* — the sampling encyclopedia (selective).
- Glasserman, *Monte Carlo Methods in Financial Engineering* — the finance-side standard; the variance-reduction chapter is required.
- The sampling sections of the Score-SDE paper (cross-ref Theme 1) — reverse SDEs and probability-flow ODEs *are* samplers.

**⚡ Run**

- Part C of the [OU two-identities example](examples/ou_two_identities.py) is one exact-score Euler-Maruyama integration — hold "sampling = reverse integration" in your hands.

---

## Theme 6 · Geometry & Lie groups (Phase 2 skeleton)

> **Status**: the author has not reached this station. Only the skeleton and book list stand here; depth fills in as study progresses through `notes/` — the first exercise of this repo's "depth follows real learning progress" principle.

**One theme, one world:** robotics' sovereign ground — pose representation and integration on SE(3)/SO(3), screw theory, exponential coordinates; the factor-graph geometry of SLAM.

**📚 Read (pre-seeded)**

- [Lynch & Park, *Modern Robotics*](http://modernrobotics.northwestern.edu/) (free PDF + videos) — the modern screw-theory text.
- [Murray, Li & Sastry, *A Mathematical Introduction to Robotic Manipulation*](https://www.cds.caltech.edu/~murray/books/MLS/pdf/mls94-complete.pdf) (free PDF) — the Lie-group classic.
- [Solà et al., "A Micro Lie Theory"](https://arxiv.org/abs/1812.01537) — minimal Lie theory written for state-estimation readers.

**Exit check (pre-seeded)**: definitions and exp/log maps for SE(3)/SO(3); why rigid-body motion should not be integrated with Euler angles (singularities, non-commutativity).

---

## Theme 7 · Decisions under partial observability

**Goal:** understand the POMDP frame: belief states reduce partially observable problems to fully observable MDPs; and their relation to "agent memory" (RNNs/Transformers consuming history).
**Exit check:** give the belief-state reduction argument; cast a noisy-sensor manipulation task as a POMDP; connect the engineering practice of sequence models as approximate belief states.

**One theme, three forms**

- LLM/RL side: POMDPs are RL's general form; information-state theory; sequence models as approximate belief states.
- Robotics side: planning under manipulation and perception uncertainty (online POMDP solvers).
- Finance side: — (market-making observability treatment already belongs to Theme 2; no duplication).

**📚 Read**

- Sutton & Barto's POMDP chapter (cross-ref [roadmap Stage 1](https://github.com/vicfei/awesome-rl-roadmap)).
- Kaelbling, Littman & Cassandra (1998), "Planning and Acting in Partially Observable Stochastic Domains" — the classic POMDP survey.
- Silver & Veness (2010), POMCP — Monte-Carlo online planning; confluence with Theme 5.

---

## Learning notes (in public)

`notes/` is the living water of this repo: every note corresponds to one real study session, and the crossed-out to-do items are the progress bar. The starting point: [notes/2026-12-10-kickoff.md](notes/2026-12-10-kickoff.md).

## Stay current

- **This repo's [three-domain arXiv digest](digest/README.md)** — every weekday, new papers from cs.LG / q-fin.PR / q-fin.CP / cs.RO, tagged on two axes (math theme × domain), filed cumulatively per week.
- The sister repo's [RL digest](https://github.com/vicfei/awesome-rl-roadmap/blob/main/digest/README.md) covers RL-for-LLM; the two are complementary.

## Contributing

PRs welcome: every entry needs a one-line "why it matters" — bare links rejected; no forced matrix cells; the Phase-2 robotics section accepts "monument-style" book-list entries, with deep-water entries activated as the author's study reaches them. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Acknowledgments & license

- The cross-domain organization here stands on the shoulders of textbook authors and open-source communities across three fields (Boyd, Tedrake, rlabbe, the Mathlib community, and many others) — thanks to all authors of linked resources.
- Code and content are released under [MIT](LICENSE).
