# From Diffusion Models to Black-Scholes: One Stochastic Calculus (Companion Notes)

> Companion derivation for [Applied Math Atlas](../README.md) · belongs to [Theme 1](../README.md#theme-1--stochastic-processes--sdes).
> One engine (Itô's lemma), three appearances (DDPM / BSM / Diffusion Policy).
>
> **Prerequisites:** undergraduate probability + calculus. No prior stochastic analysis assumed; every step textbooks tend to skip is written out.
> Math delimiters are tight `$…$` / `$$…$$` (GitHub rendering requirement).

## 0. Prologue

Three seemingly unrelated facts:

1. DDPM's forward noising chain, in the continuous-time limit, is an OU-type stochastic differential equation;
2. the entire machinery behind the Black-Scholes-Merton PDE is one application of Itô's lemma plus one no-arbitrage argument;
3. Diffusion Policy samples robot actions from a *multimodal* distribution using exactly the reverse of fact 1.

This note walks all three through one stochastic calculus. Afterwards you should be able to: derive the BSM PDE by hand, explain the VP-SDE ↔ OU relationship, and understand why the [OU two-identities example](../examples/ou_two_identities.py) performs *exact reverse sampling without any training*.

## 1. Objects and notation

**Brownian motion** $W_t$: continuous paths, independent increments, $W_t - W_s \sim N(0, t-s)$. Its crucial property is **quadratic variation**:

$$
\sum_{i}(W_{t_{i+1}} - W_{t_i})^2 \;\to\; t \quad (\text{as the mesh refines})
$$

Intuition: each increment has variance $\Delta t$, so the *square* of an increment is also of order $\Delta t$ — squares no longer vanish. This is why the second-order terms below exist at all.

**Itô process**: anything of the form

$$
dX_t = f(X_t,t)\,dt + g(X_t,t)\,dW_t
$$

The notation $dW$ should be read as shorthand for the discretized increment $W_{t+\Delta} - W_t$.

## 2. The engine: Itô's lemma (1-D)

Let $X_t$ be an Itô process and $h \in C^2$. Then

$$
dh(X_t,t) = \Big(h_t + f\,h_x + \tfrac12 g^2 h_{xx}\Big)dt + g\,h_x\,dW_t
$$

The difference from the ordinary chain rule is exactly the $\tfrac12 g^2 h_{xx}dt$ term — it comes from quadratic variation: in the Taylor expansion to second order, $(dW)^2 \approx dt$ is no longer negligible. **One sentence to remember: Itô's lemma = chain rule + a quadratic-variation correction.**

## 3. The prototype: the OU process

$$
dX_t = \theta(\mu - X_t)\,dt + \sigma\,dW_t, \qquad \theta>0
$$

A linear SDE with an exact solution (variation of constants):

$$
X_t = \mu + (X_0-\mu)e^{-\theta t} + \sigma\int_0^t e^{-\theta(t-s)}\,dW_s
$$

Mean and variance obey ODEs (the variance equation via the Itô isometry):

$$
\frac{dm}{dt} = \theta(\mu - m), \qquad \frac{dv}{dt} = -2\theta v + \sigma^2
$$

Setting $dv/dt = 0$ gives the **stationary distribution**:

$$
X_\infty \sim N\!\Big(\mu,\; \frac{\sigma^2}{2\theta}\Big)
$$

Three numbers worth memorizing: reversion rate $\theta$, long-run mean $\mu$, stationary variance $\sigma^2/2\theta$. The OU process is the physical substrate of everything that follows.

## 4. First appearance: the BSM pricing PDE

**Assumption checklist** (each is part of the derivation, not decoration):

| # | Assumption | Used at |
|---|-----------|---------|
| A1 | The underlying follows geometric Brownian motion $dS = \mu S\,dt + \sigma S\,dW$ ($\mu,\sigma$ constant) | Itô expansion |
| A2 | Continuous trading, frictionless (no fees/taxes, fractional shares) | Self-financing + exact hedging |
| A3 | No arbitrage | Portfolio return = riskless return |
| A4 | Constant riskless rate $r$ | Discounting |

Let the option value be $V(S,t)$ ($C^2$ in $S$, $C^1$ in $t$). Form the portfolio $\Pi = V - \Delta \cdot S$ (long one option, short $\Delta$ units of the underlying). Itô's lemma on $V$:

$$
dV = \Big(V_t + \mu S V_S + \tfrac12\sigma^2 S^2 V_{SS}\Big)dt + \sigma S V_S\,dW
$$

Hence

$$
d\Pi = \Big(V_t + \mu S V_S + \tfrac12\sigma^2 S^2 V_{SS} - \Delta\,\mu S\Big)dt + \sigma S\,(V_S - \Delta)\,dW
$$

**The key step (delta hedging):** choose $\Delta = V_S$; the random term vanishes:

$$
d\Pi = \Big(V_t + \tfrac12\sigma^2 S^2 V_{SS}\Big)dt
$$

The portfolio is now riskless. By A3 + A4 it must earn the riskless rate: $d\Pi = r\Pi\,dt = r(V - SV_S)\,dt$. Rearranging yields the **BSM partial differential equation**:

$$
\boxed{\;V_t + rS V_S + \tfrac12\sigma^2 S^2 V_{SS} - rV = 0\;}
$$

**Note that $\mu$ has disappeared**: pricing is independent of the underlying's expected drift. This is structural, not coincidental — the hedge removed the risk, and what remains can only grow at the riskless rate. The "risk-neutral measure" is the measure-theoretic phrasing of this phenomenon (a Girsanov change swaps the drift for $rS$, and expectation-under-discounting gives the solution); a dedicated companion note will treat measure changes, so we stop here.

## 5. Second appearance: the SDE unification of diffusion models

DDPM's forward Markov chain ($x_t = \sqrt{1-\beta_t}\,x_{t-1} + \sqrt{\beta_t}\,\epsilon$) has, in the continuous limit $\beta_t \to \beta(t)\,dt$, the **VP-SDE** (Song et al., 2021):

$$
dx = -\tfrac12\beta(t)\,x\,dt + \sqrt{\beta(t)}\,dW
$$

This is precisely the OU process with $\mu=0,\ \theta=\beta/2$ (with time-varying coefficients). Section 3 immediately yields two design motives:

- **The stationary distribution exists and is known**: with constant $\beta$ it is $N(0,1)$ — the forward process corrodes any data distribution into a standard normal, which is exactly "a generative model with a known prior";
- **Gaussian marginals in closed form**: linear SDEs preserve Gaussianity, $p_t(x\mid x_0)$ has an exact formula, which is what makes the training objective (noise-prediction / score regression) well-posed supervised learning.

**Scores and the reverse SDE.** Define the score $s(x,t) = \nabla_x \log p_t(x)$. Anderson (1982) time reversal: the reverse of an SDE is again an SDE, with drift equal to the forward drift minus $g^2 \nabla_x \log p_t$. For the VP-SDE:

$$
dx = \Big[-\tfrac12\beta(t)\,x - \beta(t)\,\nabla_x\log p_t(x)\Big]dt + \sqrt{\beta(t)}\,d\bar W
$$

with $\bar W$ a backward-time Brownian motion. **Mind the time-orientation convention**: the display follows Song et al., with $dt$ negatively oriented (integrating from $T$ down to $0$); reparameterized by the increasing reverse time $\tau = T-t$, the drift becomes $g^2\nabla_x\log p_{T-\tau} - f$ — the two forms are equivalent, but mixing them yields a drift with the wrong sign (the [companion example](../examples/ou_two_identities.py) implements the latter and includes a stationarity-reversibility self-check). Train a network to approximate $\nabla_x\log p_t$ (the equivalent forms of score matching / noise prediction), integrate from $x_T \sim N(0,1)$ down to $t=0$, and generation is done. DDIM is the deterministic counterpart — the **probability-flow ODE** — sampling without stochastic terms.

**Why the oracle demo is legitimate** (the kernel of the [example](../examples/ou_two_identities.py)): OU is linear, so if the data distribution is a mixture of $K$ Gaussians, each component undergoes the affine evolution of Section 3 independently; $p_t$ remains a $K$-component Gaussian mixture with closed-form parameters, and the score is the posterior-responsibility-weighted (softmax) average of component scores. Hence **exact reverse-SDE sampling without training any network** — the cheapest way to hold "sampling = reverse integration" in your hands.

## 6. Third appearance: Diffusion Policy

Chi et al. (2023) treat the robot's action chunk $a \in \mathbb{R}^{T \times d}$ as "data" and run DDPM on it: forward-corrupt toward a standard normal, learn observation-conditioned denoising, and sample at execution. Why not a Gaussian policy? Because manipulation action distributions are **multimodal** (going around the left and around the right both work); a single Gaussian would output "the average action" (blocked both ways). Diffusion distributions are naturally multimodal. Mathematically this is all of Section 5 with a different data space — which is why this repo treats it as Theme 1's robotics form rather than a separate theme.

## 7. Premises and boundaries checklist

| Premise / boundary | Used in | Note |
|--------------------|---------|------|
| Quadratic variation $(dW)^2 = dt$ | Itô's lemma; the $(dS)^2$ term in BSM | The engine of the engine |
| A1–A4 (GBM, continuous trading, no arbitrage, constant r) | Section 4 | Relaxing any one spawns another subject (stochastic volatility, transaction costs, discrete hedging) |
| Disappearance of $\mu$ from pricing | Section 4's conclusion | The phenomenon-level face of risk neutrality; measure changes deferred to a dedicated note |
| Gaussian forward marginals | Section 5 | Holds only for linear SDEs; general SDEs need a trained score |
| Closed-form oracle score | Section 5 / the example | Only for Gaussian-mixture data + linear SDE; pedagogical use |
| Not covered here | Rigorous reverse-SDE derivation (Anderson's theorem), Fokker-Planck, Girsanov | Deferred per the "depth follows real learning progress" principle |

## 8. Further reading

- [Score-Based Generative Modeling through SDEs](https://arxiv.org/abs/2011.13456) — the systematization behind Section 5.
- Shreve, *Stochastic Calculus for Finance II*, ch. 3–4 — theorem-grade foundations for Sections 1–2.
- Björk, *Arbitrage Theory in Continuous Time* — the standard path after Section 4.
- [Diffusion Policy](https://arxiv.org/abs/2303.04137) — the full expansion of Section 6.
- [The OU two-identities example](../examples/ou_two_identities.py) — Sections 3/5 as runnable code.
