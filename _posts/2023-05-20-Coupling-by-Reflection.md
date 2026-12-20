---
title: 'Reflection Coupling'
subtitle: Reflecting the noise yields dimension-free contraction beyond convexity.
date: 2023-05-20 
permalink: /posts/reflection-coupling/
categories: [Sampling, Theory]
---

### Limitations of Synchronous Coupling

Suppose we want to study the convergence rate of a diffusion process with a $\kappa$-strongly convex drift $U$. A natural tool is the [synchronous coupling](/posts/synchronous-coupling/), which drives two copies of the process with the same Brownian motion

$$\begin{align}
  \mathrm{\mathrm{d}X_t = U(X_t)\mathrm{d}t+\mathrm{d}W_t}\notag\\
  \mathrm{\mathrm{d}Y_t = U(Y_t)\mathrm{d}t+\mathrm{d}W_t}.\notag\\
\end{align}$$

Eliminating the Brownian motion, we obtain a contractivity property

$$\begin{align}
  \mathrm{\|X_t-Y_t\|\leq \|X_0-Y_0\| \exp(-\kappa t)}.\notag
\end{align}$$

However, we cannot easily obtain the desired contraction when $U$ is not strongly convex. Since the shared noise cancels out, $\mathrm{X_t-Y_t}$ is driven by the drift alone. Wherever the drift fails to pull the two processes together, as in non-convex regions, $\mathrm{\\|X_t-Y_t\\|}$ can stay fixed or even grow, and synchronous coupling induces no contraction. To address this issue, one should consider a more general coupling method. 
<!-- based on a specific metric instead of the standard Euclidean metric. The diffusions may not contract almost surely, but rather in the average sense. -->

### Reflection Coupling

Define the coupling time $\mathrm{T_c=\inf \\{ t\geq 0  \| X_t =Y_t \\}}$. By definition, we know that $\mathrm{X_t=Y_t}$ for $\mathrm{t\geq T_c}$ {% cite mufa_chen %} {% cite reflection_coupling %} {% cite reflection_coupling_2 %}  {% cite coupling_hmc %}.

**A bit of history.** The idea comes from the reflection principle of Brownian motion.

* **1-D.** For two Brownian motions started at $x$ and $y$, set $\mathrm{Y_t=x+y-X_t}$, the mirror image of $X_t$ about the midpoint $\mathrm{m=\frac{x+y}{2}}$. In differential form, this simply flips the noise:

  $$\begin{align}
    \mathrm{\mathrm{d}X_t = \mathrm{d}W_t,\qquad \mathrm{d}Y_t = -\mathrm{d}W_t}.\notag
  \end{align}$$

  $Y$ is still a Brownian motion and meets $X$ when $X$ hits $m$; afterwards we set $\mathrm{Y_t=X_t}$ by the strong Markov property (panel (a) below).

* **Multi-D.** For $d\geq 2$, flipping all the noise fails, as $X$ almost surely never hits the single point $m$; it suffices to flip the noise along $\mathrm{e_t=\frac{X_t-Y_t}{\\|X_t-Y_t\\|}}$. Decompose the noise into the part along $e_t$ and the orthogonal part, $\mathrm{\mathrm{d}W_t=e_{t} e_{t}^{\intercal}\mathrm{d}W_t+(I-e_{t} e_{t}^{\intercal})\mathrm{d}W_t}$. Here $\mathrm{e_{t} e_{t}^{\intercal}}$ is the projection onto $e_t$: writing $\mathrm{v=\alpha e_t+u}$ with $\mathrm{u\perp e_t}$, we have $\mathrm{e_{t} e_{t}^{\intercal}v=e_t(\alpha\, e_t^{\intercal}e_t+e_t^{\intercal}u)=\alpha e_t}$. We flip the former and keep the latter {% cite Lindvall_coupling %}

  $$\begin{align}
    \mathrm{\mathrm{d}Y_t = -e_{t} e_{t}^{\intercal}\mathrm{d}W_t+(\mathrm{I}-e_{t} e_{t}^{\intercal})\mathrm{d}W_t = (\mathrm{I} - 2\cdot e_t e_t^{\intercal})\mathrm{d}W_t}.\notag
  \end{align}$$

  Geometrically, $Y_t$ is the mirror image of $X_t$ about the hyperplane bisecting them. In 1-D, $\mathrm{e_t=\pm 1}$ and $\mathrm{I-2\cdot e_{t} e_{t}^{\intercal}=-1}$, which recovers $\mathrm{\mathrm{d}Y_t=-\mathrm{d}W_t}$. Since $\mathrm{I-2\cdot e_{t} e_{t}^{\intercal}}$ is orthogonal, $Y$ is still a Brownian motion, and the distance behaves like a 1-D Brownian motion that hits zero in finite time (panel (b) below).

<p align="center">
    <img src="/images/reflection_coupling_motivation.png" width="800" />
</p>

Adding the drift $U$, the reflection coupling reads as follows; once the two processes meet, $e_t=0$ and they move together, so $\mathrm{\\|\mathcal{L}(X_t)-\mathcal{L}(Y_t)\\|_{TV}\leq \mathbb{P}(T_c>t)}$.

$$\begin{align}
  \mathrm{\mathrm{d}X_t} &\mathrm{= U(X_t)\mathrm{d}t+\mathrm{d}W_t}\notag\\
  \mathrm{\mathrm{d}Y_t} &\mathrm{= U(Y_t)\mathrm{d}t+(\mathrm{I} - 2\cdot e_t e_t^{\intercal})\mathrm{d}W_t},\notag\\
\end{align}$$

where $\mathrm{e_t=\mathbb{I}\_{[X_t\neq Y_t]}\cdot \frac{X_t-Y_t}{\\|X_t-Y_t\\|}}$.

Without convexity, the drift can push $X_t$ and $Y_t$ apart locally, so $\mathrm{\\|X_t-Y_t\\|}$ itself need not contract. The trick is to measure the distance through a concave $f$, i.e., $\mathrm{d_f(X, Y)=f(\\|X-Y\\|)}$, so that the noise compensates the local non-convexity {% cite reflection_coupling %}. Our goal is

$$\begin{align}
  \mathrm{\mathbb{E}[f(G_t)]\leq e^{-c t} f(G_0)},\qquad \mathrm{G_t=\|X_t-Y_t\|}.\notag
\end{align}$$

### Supermartingales

It suffices to show that $\mathrm{\exp(c\cdot t)f(G_t)}$ is a supermartingale. Apply Itô's lemma to $\mathrm{f(G_t)}$

$$\begin{align}
  \mathrm{\mathrm{d} f(G_t)=2f'(G_t)\mathrm{d}W_t+\bigg\{f'(G_t)\cdot \bigg\langle U(X_t)-U(Y_t), \frac{X_t-Y_t}{\|X_t-Y_t\|}\bigg\rangle +2f''(G_t)\bigg\} \mathrm{d}t}.\notag
\end{align}$$

Assume $\mathrm{\langle U(X_t)-U(Y_t), X_t-Y_t\rangle \leq -\kappa(G_t) \frac{\\|X_t-Y_t\\|^2}{2}}$, where $\kappa(\cdot)$ is not necessarily positive

$$\begin{align}
  \mathrm{\bigg\langle U(X_t)-U(Y_t), \frac{X_t-Y_t}{\|X_t-Y_t\|}\bigg\rangle \leq -\frac{1}{2} \cdot G_t \cdot\kappa(G_t)}. \notag
\end{align}$$

Further including the integration factor $\exp(c\cdot t)$, we have

$$\begin{align}
  \mathrm{\dfrac{\mathrm{d} \bigg[\exp(c\cdot t)f(G_t)\bigg]}{\exp(c\cdot t)}\leq 2f'(G_t) \mathrm{d}W_t + \bigg[-\frac{1}{2} G_t \cdot\kappa(G_t) f'(G_t)+2f''(G_t)+c \cdot f(G_t)\bigg]\mathrm{d}t}. \notag
\end{align}$$

In other words, it induces a supermartingale when we have

$$\begin{align}\label{eq:supermartingale}
\mathrm{-\frac{1}{2} G_t \cdot\kappa(G_t) f'(G_t)+2f''(G_t)+c \cdot f(G_t)\leq 0}.
\end{align}$$


It implies that a proper $f$ may help us obtain the desired result

$$\begin{align}
  \mathrm{\mathrm{E}[f(\|X_t-Y_t\|)] \leq f(\|X_0-Y_0\|)\cdot \exp(-c\cdot t)}.\notag
\end{align}$$



### How to build such an $f$

#### A simple case when $c = 0$

We propose to find a $f$ that satisfies \eqref{eq:supermartingale} with $c=0$, i.e.,

$$\begin{align}
\mathrm{f''(G_t)\leq \frac{1}{4} G_t \cdot\kappa(G_t) f'(G_t)}.\notag
\end{align}$$

We also need $f$ to be a valid distance: $f(0)=0$, $f'>0$, and $f$ concave. Taking $\kappa$ itself would make $f'$ grow in the convex region ($\kappa>0$) and break concavity, so we only penalize the non-convex part $\kappa^-=\max(-\kappa, 0)$. Since $-\kappa^-\leq \kappa$, it suffices to solve the equality case $\mathrm{f\'\'(r)=-\frac{1}{4} r\cdot\kappa^-(r) f'(r)}$, which gives

$$\begin{align}
\mathrm{f'(R)}&\mathrm{=\exp\bigg\{-\int_0^R\frac{1}{4} s \cdot\kappa^-(s) \mathrm{d}s\bigg\}, \qquad f(R)=\int_0^{R} f'(s) \mathrm{d}s}.\notag
\end{align}$$

Then $f'\in(0, 1]$ is non-increasing, so $f$ is concave and $f(r)\leq r$. If $\kappa\geq 0$ outside a ball of radius $R_0$, $f'$ stays constant beyond $R_0$, so $f'(R_0)\, r\leq f(r)\leq r$, i.e., $f$ is equivalent to the Euclidean distance. However, $c=0$ only yields non-expansion

$$\begin{align}
\mathrm{\mathbb{E}[f(\|X_t-Y_t\|)] \leq f(\|X_0-Y_0\|)},\notag
\end{align}$$

without an exponential rate. It serves as the base for the case $c>0$.

#### Extension to $c>0$

We aim to obtain the following dimension-independent bound in $R, L, K\in [0, \infty)$ {% cite reflection_coupling %}

$$\begin{align}
\mathrm{\mathbb{E}\|X_t-Y_t\|\leq C\cdot e^{-c t}\cdot \|X_0-Y_0\|},\notag
\end{align}$$

where the constants $C$ and $c$ depend only on $R$, $L$, and $K$, but not on the dimension. For a gradient drift $U=-\nabla V$, roughly $\nabla^2 V\succeq -L\cdot \mathrm{I}$ inside a ball of radius $R$ and $\nabla^2 V\succeq K\cdot \mathrm{I}$ outside: $L$ bounds how fast the non-convexity can push the two processes apart, while $K$ is the strong-convexity constant that pulls them back together.

The general idea is to permit strong convexity (with constant $K$) outside of a ball of radius $R$, within which local non-convexity (of strength $L$) is allowed.

$$\begin{align}
\mathrm{\langle U(X_t)-U(Y_t), X_t-Y_t\rangle \leq \big(L\cdot\mathbb{I}_{[\|X_t-Y_t\|< R]} - K\cdot\mathbb{I}_{[\|X_t-Y_t\|\geq R]}\big)\|X_t-Y_t\|^2}.\notag
\end{align}$$

In terms of $\kappa$, this means $\kappa(r)\geq -2L$ for $r<R$ and $\kappa(r)\geq 2K$ for $r\geq R$. The idea of {% cite reflection_coupling_2 %} is to keep the $c=0$ solution as a base and multiply it by a slowly decreasing factor, which creates the extra $-c\cdot f$ term.

**Base.** Take the $c=0$ solution as $\varphi$ and its integral as $\Phi$

$$\begin{align}
\mathrm{\varphi(r)=\exp\bigg\{-\int_0^r\frac{1}{4} s \cdot\kappa^-(s) \mathrm{d}s\bigg\}, \qquad \Phi(r)=\int_0^r \varphi(s)\mathrm{d}s}.\notag
\end{align}$$

$\varphi$ is non-increasing and stays constant for $r\geq R$, so $\varphi(r)\geq \varphi(R)\geq \exp(-LR^2/4)$.

**Correction.** The base $f'=\varphi$ only cancels the non-convexity and gives non-expansion. To get contraction, we bend $f$ slightly more by setting $f'=\varphi\cdot g$ with a decreasing factor $g$: the extra term $\varphi g'$ in $f\'\'$ produces the $-c\cdot f$ term, while $g\geq\frac{1}{2}$ keeps $f$ comparable to the distance. 

For some $R_1\geq R$, define the following, where $c$ is chosen so that $g\geq g(R_1)=\frac{1}{2}$:

$$\begin{align}
\mathrm{g(r)=1-\frac{c}{2}\int_0^{r\wedge R_1}\frac{\Phi(s)}{\varphi(s)}\mathrm{d}s, \qquad f(r)=\int_0^r \varphi(s) g(s)\mathrm{d}s, \qquad \frac{1}{c}=\int_0^{R_1}\frac{\Phi(s)}{\varphi(s)}\mathrm{d}s}.\notag
\end{align}$$

- **For $r<R_1$:** using $\varphi'=-\frac{1}{4}r\kappa^-\varphi$, $\varphi g'=-\frac{c}{2}\Phi$, and $f\leq \Phi$, we get the supermartingale condition

  $$\begin{align}
  \mathrm{2f''(r)-\frac{1}{2} r \cdot\kappa(r) f'(r)\leq -c\cdot\Phi(r)\leq -c\cdot f(r)}.\notag
  \end{align}$$

- **For $r\geq R_1$:** $f$ is linear and the condition follows from $\kappa\geq 2K$ once $R_1$ is large enough; {% cite reflection_coupling_2 %} takes $R_1(R_1-R)=4/K$.

**Result.** Since $g\in[\frac{1}{2}, 1]$ and $\varphi\in[\varphi(R), 1]$, $f$ is equivalent to the Euclidean distance, $\frac{1}{2}\varphi(R)\, r\leq f(r)\leq r$. Hence

$$\begin{align}
\mathrm{\mathbb{E}\|X_t-Y_t\|\leq 2e^{LR^2/4}\cdot e^{-c t}\cdot \|X_0-Y_0\|, \qquad \frac{1}{c}\leq \frac{1}{2}e^{LR^2/4} R_1^2},\notag
\end{align}$$

where the second bound uses $\Phi(s)\leq s$ and $\varphi(s)\geq \varphi(R)$. Taking the infimum over couplings of the initial states gives the same contraction in $W_1$. The rate depends on $R$, $L$, and $K$ but not on the dimension; the price of non-convexity is the factor $e^{LR^2/4}$, which is small when the non-convex region is small or mild.



<br><br><br>

### Citation

{% raw %}
```bibtex
@misc{deng2023_coupling_reflection,
  title   ={{Reflection Coupling}},
  author  ={Wei Deng},
  journal ={A Sampler's Odyssey},
  year    ={2023},
  howpublished = {\url{https://www.weideng.org/posts/reflection-coupling/}}
}
```
{% endraw %}