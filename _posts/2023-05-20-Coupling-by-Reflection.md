---
title: 'Coupling by Reflection (II)'
subtitle: A general coupling technique for characterizing a broad range of diffusions.
date: 2023-05-20 
permalink: /posts/coupling2/
category: Sampling
---

### Limitations of Synchronous Coupling

Given a $\kappa$-strongly convex drift $U$, we can apply the synchronous coupling for the diffusion process

$$\begin{align}
  \mathrm{\mathrm{d}X_t = U(X_t)\mathrm{d}t+\mathrm{d}W_t}\notag\\
  \mathrm{\mathrm{d}Y_t = U(Y_t)\mathrm{d}t+\mathrm{d}W_t}.\notag\\
\end{align}$$

Eliminating the Brownian motion, we obtain a contractivity property

$$\begin{align}
  \mathrm{\|X_t-Y_t\|\leq \|X_0-Y_0\| \exp(-\kappa t)}.\notag
\end{align}$$

However, we cannot easily obtain the desired contraction when $U$ is not strongly convex. To address this issue, one should consider a more general coupling method based on a specific metric instead of the standard Euclidean metric. The diffusions may not contract almost surely, but rather in the average sense.

### Reflection Coupling

Define the coupling time $\mathrm{T_c=\inf \\{ t\geq 0  \| X_t =Y_t \\}}$. By definition, we know that $\mathrm{X_t=Y_t}$ for $\mathrm{t\geq T_c}$ {% cite mufa_chen %} {% cite reflection_coupling %} {% cite reflection_coupling_2 %}  {% cite coupling_hmc %}. When the drift term $U$ is zero, we observe that $\mathrm{\\|X_t-Y_t\\|}$ remains fixed for any $t$ and synchronous coupling doesn't induce any contraction. 

Let's explore an alternative coupling where the Brownian motion moves in the opposite direction. We anticipate with some probability the processes will merge [Why?].

$$\begin{align}
  \mathrm{\mathrm{d}X_t} &\mathrm{= U(X_t)\mathrm{d}t+\mathrm{d}W_t}\notag\\
  \mathrm{\mathrm{d}Y_t} &\mathrm{= U(Y_t)\mathrm{d}t+(\mathrm{I} - 2\cdot e_t e_t^{\intercal})\mathrm{d}W_t},\notag\\
\end{align}$$

where $\mathrm{e_t=\mathbb{I}\_{[X_t\neq Y_t]}\cdot \frac{X_t-Y_t}{\\|X_t-Y_t\\|}}$ and one can identify that $\mathrm{\widetilde W_t=\int_0^t \big[\mathrm{I} - 2\cdot e_s e_s^{\intercal} \big]\mathrm{d} W_s}$ is also a Brownian motion. In addition, $\mathrm{e_t e_t^{\intercal}}$ is the orthogonal projection onto the unit vector $\mathrm{e_t}$ [\[Hint\]](https://textbooks.math.gatech.edu/ila/projections.html) and you can easily check that $e_t$ is the eigenvector of $\mathrm{\mathrm{I} - 2\cdot e_t e_t^{\intercal}}$ with eigenvalue $-1$.


### Supermartingales 

We first show $\mathrm{\exp(c\cdot t)f(G_t)}$ is a supermartingale, where $\mathrm{G_t=\\|X_t-Y_t\\|}$.

Apply Itô's lemma to $\mathrm{f(G_t)}$, where $f$ is a concave function to induce a new distance metric $\mathrm{d_f(X, Y)=f(\\|X-Y\\|)}$ {% cite reflection_coupling %}.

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

$$\begin{align}
\mathrm{-\frac{1}{2} G_t \cdot\kappa(G_t) f'(G_t)+2f''(G_t)+c \cdot f(G_t)\leq 0}.\notag
\end{align}$$


It implies that a proper $f$ may help us obtain the desired result

$$\begin{align}
  \mathrm{\mathrm{E}[f(\|X_t-Y_t\|)] \leq f(\|X_0-Y_0\|)\cdot \exp(-c\cdot t)}.\notag
\end{align}$$



### How to build such an $f$

#### A simple case when $c = 0$

We propose to find a $f$ that satisfies 

$$\begin{align}
\mathrm{f''(G_t)\leq \frac{1}{4} G_t \cdot\kappa(G_t) f'(G_t)}.\notag
\end{align}$$

The worst case is given by $\mathrm{f(R)=\int_0^{R} f'(s) \mathrm{d}s}$, where $f'$ is solved by Grönwall's inequality

$$\begin{align}
\mathrm{f'(R)}&\mathrm{=\exp\bigg\{\int_0^R\frac{1}{4} s \cdot\kappa(s) \mathrm{d}s\bigg\}}.\notag
\end{align}$$

#### Extension to $c>0$

We aim to obtain the following dimension-independent bound in $R, L, K\in [0, \infty)$ {% cite reflection_coupling %}.

The general idea is to permit strong convexity outside of a ball with a given radius, within which local non-convexity is allowed.

$$\begin{align}
\mathrm{\langle U(X_t)-U(Y_t), X_t-Y_t\rangle \leq \big(L\cdot\mathbb{I}_{[\|X_t-Y_t\|< R]} - K\cdot\mathbb{I}_{[\|X_t-Y_t\|\geq R]}\big)\|X_t-Y_t\|^2}.\notag
\end{align}$$

In terms of $\kappa$, this means $\kappa(r)\geq -2L$ for $r<R$ and $\kappa(r)\geq 2K$ for $r\geq R$. The idea of {% cite reflection_coupling_2 %} is to keep the $c=0$ solution as a base and multiply it by a slowly decreasing factor, which creates the extra $-c\cdot f$ term.

**Base.** Only the non-convex part matters, so we set $\kappa^-=\max(-\kappa, 0)$ and

$$\begin{align}
\mathrm{\varphi(r)=\exp\bigg\{-\int_0^r\frac{1}{4} s \cdot\kappa^-(s) \mathrm{d}s\bigg\}, \qquad \Phi(r)=\int_0^r \varphi(s)\mathrm{d}s}.\notag
\end{align}$$

$\varphi$ is non-increasing and stays constant for $r\geq R$, so $\varphi(r)\geq \varphi(R)\geq \exp(-LR^2/4)$.

**Correction.** For some $R_1\geq R$, define

$$\begin{align}
\mathrm{g(r)=1-\frac{c}{2}\int_0^{r\wedge R_1}\frac{\Phi(s)}{\varphi(s)}\mathrm{d}s, \qquad f(r)=\int_0^r \varphi(s) g(s)\mathrm{d}s, \qquad \frac{1}{c}=\int_0^{R_1}\frac{\Phi(s)}{\varphi(s)}\mathrm{d}s}.\notag
\end{align}$$

The choice of $c$ makes $g$ decrease from $1$ to $\frac{1}{2}$. For $r<R_1$, using $\varphi'=-\frac{1}{4}r\kappa^-\varphi$, $\varphi g'=-\frac{c}{2}\Phi$, and $f\leq \Phi$, we get

$$\begin{align}
\mathrm{2f''(r)-\frac{1}{2} r \cdot\kappa(r) f'(r)\leq -c\cdot\Phi(r)\leq -c\cdot f(r)},\notag
\end{align}$$

which is exactly the supermartingale condition. For $r\geq R_1$, $f$ is linear and the condition follows from $\kappa\geq 2K$ once $R_1$ is large enough; {% cite reflection_coupling_2 %} takes $R_1(R_1-R)=4/K$.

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
  title   ={{Coupling by Reflection (II)}},
  author  ={Wei Deng},
  journal ={A Sampler's Blog},
  year    ={2023},
  howpublished = {\url{https://www.weideng.org/posts/coupling2/}}
}
```
{% endraw %}