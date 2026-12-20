---
title: 'Girsanov and MLE'
subtitle: A change of measure turns a continuous path into a likelihood.
date: 2023-03-20
permalink: /posts/Girsanov_MLE/
category: [Diffusion, Theory]
---

### Maximum likelihood estimation

Given $N$ independent observations, the likelihood function given $\mathrm{\theta=(\mu, \sigma)}$ is

$$\begin{align}
\mathrm{L(\{x_i\}_{i=1}^N|\theta)=\prod_{i=1}^N f(x_i|\theta)},\notag
\end{align}$$

which models the density of the random variable $X$. The maximum likelihood estimator (MLE) is given by

$$\begin{align}
\mathrm{\widehat\theta=\text{argmax}_{\theta}\, L(\mathbf{x}|\theta)},\notag
\end{align}$$

where $\mathrm{\mathbf{x}=\\{x_i\\}_{i=1}^N}$. When $X$ is a Gaussian random variable that follows $\mathrm{X\sim \mathcal{N}(\mu, \sigma^2)}$, the likelihood function is expressed as

$$\begin{align}\label{MLE}
\mathrm{L(\{x_i\}_{i=1}^N|\theta)=\bigg(\frac{1}{2\pi \sigma^2}\bigg)^{N/2} \exp\bigg(-\frac{\sum_{i=1}^N (x_i-\mu)^2}{2\sigma^2}\bigg)}.
\end{align}$$

Setting the gradients of the log-likelihood w.r.t. $\mu$ and $\sigma^2$ to zero, we have

$$\begin{align}
\mathrm{\widehat \mu=\frac{1}{N}\sum_{i=1}^N x_i, \quad \widehat\sigma^2=\frac{1}{N} \sum_{i=1}^N (x_i-\widehat \mu)^2}.\notag
\end{align}$$


### Girsanov theorem

Assume we have a diffusion process

$$\begin{align}
\mathrm{\mathrm{d}X_t = b(X_t;\theta)\mathrm{d}t+\sigma\mathrm{d}W_t}.\notag
\end{align}$$

We observe the whole path of the process $\mathrm{X\_t}$ over $\mathrm{[0, T]}$. Denote by $\mathrm{\mathbb{P}\_X}$ the law of the process on the path space, which is absolutely continuous w.r.t. the law $\mathrm{\mathbb{P}\_W}$ of $\mathrm{X\_0+\sigma W\_t}$ (a scaled Wiener measure started at the same $\mathrm{X\_0}$). Under a mild condition on $\mathrm{b}$ (e.g. Novikov's), the density of $\mathrm{\mathbb{P}\_X}$ w.r.t. $\mathrm{\mathbb{P}\_W}$ is given by the Radon-Nikodym derivative 

$$\begin{align}\label{girsanov}
\mathrm{\frac{\mathrm{d}\mathbb{P}_X}{\mathrm{d}\mathbb{P}_W}=\exp\bigg(\int_0^T \frac{b(X_s; \theta)}{\sigma^2}\mathrm{d}X_s-\int_0^T \frac{b^2(X_s;\theta)}{2\sigma^2}\mathrm{d}s \bigg)}.
\end{align}$$




We can observe a close connection between Eq.\eqref{MLE} and a discrete variant of Eq.\eqref{girsanov}: on a time grid, the increments $\mathrm{X\_{t+\Delta t}-X\_t\approx \mathcal{N}(b(X\_t;\theta)\Delta t, \sigma^2\Delta t)}$ are Gaussian, and the log-likelihood of the path recovers the log of Eq.\eqref{girsanov} up to a constant as $\mathrm{\Delta t\rightarrow 0}$.

Remark: Girsanov is subtler than it looks {% cite logconcave_sampling %}.


### Applications

Given a stationary Ornstein-Uhlenbeck process, how do you estimate the parameters using MLE {% cite Grigorios_14 %}?

$$\begin{align}
\mathrm{\mathrm{d}X_t = -\alpha X_t \mathrm{d}t+\sigma\mathrm{d}W_t.}\notag
\end{align}$$

**1) Likelihood.** Plugging the drift $\mathrm{b(x;\alpha)=-\alpha x}$ into Eq.\eqref{girsanov}, the log-likelihood of the path is

$$\begin{align}
\mathrm{\ell(\alpha)=-\frac{\alpha}{\sigma^2}\int_0^T X_s\mathrm{d}X_s-\frac{\alpha^2}{2\sigma^2}\int_0^T X_s^2\mathrm{d}s}.\notag
\end{align}$$

**2) Gradient.** Setting $\mathrm{\ell'(\alpha)=0}$ and applying Itô's formula $\mathrm{\int_0^T X_s\mathrm{d}X_s=\frac{1}{2}(X_T^2-X_0^2-\sigma^2 T)}$, we get

$$\begin{align}
\mathrm{\widehat\alpha=-\frac{\int_0^T X_s\mathrm{d}X_s}{\int_0^T X_s^2\mathrm{d}s}=\frac{X_0^2-X_T^2+\sigma^2 T}{2\int_0^T X_s^2\mathrm{d}s}}.\notag
\end{align}$$

By ergodicity, $\mathrm{\frac{1}{T}\int_0^T X_s^2\mathrm{d}s\rightarrow \frac{\sigma^2}{2\alpha}}$, the stationary variance, so $\mathrm{\widehat\alpha\rightarrow\alpha}$ as $\mathrm{T\rightarrow\infty}$.

**What about $\sigma$?** It cannot be estimated by MLE: path laws with different $\mathrm{\sigma}$ are mutually singular, so Eq.\eqref{girsanov} does not apply. Instead, $\mathrm{\sigma}$ is recovered exactly from the quadratic variation of the path

$$\begin{align}
\mathrm{\widehat\sigma^2=\frac{1}{T}\lim_{\Delta t\rightarrow 0}\sum_{i} \big(X_{t_{i+1}}-X_{t_i}\big)^2}.\notag
\end{align}$$

In practice, with observations on a grid of step $\mathrm{\Delta t}$, replace the integrals by sums

$$\begin{align}
\mathrm{\widehat\alpha\approx-\frac{\sum_i X_{t_i}(X_{t_{i+1}}-X_{t_i})}{\sum_i X_{t_i}^2\Delta t}}.\notag
\end{align}$$

