---
title: 'The Triangle of Flow, Diffusion, and PDE'
subtitle: Connections between probability flows, diffusions, and PDEs.
date: 2023-07-01
permalink: /posts/flow_diffusion/
categories: [Diffusion, Sampling, Theory]
---

<!-- https://math.meta.stackexchange.com/questions/5020/mathjax-basic-tutorial-and-quick-reference -->

### Diffusion Process

Consider a diffusion process that solves the Itô SDE {% cite oksendal2003stochastic %}:

$$\begin{align}
\mathrm{d} \mathrm{X}_t=\boldsymbol{\mathrm{v}_t}(\mathrm{X}_t) \mathrm{d} t + \sigma(X_t) \mathrm{d} \mathrm{W}_t.\label{SDE}
\end{align}$$

Denote by $\mathrm{P}_t$ the transition function of the Markov process

$$\begin{align}
(\mathrm{P}_t f)(x)=\int f(y)\mathrm{P}(t, x, \mathrm{d} y)\notag.
\end{align}$$

We can easily check that $\mathrm{P}_t$ is a linear operator and an example of a Markov semigroup.

Define the generator $\mathscr{L}f=\lim\_{t\rightarrow 0} \frac{\mathrm{P}_t f - f}{t}$, where $\mathrm{P}_t=e^{t \mathscr{L}}$. Analyzing the conditional expectation $u(s, x)=\mathbb{E}(f(\mathrm{X}_t)\|\mathrm{X}_s=x)$ for a bounded function $f$ via Itô's formula, where $s\leq t$, we have the *backward Kolmogorov equation* $-\partial_s u=\mathscr{L}u$, where

$$\begin{align}
\mathscr{L}&=\boldsymbol{\mathrm{v}}\cdot \nabla + \frac{1}{2} \Sigma:D^2\notag\\
           &=\sum_{j=1}^d \mathrm{v}_j\frac{\partial}{\partial x_j} + \frac{1}{2}\sum_{i,j=1}^d \Sigma_{ij}\frac{\partial^2}{\partial x_i \partial x_j}\notag.
\end{align}$$

where $\nabla$ and  $\nabla\cdot$ denote the gradient and the divergence in $\mathbb{R}^d$, $\Sigma(x)=\sigma(x) \sigma(x)^\intercal$ and $D^2$ denotes the Hessian matrix. 


<!-- # https://openreview.net/pdf?id=x9tAJ3_N0k -->

### Fokker-Planck PDE

Further define the semigroup $\mathrm{P}_t^{*}$ that acts on probability measures 

$$\begin{align}
\mathrm{P}^{*}_t \mu(\Gamma)=\int \mathrm{P}(t, x, \Gamma)\mathrm{d} \mu(x)\notag.
\end{align}$$

The semigroups $\mathrm{P}_t$ and $\mathrm{P}_t^{*}$ are adjoint in $L^2$ such that

$$\begin{align}
\int (\mathrm{P}_t f)\mathrm{d}\mu=\int f\mathrm{d}(\mathrm{P}_t^{*}\mu)\notag,
\end{align}$$

which yields

$$\begin{align}
\int \mathscr{L} f h \mathrm{d} x = \int f \mathscr{L}^* h \mathrm{d}x, \text{ where } \mathrm{P}_t^*=e^{t {\mathscr{L}}^*}.\notag
\end{align}$$


Let $p_t$ denote the law of the Markov process at time $t$. Then $p_t$ satisfies

$$\begin{align}
\frac{\partial p_t}{\partial t} =\mathscr{L}^* p_t,\notag
\end{align}$$

which is the Fokker-Planck equation (FPE), also known as *forward Kolmogorov equation*. Analyzing the evolution of the probability densities, we have

$$\begin{align}
\mathscr{L}^{*} p_t&=\nabla \cdot \bigg(-\boldsymbol{\mathrm{v}} p_t + \frac{1}{2} \nabla\cdot\big(\Sigma p_t\big)\bigg) \notag \\
                &=\nabla \cdot \bigg(-\boldsymbol{\mathrm{v}} p_t + \frac{1}{2} \big(\nabla\cdot \Sigma\big) p_t + \frac{1}{2} \Sigma \nabla p_t \bigg) \notag \\
                &=\nabla \cdot \bigg(-\underbrace{\bigg(\boldsymbol{\mathrm{v}} - \frac{1}{2} \big(\nabla\cdot \Sigma\big) - \frac{1}{2} \Sigma \nabla \log p_t\bigg)}_{\boldsymbol{\nu}_t} p_t \bigg), \label{FPE}
\end{align}$$

where the last equality follows by $\nabla \log p_t = \frac{\nabla p_t}{p_t}$. One can easily derive a *backward Kolmogorov equation* from a *forward Kolmogorov equation* by invoking the integration by parts, e.g. Eq.(15) of {% cite provably_schrodinger_bridge %}.


### Probability Flow

With $\boldsymbol{\nu_t}=\boldsymbol{\mathrm{v}} - \frac{1}{2} \big(\nabla\cdot \Sigma\big) - \frac{1}{2} \Sigma \nabla \log p_t$, the FPE is recast as the transport equation {% cite OT_applied_math %} or the continuity equation in fluid dynamics {% cite log_concave_sampling %}

$$\begin{align}
\partial_t p_t =- \nabla \cdot ({\boldsymbol{\nu_t}} p_t).\label{ODE}
\end{align}$$

Interestingly, it corresponds to the probability flow ODE {% cite score_sde %}

$$\begin{align}
\mathrm{d} X_t={\boldsymbol{\nu_t}}(X_t) \mathrm{d} t.\notag
\end{align}$$




Applying the instantaneous change of variables {% cite neural_ode %}, the **log-likelihood** follows that

$$\begin{align}
\log p_0(x_0)=\log p_T(x_T) + \int_0^T \nabla \cdot {\boldsymbol{\nu_t}}(x_t) \mathrm{d} t,\notag
\end{align}$$

where $x_t$ solves the probability flow ODE from $x_0$. This provides an elegant way to compute the likelihood for diffusion models.


In practice, it is expensive to evaluate the divergence $\nabla \cdot {\boldsymbol{\nu_t}}$. We can adopt the Hutchinson trace estimator {% cite Hutchinson89 %}

$$\begin{align}
\nabla \cdot {\boldsymbol{\nu_t}} = \mathbb{E} \big[\epsilon^\intercal \nabla {\boldsymbol{\nu_t}} \epsilon \big],\notag
\end{align}$$

where $\nabla {\boldsymbol{\nu_t}}$ is the Jacobian of ${\boldsymbol{\nu_t}}$, whose trace is $\nabla \cdot {\boldsymbol{\nu_t}}$; the random variable $\epsilon$ is a standard Gaussian vector and $\epsilon^\intercal \nabla {\boldsymbol{\nu_t}}$ can be efficiently computed using reverse-mode automatic differentiation.



#### Wasserstein Gradient Flow

Consider a homogeneous case where $\boldsymbol{\mathrm{v_t}}\equiv -\nabla \mathrm{V}$ and $\Sigma(x)=2\boldsymbol{\text{I}}$ in Eq.\eqref{SDE}; then the vector field $\boldsymbol{\nu}$ can be interpreted as the *tangent vector* of the curve of measures $t\rightarrow p_t$ {% cite JKO98 %} {% cite log_concave_sampling %}. Define a functional $\mathcal{F}=\text{KL}(\cdot\|\|\pi)$, where $\pi\propto \exp(-\mathrm{V})$. We have

$$\begin{align}
\mathcal{F}(p)=\int p \log \frac{p}{\pi} = \int p \mathrm{V} + \int p \log p+\text{constant}.\notag
\end{align}$$

Taking the first variation of $\mathcal{F}$ at $p$, we have

$$\begin{align}
\delta \mathcal{F}(p)= \mathrm{V} + \log p+\text{constant}.\notag
\end{align}$$

The Wasserstein gradient at $p$ is

$$\begin{align}
\nabla_{\text{W}_2} \mathcal{F}(p):=\nabla \delta \mathcal{F}(p)= \nabla \mathrm{V} + \nabla\log p=-\boldsymbol{\nu},\notag
\end{align}$$

where the last equality follows by Eq.\eqref{FPE}.

Now the transport equation \eqref{ODE} can also be formulated as the Wasserstein gradient flow of $\mathcal{F}$ 

$$\begin{align}
\partial_t p_t =\nabla \cdot \bigg(\nabla_{\text{W}_2} \mathcal{F}(p_t) p_t\bigg).\notag
\end{align}$$



The following is a demo that describes the connections:

<p align="center">
    <img src="/images/ODE_PDE_SDE.png" width="300" />
</p>

#### Acknowledgment

Big thanks to my friend Jiang Nan for helping build this website!




<br><br><br>

### Citation

{% raw %}
```bibtex
@misc{deng2023_flow_diffusion_pde,
  title   ={{The Triangle of Flow, Diffusion, and PDE}},
  author  ={Wei Deng},
  journal ={A Sampler's Odyssey},
  year    ={2023},
  howpublished = {\url{https://www.weideng.org/posts/flow_diffusion/}}
}
```
{% endraw %}