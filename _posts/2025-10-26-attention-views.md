---
title: 'Three Views of Attention'
subtitle: How attention connects to optimal transport, policy gradient, and Kalman filter.
date: 2025-10-26
permalink: /posts/attention_ot/
categories: [Transformer, RL, Theory]
---

The attention module {% cite attention_need %} is the computational engine behind modern LLMs. Its forward pass returns a weighted average of values, and its backward pass sends a gradient through those weights. Three classical objects describe the same weights from different sides. Entropic optimal transport says which coupling the softmax is. Policy gradient says how the training loss moves the weights. A Gaussian kernel smoother, and through it a Kalman filter, says what that coupling can compute on a linear state-space model.

The forward identity is

$$\begin{align}
\text{Attention:} \ \  \mathrm{A=\text{Softmax}\bigg(\dfrac{QK^{\intercal}}{\sqrt{d}}\bigg)} \ \  \Longleftrightarrow \ \  \text{EOT:} \ \  \mathrm{L_C(P)= \min_{P 1 = 1,\, P\geq 0}\langle P, C\rangle -  \varepsilon\ H(P)},\notag
\end{align}$$

with cost $$\mathrm{C=-QK^{\intercal}}$$ and entropy weight $$\mathrm{\varepsilon=\sqrt{d}}$$. The backward identity is that the gradient of a softmax attention head is a REINFORCE update with a baseline. The filtering identity is an inclusion followed by an approximation,

$$\begin{align}
\text{Softmax self-attention}\supseteq \text{Gaussian kernel smoother} \approx \text{Kalman filter}.\notag
\end{align}$$


## The Forward Pass is Optimal Transport

Entropic optimal transport {% cite EOT_attention %} asks for the coupling that moves one distribution to another at low cost, while remaining smooth. For one attention head, let $$\mathrm{Q, K\in \mathbb{R}^{n\times d}}$$ and let $$\mathrm{C=-QK^{\intercal}}$$. The one-sided problem fixes each query separately: every row of $$\mathrm{P}$$ is a distribution over keys,

$$\begin{align}
\mathrm{L_C(P)= \min_{P 1 = 1,\, P\geq 0}\langle P, C\rangle -  \varepsilon\ H(P)}, \label{EOT_attention}
\end{align}$$

where $$\mathrm{H(P)=-\sum_{i,j=1}^n p_{ij} \log p_{ij}}$$ is the discrete entropy. This is not a coupling with two prescribed marginals. Each query is normalized on its own, which is exactly the constraint used by softmax attention.

To enforce the row sums, introduce multipliers $$\lambda \in \mathbb{R}^n$$. With $$\varepsilon=\sqrt{d}$$, the Lagrangian is

$$\begin{align}
\mathrm{\mathcal{L}(P, \lambda)
= \langle P, C \rangle
+ \sqrt{d}\,\langle P, \log P \rangle
+ \lambda^\top (\mathbf{1} - P \mathbf{1})}.\notag
\end{align}$$

The first term is the transport cost, the second is the entropy regularizer, and the third enforces $$\sum_j P_{ij}=1$$. At the optimum the derivative with respect to $$\mathrm{P_{ij}}$$ vanishes,

$$\begin{align}
\mathrm{\frac{\partial \mathcal{L}}{\partial P_{ij}}
= C_{ij} + \sqrt{d}(1 + \log P_{ij}) - \lambda_i = 0},\notag
\end{align}$$

so

$$\begin{align}
\mathrm{P_{ij} \propto \exp\!\Big(-\frac{C_{ij}}{\sqrt{d}}\Big)=\exp\!\Big(\frac{(QK^{\intercal})_{ij}}{\sqrt{d}}\Big)}.\notag
\end{align}$$

Normalizing each row gives the attention matrix,

$$\begin{align}
\mathrm{P=\text{Softmax}\bigg(\dfrac{QK^\intercal}{\sqrt{d}}\bigg)\equiv A}. \label{solution_OT}
\end{align}$$

The softmax in attention is therefore the Shannon-entropy regularizer in this one-sided transport problem. A larger $$\varepsilon$$ spreads each row; a smaller $$\varepsilon$$ concentrates it on the lowest-cost keys.

### Locality bias and a prior

ALiBi {% cite press2022train %} adds a distance penalty to the attention scores. In the transport problem the same penalty is an extra term on the entropy,

$$\begin{align}
\mathrm{H'(P)=H(P)-\gamma \sum_{i,j=1}^n P_{ij} |i-j|}. \notag
\end{align}$$

Nearby keys become cheaper, so the coupling prefers local matches.

The entropy can also be replaced by a Kullback-Leibler divergence to a prior $$\pi$$,

$$\begin{align}
\mathrm{L_{C, KL}(P)= \min_{P 1 = 1,\, P\geq 0}\langle P, C\rangle +  \varepsilon\ KL(P, \pi)}. \notag
\end{align}$$

This is the same problem as \eqref{EOT_attention} after changing the cost to $$\mathrm{C_{KL}=C-\varepsilon \log \pi}$$. A location preference, or another inductive bias, enters as that prior rather than as a hard mask.


## The Backward Pass is Policy Gradient

The forward pass produces a distribution. Training differentiates through it. Let $$\mathcal{L}(c)$$ be the loss of one attention row $$\mathrm{Attention}(c)=\sum_{j=1}^n \mathrm{Softmax}(c/\varepsilon)_j v_j$$, and write $$\mathrm{u_j=\mathrm{Softmax}(c/\varepsilon)_j}$$. The softmax Jacobian {% cite EOT_attention %} is

$$\begin{align}
\mathrm{\dfrac{\partial u_k}{\partial c_j} = \frac{1}{\varepsilon} u_k(\delta_{kj} - u_j)}.\label{partial_grad}
\end{align}$$

If $$\mathrm{g=\partial \mathcal{L}/\partial u}$$, the gradient with respect to the score is

$$\begin{align}
\mathrm{\dfrac{\partial \mathcal{L}(c)}{\partial c_j}}&= \mathrm{\sum_{k=1}^n  g_k \dfrac{\partial u_k}{\partial c_j}} \notag \\
&=\frac{1}{\varepsilon} \mathrm{\sum_{k=1}^n  g_k  u_k(\delta_{kj} - u_j)} \notag \\
&=\mathrm{\frac{u_j}{\varepsilon} \bigg(g_j   - \sum_{k=1}^n  g_k  u_k\bigg)} \notag \\
&=\mathrm{\frac{u_j}{\varepsilon}  \big(g_j   - E_u[g]\big) }. \notag
\end{align}$$

The term $$\mathrm{g_j-E_u[g]}$$ is the advantage of choosing token $$j$$: its utility minus the average utility under the current attention distribution. This is the REINFORCE policy gradient {% cite williams1992simple %} with a baseline. The baseline does not change the expected gradient; it reduces variance. Attention training is ordinary backpropagation, but the quantity being backpropagated is the same advantage that appears when a stochastic policy is reinforced.


## Attention as a Kalman Filter

The transport view describes the weights, and the policy-gradient view describes how a loss moves them. Neither says what those weights can compute. For a linear Gaussian state-space model, a causal attention head can approximate the Kalman filter {% cite Transformer_filter %}. The argument has two steps: softmax attention contains a Gaussian kernel smoother, and a sharp enough smoother stays close to the Kalman estimate.

### Kalman filter

A Kalman filter {% cite bayes_filtering %} tracks the hidden state of

$$\begin{align}
\mathrm{x}_n&=\mathrm{A} \mathrm{x}_{n-1} + \mathrm{w}_{n-1}, \ \ \mathrm{w}_{n-1}\sim \mathrm{N}(0, \mathrm{Q})\notag\\
\mathrm{y}_n&=\mathrm{H}\mathrm{x}_n + \mathrm{r}_n, \ \ \mathrm{r}_n \sim \mathrm{N}(0, \mathrm{R}). \notag
\end{align}$$

If $$\mathrm{\widehat x}_n^{\star}$$ is the Kalman estimate, the update is the linear map

$$\begin{align}
    \mathrm{\widehat x}_n^{\star}=\mathrm{(A-KH)} \mathrm{\widehat x}_{n-1}^{\star} + \mathrm{K y}_{n-1}=\begin{bmatrix}  \mathrm{A - KH} &  \mathrm{K} \end{bmatrix}  \begin{bmatrix} \mathrm{\widehat x}_{n-1}^{\star} \\ \mathrm{y}_{n-1} \end{bmatrix}, \label{kf_setting}
\end{align}$$

where $$\mathrm{K}$$ is the Kalman gain. More details are in the [ensemble Kalman filter notes](https://www.weideng.org/posts/ensemble_kalman_filter/).

### A causal attention head

Consider one self-attention head, with the MLP replaced by the identity. On tokens $$\mathrm{q_0,\ldots,q_N}$$ the head returns

$$\begin{align}
\mathrm{F(q_0, \cdots, q_N; q)=\sum_{i=0}^N \frac{e^{q^\intercal D q_i}}{\sum_{j=0}^N e^{q^\intercal D q_j}} M q_i.} \notag
\end{align}$$

A transformer filter keeps only the previous $$\mathrm{m}$$ tokens,

$$\begin{align}
\mathrm{F(q_{n-m+1}, \cdots, q_n; q)=\sum_{i=n-m+1}^n \frac{e^{q^\intercal D q_i}}{\sum_{j=n-m+1}^n e^{q^\intercal D q_j}} M q_i.} \label{transformer_filter}
\end{align}$$

The token $$\mathrm{q}_i$$ encodes the $$i$$-th state estimate and observation. Motivated by \eqref{kf_setting}, the filter reads

$$\begin{align}
    \mathrm{\widehat x}_n=\mathrm{F(q_{n-m+1}, \cdots, q_n; q_n)}. \notag
\end{align}$$

When $$\mathrm{m=1}$$, the head sees only the latest pair and the update has the same inputs as the Kalman recursion.

### Softmax attention contains a Gaussian kernel smoother

A Gaussian kernel smoother averages nearby points,

$$\begin{align}
\mathrm{F(q_0, \cdots, q_N; q)=\sum_{i=0}^N \frac{e^{-(z - z_i)^\intercal P (z - z_i)}}{\sum_{j=0}^N e^{-(z - z_j)^\intercal P (z - z_j)}} M z_i,} \label{gks}
\end{align}$$

and gives a closer point $$\mathrm{z_i}$$ a higher weight. The quadratic form expands as

$$\begin{align}
\mathrm{(u-v)^\intercal P (u-v)=\sum_{i,j=1}^n \bigg(u_i P_{i,j} u_j - u_i P_{i,j} v_j -  v_i P_{i,j} u_j + v_i P_{i,j}v_j \bigg)}. \notag
\end{align}$$

Let $$\mathrm{\phi(u)=(1, u_1,\ldots,u_n, u_1 u_1, u_1 u_2, \ldots, u_n u_n)}$$ collect the constant, linear and quadratic monomials, and define matrices $$\mathrm{A}$$, $$\mathrm{B}$$ and $$\mathrm{C}$$ that place the blocks of $$\mathrm{P}$$ onto those monomials:

$$\begin{align}
&\mathrm{A_{i,j}=0} \text{ if } \mathrm{j\neq 1} \text{ or } \mathrm{i\in\{1, 2, \cdots, n+1\}}, \text{ otherwise } \mathrm{A_{i,j}=P_{i,j}}, \notag \\
& \mathrm{B_{i,j}=0} \text{ if } \mathrm{i,j\in\{1, n+2, n+3, \cdots, n^2+n+1\}}, \text{ otherwise } \mathrm{B_{i,j}=P_{i,j}}, \notag \\
& \mathrm{C_{i,j}=0} \text{ if } \mathrm{i\neq 1} \text{ or } \mathrm{j\in\{1, 2, \cdots, n+1\}}, \text{ otherwise } \mathrm{C_{i,j}=P_{i,j}}. \notag
\end{align}$$

Then

$$\begin{align}
\mathrm{\sum_{i,j=1}^n \bigg(u_i P_{i,j} u_j - u_i P_{i,j} v_j -  v_i P_{i,j} u_j + v_i P_{i,j}v_j \bigg)=\phi(u)^\intercal (A-2B+C) \phi(v)}. \notag
\end{align}$$

The Gaussian kernel is therefore a bilinear form in the lifted features $$\phi$$. Choosing $$\mathrm{D=A-2B+C}$$ makes the transformer filter \eqref{transformer_filter} equal to the kernel smoother \eqref{gks}. Softmax attention contains the smoother as a special case. This is the same softmax that the transport problem selected in \eqref{solution_OT}; the filter construction only chooses the query and key features so that the score becomes a squared distance.

### The smoother stays close to the Kalman estimate

Take the past $$\mathrm{m}$$ state estimates and observations as tokens, and write the head as

$$\begin{align}
    \begin{bmatrix} \mathrm{\widehat x}_{n-m} \\ \mathrm{y}_{n-m} \end{bmatrix}, \cdots, \begin{bmatrix} \mathrm{\widehat x}_{n-1} \\ \mathrm{y}_{n-1} \end{bmatrix} \rightarrow \mathrm{\widehat x_{n}=\sum_{i=n-m+1}^n \alpha_{i, n} \widetilde x_i},  \label{update_trans_filter}
\end{align}$$

where

$$\begin{align}
     \mathrm{\alpha_{i, n}=\dfrac{\exp(-\beta\|\widetilde x_i - \widetilde x_n\|_2^2)}{\sum_{j=n-m+1}^n \exp(-\beta\|\widetilde x_j - \widetilde x_n\|_2^2)}, \quad \widetilde x_n }=  \begin{bmatrix}  \mathrm{A - KH} &  \mathrm{K} \end{bmatrix}  \begin{bmatrix} \mathrm{\widehat x}_{n-1} \\ \mathrm{y}_{n-1} \end{bmatrix}.\notag
\end{align}$$

The vector $$\widetilde x_n$$ is the Kalman-style prediction formed from the latest pair. The attention weights then average the neighboring predictions. The gap to that latest prediction satisfies

$$\begin{align}
    \mathrm{\|\widehat x_{n}-\widetilde x_n\|_2} &=\mathrm{\bigg\|\sum_{i=n-m+1}^n \alpha_{i, n} (\widetilde x_i-\widetilde x_n)}\bigg\|_2 \notag \\
    &\leq \mathrm{\sum_{i=n-m+1}^n \alpha_{i, n} \|\widetilde x_i-\widetilde x_n\|_2} \notag \\
    &< \mathrm{\sum_{i=n-m+1}^n \exp\big(-\beta \|\widetilde x_i - \widetilde x_n\|_2^2 \big) \|\widetilde x_i-\widetilde x_n\|_2} \notag \\
    &\leq \mathrm{\max_{\gamma\geq 0} e^{-\beta \gamma^2} \gamma m} \notag \\
    &=\mathrm{e^{-1/2}(2\beta)^{-1/2}m}.\label{upper_bound_1}
\end{align}$$

The second inequality uses $$\sum_j \exp(-\beta\|\widetilde x_j-\widetilde x_n\|_2^2)>1$$. The maximum of $$\mathrm{e^{-\beta\gamma^2}\gamma}$$ is attained at $$\gamma=(2\beta)^{-1/2}$$.

Let $$\mathrm{A-KH=Q\Sigma Q^{-1}}$$ and assume $$\lambda_{\max}(\Sigma)<1$$. Then $$\|(A-KH)^i\|_2$$ decays geometrically, and the error against the Kalman estimate accumulates as

$$\begin{align}
    \|\mathrm{\widehat x}_t -  \mathrm{\widehat x}_t^{\star}\|_2
    &\leq \|\mathrm{\widehat x}_t -  \mathrm{\widetilde x}_t\|_2 \sum_{i=0}^n \|\mathrm{(A-KH)^i}\|_2\notag\\
    &\leq \mathrm{e^{-1/2}(2\beta)^{-1/2}m} \frac{\mathrm{\|Q\|_2 \|Q^{-1}\|_2}}{1-\lambda_{\max}}.\notag
\end{align}$$

Choosing the inverse temperature

$$\begin{align}
    \mathrm{\beta\geq \frac{m^2 \|Q\|_2^2 \|Q^{-1}\|^2_2}{2e\eta^2 (1-\lambda_{\max})^2 }}\notag
\end{align}$$

makes the transformer filter $$\eta$$-close to the Kalman filter. The same temperature that sharpens the transport coupling in \eqref{solution_OT} is what pulls the smoother toward the latest Kalman prediction.

Two consequences follow from this construction. The Kalman approximation does not need a positional embedding: the tokens already carry the state and the observation. The argument above also does not use the order of the earlier tokens, only their distances to the current prediction. Whether a permutation of that history leaves the estimate unchanged is a separate question. The construction uses one head; it does not explain why a trained transformer uses several.


## How the Three Views Meet

The three views are not three models. They are three statements about one softmax.

The transport view identifies the forward weights. With cost $$-QK^{\intercal}$$ and entropy weight $$\sqrt{d}$$, the optimal one-sided coupling is the attention matrix. ALiBi and a KL prior change the cost, and the same calculation returns a biased softmax.

The policy-gradient view begins after the forward pass. The row $$\mathrm{u}$$ is already a distribution, so the loss gradient with respect to the scores is $$\frac{u_j}{\varepsilon}(g_j-E_u[g])$$. Optimal transport says which distribution the head chose. Policy gradient says how a scalar loss changes the choice.

The filtering view asks what those weights can represent. Once the query and key features lift a squared distance, the softmax is a Gaussian kernel smoother. On a stable linear Gaussian model, a large enough inverse temperature keeps that smoother within $$\eta$$ of the Kalman estimate. The transport temperature and the filter temperature play the same role: they decide whether the row stays spread out or concentrates on one key. The Kalman argument says which estimator that distribution can imitate.

Each statement has a limited scope. The transport identity uses a separate simplex for each query, not a coupling with two fixed marginals. The Kalman result is an approximation for a linear Gaussian filter, not a claim that a language model is a Kalman filter. The policy-gradient identity is the softmax Jacobian written as an advantage; it does not turn attention training into interaction with an environment.

A few questions remain from the filtering construction. The approximation does not need positional embeddings. The multi-head mechanism is outside the one-head argument. And the backward pass of the filter, like the backward pass of ordinary attention, is still the policy-gradient identity above: the smoother is trained by reinforcing the tokens whose values reduce the loss.


### Citation

{% raw %}
```bibtex
@misc{deng2025_attention_views,
  title   ={{Three Views of Attention}},
  author  ={Wei Deng},
  journal ={A Sampler's Odyssey},
  year    ={2025},
  howpublished = {\url{https://www.weideng.org/posts/attention_ot/}}
}
```
{% endraw %}
