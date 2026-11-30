---
title: 'How to Understand Monte Carlo Tree Search'
subtitle: AlphaZero's search as regularized policy optimization
date: 2026-11-30
permalink: /posts/mcts_policy_opt/
categories: [RL, Sampling]
---

AlphaZero {% cite silver2017alphazero %} and MuZero {% cite schrittwieser2020muzero %} combine deep RL with Monte-Carlo tree search (MCTS), but their action selection rule is handcrafted and only partially understood. {% cite grill2020monte %} shows this heuristic approximately solves a **regularized policy optimization** problem. 



### How MCTS Works

#### One Simulation in Four Steps

Before taking an action from state $$\mathrm{x}$$, MCTS looks ahead by building a tree whose edges store visits and returns $$\mathrm{\big(n(x,a),\,Q(x,a)\big)}$$, using $$\mathrm{N_{sim}}$$ simulations, each with four steps {% cite kocsis2006bandit %}:

* **Selection**: from the root, pick actions until a leaf.
* **Expansion**: add a new child node to the leaf.
* **Evaluation** (rollout): score the new node by a rollout or a value network $$\mathrm{v_\theta}$$.
* **Backup** (backpropagation): along the visited path, update each edge's average return,

$$\begin{align}
\mathrm{Q(x,a)\leftarrow Q(x,a)+\frac{1}{n(x,a)+1}\big(G-Q(x,a)\big),\qquad n(x,a)\leftarrow n(x,a)+1},\notag
\end{align}$$

where $$\mathrm{G}$$ is the new noisy return below that edge.

<div style="display: flex; justify-content: center; gap: 10px;">
<figure style="text-align: center;">
    <img src="/images/mcts_algorithm.png" width="720" />
    <figcaption> Selection, expansion, evaluation, and backup in one MCTS simulation {% cite browne2012survey %}. </figcaption>
</figure>
</div>

Each simulation is one root-to-leaf path; across simulations, high-value and under-visited branches get more visits (**best-first**, not DFS/BFS). After search, play the most visited root action.


#### Each Node is a Bandit: UCB1 and UCT

At one node, picking an action is like a bandit with unknown mean payoff. Greedy $$\mathrm{Q}$$ is risky, so UCB1 adds an uncertainty bonus that favors rarely tried arms:

$$\begin{align}
\mathrm{a^\star=\arg\max_a\bigg[Q(x,a)+c\sqrt{\frac{\log N}{n(x,a)}}\bigg]},\qquad \mathrm{N=\textstyle\sum_b n(x,b)}.\notag
\end{align}$$

The bonus shrinks like $$\mathrm{1/\sqrt{n}}$$ as the estimate gets sharper, while $$\mathrm{\log N}$$ keeps every arm revisited. Applying UCB1 at every node gives UCT (≈ MCTS + UCB1-as-selection) {% cite kocsis2006bandit %}.


#### AlphaZero: PUCT with a Learned Prior

UCT treats all actions equally — hopeless in Go with ~250 legal moves. AlphaZero instead uses **PUCT** (Predictor + UCT) {% cite rosin2011multi %}, which weights the bonus by a policy prior $$\mathrm{\pi_\theta}$$:

$$\begin{align}\label{puct}
\mathrm{a^\star=\arg\max_a \bigg[\underbrace{Q(x,a)}_{exploit}+\underbrace{c\cdot\pi_\theta(a\mid x)\cdot\frac{\sqrt{\sum_b n(x,b)}}{1+n(x,a)}}_{explore}\bigg]}.
\end{align}$$

* $$\mathrm{\pi_\theta}$$: where to explore (implausible moves get almost no visits).
* $$\mathrm{1/(1+n)}$$: bonus decays as $$\mathrm{Q}$$ gets reliable.
* $$\mathrm{\sqrt{N}}$$: neglected actions slowly regain priority.
* $$\mathrm{c}$$: explore–exploit trade-off.

**Toy example.** With $$\mathrm{c=1}$$, $$\mathrm{N=100}$$: A has $$\mathrm{(Q,\pi,n)=(0.50,0.6,80)}$$, B has $$\mathrm{(0.45,0.3,10)}$$. Scores:

$$\begin{align}
\mathrm{A: 0.50+0.6\cdot\frac{10}{81}\approx 0.57},\qquad \mathrm{B: 0.45+0.3\cdot\frac{10}{11}\approx 0.72}.\notag
\end{align}$$

B wins despite lower $$\mathrm{Q}$$, because it is under-visited relative to its prior.


### MCTS as Regularized Policy Optimization

#### The Policy Optimization Template

Model-free policy optimization improves $$\mathrm{\pi_\theta}$$ one step at a time. Given a value vector $$\mathrm{q}$$ with $$\mathrm{q_a\approx Q(x,a)}$$, it picks a new action distribution $$\mathrm{\pi}$$ in the probability simplex $$\mathrm{\mathcal{S}=\{\pi\geq 0:\sum_a \pi(a)=1\}}$$, trading expected value against a penalty that keeps $$\mathrm{\pi}$$ near $$\mathrm{\pi_\theta}$$:

$$\begin{align}
\mathrm{\pi_{\theta'}=\arg\max_{\pi\in\mathcal{S}}\ q^\intercal \pi-\mathcal{R}(\pi, \pi_\theta)}.\notag
\end{align}$$

Setting $$\mathrm{\mathcal{R}=0}$$ gives classical policy iteration (greedy on $$\mathrm{q}$$), $$\mathrm{\mathcal{R}=-H(\pi)}$$ gives maximum-entropy RL (softmax), and a forward KL $$\mathrm{KL(\pi\Vert\pi_\theta)}$$ gives MPO-style trust regions {% cite abdolmaleki2018maximum %}.


#### PUCT Solves a Reverse-KL Problem

Define the empirical visit distribution and a multiplier with $$\mathrm{N=\sum_b n_b}$$:

$$\begin{align}
\mathrm{\hat\pi(a)=\frac{1+n_a}{\vert\mathcal{A}\vert+N}, \qquad \lambda_N=c\cdot\frac{\sqrt{N}}{\vert\mathcal{A}\vert+N}}.\notag
\end{align}$$

A simple algebra rewrites the selection rule \eqref{puct} as

$$\begin{align}
\mathrm{a^\star=\arg\max_a\bigg[q_a+\lambda_N\frac{\pi_\theta(a)}{\hat\pi(a)}\bigg]}.\notag
\end{align}$$

Now consider the regularized problem with a **reverse** KL penalty:

$$\begin{align}\label{pibar}
\mathrm{\bar\pi=\arg\max_{\pi\in\mathcal{S}}\ q^\intercal \pi-\lambda_N KL(\pi_\theta\Vert \pi)}.
\end{align}$$

Adding a multiplier $$\mathrm{\alpha}$$ for $$\mathrm{\sum_a \pi(a)=1}$$ and setting the derivative of the Lagrangian w.r.t. $$\mathrm{\pi(a)}$$ to zero:

$$\begin{align}
\mathrm{q_a+\lambda_N\frac{\pi_\theta(a)}{\pi(a)}-\alpha=0\ \ \Longrightarrow\ \ \bar\pi(a)=\lambda_N\frac{\pi_\theta(a)}{\alpha-q_a}},\notag
\end{align}$$

where $$\mathrm{\alpha>\max_a q_a}$$ normalizes $$\mathrm{\bar\pi}$$, unlike the softmax $$\mathrm{\pi_\theta e^{q/\lambda_N}}$$ from a forward KL. As $$\mathrm{\lambda_N=\tilde{O}(1/\sqrt{N})}$$ shrinks, $$\mathrm{\bar\pi}$$ shifts from the prior to the Q-values.

#### Visit Counts Track the Solution

{% cite grill2020monte %} shows that MCTS is chasing $$\mathrm{\bar\pi}$$ in two complementary ways:

* **Gradient ascent on counts**: the selected action maximizes the partial derivative of the objective in \eqref{pibar} w.r.t. visit counts:

$$\begin{align}
\mathrm{a^\star=\arg\max_a \frac{\partial}{\partial n_a}\Big(q^\intercal\hat\pi-\lambda_N KL(\pi_\theta\Vert\hat\pi)\Big)}.\notag
\end{align}$$

* **Tracking**: the selected action is always under-visited, i.e. $$\mathrm{\hat\pi(a^\star)\leq\bar\pi(a^\star)}$$. If $$\mathrm{\bar\pi}$$ is held fixed, then

$$\begin{align}
\mathrm{\Vert\bar\pi-\hat\pi\Vert_\infty\leq\frac{\vert\mathcal{A}\vert-1}{\vert\mathcal{A}\vert+N}},\notag
\end{align}$$

which matches the best $$\mathrm{O(1/N)}$$ rate achievable by any count-based distribution.


### Using the Exact Solution

#### Recipe

With few simulations, the visit distribution $$\mathrm{\hat\pi}$$ is a poor proxy for $$\mathrm{\bar\pi}$$: it is a ratio of small integers, and a newly found high-value action needs many extra visits before $$\mathrm{\hat\pi}$$ reflects it, while $$\mathrm{\bar\pi}$$ reads it from the Q-values at once. Since $$\mathrm{\bar\pi}$$ is cheap to compute, use it in place of $$\mathrm{\hat\pi}$$:

1. **Compute $$\mathrm{\bar\pi}$$**: the normalizer is monotone in $$\mathrm{\alpha}$$, so bisection on $$\mathrm{[\max_b(q_b+\lambda_N\pi_\theta(b)),\,\max_b q_b+\lambda_N]}$$ finds $$\mathrm{\alpha}$$ in a few steps.
2. **Act**: sample the real action from $$\mathrm{\bar\pi}$$ at the root, instead of the visit counts.
3. **Search**: inside the tree, sample actions from $$\mathrm{\bar\pi}$$ instead of the deterministic rule \eqref{puct}.
4. **Learn**: minimize $$\mathrm{KL(\bar\pi\Vert\pi_\theta)}$$ at the root, so unvisited actions also get a learning signal.

Using all three (**All**) turns both the tree search and the training into MPO-style regularized updates.


#### Empirical Results

Against MuZero, the gains are largest when the budget is small relative to the number of actions. On Ms Pacman with $$\mathrm{N_{sim}=5}$$, All clearly beats MuZero, and the two become comparable around $$\mathrm{N_{sim}\geq 24}$$; **Learn** drives the gains at 5 simulations, **Search** at 50. On DeepMind Control Suite, where discretized actions give a large branching factor, All again wins at low budgets and converges faster at higher ones.


### Takeaway

MCTS and model-free policy optimization are closer than they look: the AlphaZero search computes an approximate reverse-KL-regularized policy improvement with tree-estimated Q-values. Replacing visit counts with the exact solution removes their discretization noise and makes search robust at small simulation budgets, a regime that also matters for test-time search in LLM reasoning.

For large action spaces, Sampled MuZero {% cite hubert2021learning %} searches over sampled actions with a corrected prior. For scarce data, EfficientZero {% cite ye2021mastering %} adds a self-supervised consistency loss to the learned model, reaching human-level Atari with two hours of gameplay.


<br><br><br>

### Citation

{% raw %}
```bibtex
@misc{deng2026_mcts_policy_opt,
  title   ={{How to Understand Monte Carlo Tree Search}},
  author  ={Wei Deng, Claude},
  journal ={A Sampler's Blog},
  year    ={2026},
  howpublished = {\url{https://www.weideng.org/posts/mcts_policy_opt/}}
}
```
{% endraw %}
