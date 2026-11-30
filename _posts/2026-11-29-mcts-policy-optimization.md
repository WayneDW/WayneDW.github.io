---
title: 'Monte-Carlo Tree Search as Policy Optimization'
subtitle: What the AlphaZero search heuristic is secretly optimizing
date: 2026-11-29
permalink: /posts/mcts_policy_opt/
categories: [RL]
---

AlphaZero {% cite silver2017alphazero %} and MuZero {% cite schrittwieser2020muzero %} combine deep RL with Monte-Carlo tree search (MCTS) and achieve super-human performance in Go, chess, and Atari. However, the search relies on a handcrafted action selection rule that is only partially understood. {% cite grill2020monte %} shows that this heuristic approximately solves a **regularized policy optimization** problem, the same family as TRPO {% cite TRPO %} and MPO {% cite abdolmaleki2018maximum %}.


### Background: How MCTS Works

Before taking a real move from state $$\mathrm{x}$$, MCTS spends a budget of $$\mathrm{N_{sim}}$$ *imaginary* simulations to look ahead. It grows a search tree rooted at $$\mathrm{x}$$, and every node stores two statistics per action: the visit count $$\mathrm{n(x,a)}$$ and the average return $$\mathrm{Q(x,a)}$$ observed after taking $$\mathrm{a}$$. Each simulation has three steps {% cite kocsis2006bandit %}:

* **Selection**: starting from the root, repeatedly pick an action by a selection rule until reaching a leaf.
* **Expansion and evaluation**: add the leaf to the tree and estimate its value, by a random rollout in classical MCTS or by a value network $$\mathrm{v_\theta}$$ in AlphaZero.
* **Backup**: propagate the value back along the visited path and update the running averages,

$$\begin{align}
\mathrm{Q(x,a)\leftarrow\frac{n(x,a)\,Q(x,a)+G}{n(x,a)+1},\qquad n(x,a)\leftarrow n(x,a)+1},\notag
\end{align}$$

where $$\mathrm{G}$$ is the return observed below $$\mathrm{(x,a)}$$ in this simulation.

After the budget is spent, the agent acts according to the root visit counts, i.e. the most visited action is the one the search trusts most. The whole question is therefore the **selection rule**: given a limited budget, which branch should the next simulation explore?


#### Each Node is a Multi-Armed Bandit

At a single node, choosing an action resembles pulling an arm of a slot machine with unknown mean payoff. Always choosing the arm with the highest $$\mathrm{Q}$$ is risky: an arm that was unlucky in its first few pulls may never be tried again. The classical fix is *optimism under uncertainty*, i.e. add a bonus that is large for rarely tried arms. UCB1 {% cite auer2002finite %} chooses

$$\begin{align}
\mathrm{a^\star=\arg\max_a\bigg[Q(x,a)+c\sqrt{\frac{\log N}{n(x,a)}}\bigg]},\qquad \mathrm{N=\textstyle\sum_b n(x,b)}.\notag
\end{align}$$

The bonus is roughly a confidence width: $$\mathrm{Q(x,a)}$$ averages $$\mathrm{n(x,a)}$$ noisy returns, so its error shrinks like $$\mathrm{1/\sqrt{n(x,a)}}$$. Meanwhile the slowly growing $$\mathrm{\log N}$$ guarantees that every arm is eventually revisited. Applying UCB1 at every node of the tree gives the UCT algorithm {% cite kocsis2006bandit %}.


#### AlphaZero: Adding a Learned Prior

UCT treats all actions equally, which is hopeless in Go with about 250 legal moves per position. AlphaZero additionally has a policy network $$\mathrm{\pi_\theta(a\mid x)}$$ that already suggests plausible moves, and uses it to weight the exploration bonus. Following the PUCB idea of {% cite rosin2011multi %}, it selects

$$\begin{align}\label{puct}
\mathrm{a^\star=\arg\max_a \bigg[\underbrace{Q(x,a)}_{exploit}+\underbrace{c\cdot\pi_\theta(a\mid x)\cdot\frac{\sqrt{\sum_b n(x,b)}}{1+n(x,a)}}_{explore}\bigg]}.
\end{align}$$

Each factor of the bonus has a simple role:

* $$\mathrm{\pi_\theta(a\mid x)}$$: the network's prior decides **where** to explore. Moves it considers implausible receive almost no simulations, which effectively prunes the tree.
* $$\mathrm{1/(1+n(x,a))}$$: the bonus decays as an action is visited, since its $$\mathrm{Q}$$ estimate becomes reliable; the $$\mathrm{+1}$$ handles unvisited actions.
* $$\mathrm{\sqrt{\sum_b n(x,b)}}$$: the bonus of every *neglected* action grows with the total budget, so no action with a nonzero prior is starved forever.
* $$\mathrm{c}$$: trades off exploration and exploitation.

**A toy example.** Take $$\mathrm{c=1}$$ and $$\mathrm{N=100}$$ visits so far. Action A has $$\mathrm{Q=0.50}$$, prior $$\mathrm{0.6}$$, and $$\mathrm{80}$$ visits; action B has $$\mathrm{Q=0.45}$$, prior $$\mathrm{0.3}$$, and $$\mathrm{10}$$ visits. The scores are

$$\begin{align}
\mathrm{A: 0.50+0.6\cdot\frac{10}{81}\approx 0.57},\qquad \mathrm{B: 0.45+0.3\cdot\frac{10}{11}\approx 0.72}.\notag
\end{align}$$

B is selected despite its lower $$\mathrm{Q}$$, because it is under-explored *relative to its prior*. Visiting B more either confirms it is worse, shrinking its bonus, or reveals that it was underestimated.

Unlike UCB1, the formula \eqref{puct} was tuned empirically rather than derived from a regret bound, so it is natural to ask what it optimizes. Note that after search, the root visit distribution is both the acting policy and the training target that is distilled back into $$\mathrm{\pi_\theta}$$; the rest of this post shows that this distribution approximately solves a regularized policy optimization problem.


### Regularized Policy Optimization

Model-free policy optimization updates the policy by solving a local problem over the simplex $$\mathrm{\mathcal{S}}$$:

$$\begin{align}
\mathrm{\pi_{\theta'}=\arg\max_{y\in\mathcal{S}}\ q^\intercal y-\mathcal{R}(y, \pi_\theta)}.\notag
\end{align}$$

Setting $$\mathrm{\mathcal{R}=0}$$ recovers policy iteration; TRPO and MPO use the KL divergence between consecutive policies; maximum-entropy RL {% cite haarnoja2017reinforcement %} uses the negative entropy. The regularizer keeps the update close to the current policy and stabilizes training.


### MCTS Tracks a Regularized Solution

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
\mathrm{\bar\pi=\arg\max_{y\in\mathcal{S}}\ q^\intercal y-\lambda_N KL(\pi_\theta\Vert y)}.
\end{align}$$

The KKT condition gives the closed form

$$\begin{align}
\mathrm{\bar\pi(a)=\lambda_N\frac{\pi_\theta(a)}{\alpha-q_a}},\notag
\end{align}$$

where $$\mathrm{\alpha}$$ is chosen such that $$\mathrm{\bar\pi}$$ sums to one. This differs slightly from the softmax $$\mathrm{\pi_\theta\exp(q/\lambda_N)}$$ obtained with the forward KL $$\mathrm{KL(y\Vert\pi_\theta)}$$.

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

Since $$\mathrm{\lambda_N=\tilde{O}(1/\sqrt{N})}$$, the prior dominates at small budgets and the search Q-values dominate as $$\mathrm{N}$$ grows.


#### A Family of Divergences

The same argument holds for any $$\mathrm{f}$$-divergence $$\mathrm{D_f(p,q)=\sum_b q(b)f(p(b)/q(b))}$$, where the selection rule becomes $$\mathrm{\arg\max_a[q_a-\lambda f'(\hat\pi(a)/\pi_\theta(a))]}$$. Different choices recover different heuristics, including a prior-weighted UCT {% cite kocsis2006bandit %}:

<style>
.divergence-table {
  display: table !important;
  width: 100%;
  border-collapse: collapse;
  margin: 1.25rem 0 1.75rem;
  font-size: 0.9em;
  border: 1px solid #d0d7de;
}
.divergence-table th,
.divergence-table td {
  padding: 0.55rem 0.85rem;
  border: 1px solid #d0d7de;
  vertical-align: middle;
  background: #fff;
}
.divergence-table th {
  text-align: center;
  font-weight: 700;
  background: #f6f8fa;
}
.divergence-table td:first-child {
  font-weight: 600;
  background: #f6f8fa;
}
</style>

| Algorithm | $$\mathrm{f(x)}$$ | Divergence | Selection rule |
|:---|:---:|:---:|:---|
| AlphaZero | $$\mathrm{-\log x}$$ | Reverse KL | $$\mathrm{q_a+c\,\pi_\theta(a)\frac{\sqrt{N}}{1+n_a}}$$ |
| UCT | $$\mathrm{2-2\sqrt{x}}$$ | Hellinger | $$\mathrm{q_a+c\sqrt{\frac{\pi_\theta(a)}{1+n_a}}}$$ |
| — | $$\mathrm{x\log x}$$ | Forward KL | $$\mathrm{q_a+\frac{c}{\sqrt{N}}\log\frac{\pi_\theta(a)}{1+n_a}}$$ |
{:.divergence-table}


### Replacing Visit Counts with the Exact Solution

The visit distribution $$\mathrm{\hat\pi}$$ is only an approximation of $$\mathrm{\bar\pi}$$, and it is a poor one when the simulation budget is small:

* A newly discovered high-value leaf needs many extra simulations before it shows up in $$\mathrm{\hat\pi}$$, while $$\mathrm{\bar\pi}$$ reads it from the Q-values immediately.
* $$\mathrm{\hat\pi}$$ is a ratio of integers, so it has limited resolution when $$\mathrm{N_{sim}}$$ is small.
* Actions that are never visited receive no improvement signal in the distillation target.

The authors therefore use $$\mathrm{\bar\pi}$$ directly in three places: sampling real actions from $$\mathrm{\bar\pi}$$ (**Act**), sampling tree actions from $$\mathrm{\bar\pi}$$ instead of the deterministic rule \eqref{puct} (**Search**), and distilling $$\mathrm{\bar\pi}$$ into the prior (**Learn**):

$$\begin{align}
\mathrm{\theta\leftarrow\theta-\eta\nabla_\theta E_{x_{root}}\Big[KL\big(\bar\pi(\cdot\mid x_{root})\Vert\pi_\theta(\cdot\mid x_{root})\big)\Big]}.\notag
\end{align}$$

Computing $$\mathrm{\bar\pi}$$ is cheap: the normalizer $$\mathrm{\sum_b\lambda_N\pi_\theta(b)/(\alpha-q_b)}$$ is monotone in $$\mathrm{\alpha}$$, so a bisection over

$$\begin{align}
\mathrm{\alpha\in\Big[\max_b\big(q_b+\lambda_N\pi_\theta(b)\big),\ \max_b q_b+\lambda_N\Big]}\notag
\end{align}$$

suffices. Combining all three variants (**All**) turns the whole procedure into MPO-style updates both inside the tree and at the root.


### Empirical Results

With MuZero as the baseline, the gains are largest when the budget is low relative to the number of actions. On Ms Pacman with $$\mathrm{N_{sim}=5}$$, All significantly outperforms MuZero in both learning speed and final score, while the two become comparable around $$\mathrm{N_{sim}\geq 24}$$. The ablation shows that **Learn** drives the gains at 5 simulations, whereas **Search** matters most at 50 simulations because deeper nodes still receive few visits.

For continuous control (DeepMind Control Suite from pixels), each action dimension is discretized into a few bins, which yields a large branching factor. All again outperforms MuZero at low budgets and converges faster at higher budgets.


### Takeaway

MCTS and model-free policy optimization are closer than they look: the AlphaZero search computes an approximate reverse-KL-regularized policy improvement with tree-estimated Q-values. Making this connection explicit removes the discretization noise of visit counts and makes the search robust to small simulation budgets, a regime that also matters for test-time search in LLM reasoning.


<br><br><br>

### Citation

{% raw %}
```bibtex
@misc{deng2026_mcts_policy_opt,
  title   ={{Monte-Carlo Tree Search as Policy Optimization}},
  author  ={Wei Deng, Claude},
  journal ={A Sampler's Blog},
  year    ={2026},
  howpublished = {\url{https://www.weideng.org/posts/mcts_policy_opt/}}
}
```
{% endraw %}
