import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 12, "font.family": "serif", "mathtext.fontset": "cm"})

T, n = 4.0, 4000
dt = T / n
t = np.linspace(0, T, n + 1)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

# (a) Mirror coupling of two 1-D Brownian motions started at x and y.
rng = np.random.default_rng(36)
x0, y0 = 1.0, -1.0
mid = (x0 + y0) / 2
X = x0 + np.concatenate([[0], np.cumsum(rng.normal(0, np.sqrt(dt), n))])
hit = np.argmax(X <= mid) if np.any(X <= mid) else n
Y = x0 + y0 - X
Y[hit:] = X[hit:]

ax = axes[0]
ax.plot(t, X, color="#1f77b4", lw=1.4, label=r"$X_t$")
ax.plot(t[: hit + 1], Y[: hit + 1], color="#d62728", lw=1.4, label=r"$Y_t = x+y-X_t$")
ax.plot(t[hit:], Y[hit:], color="#d62728", lw=1.4, ls=(0, (4, 3)))
ax.axhline(mid, color="gray", lw=1, ls=":")
ax.axvline(t[hit], color="black", lw=0.8, ls="--")
ax.text(t[hit] + 0.05, 0.92, r"$T_c$", fontsize=13, transform=ax.get_xaxis_transform())
ax.set_title("(a) Mirror coupling: reflect about the midpoint")
ax.set_xlabel(r"$t$")
ax.legend(loc="upper right", frameon=False)

# (b) Distance r_t = ||X_t - Y_t|| with zero drift under three couplings.
rng = np.random.default_rng(1)
r0, d = 2.0, 3
sync = np.full(n + 1, r0)

diff = np.zeros((n + 1, d))
diff[0, 0] = r0
diff[1:] = diff[0] + np.cumsum(rng.normal(0, np.sqrt(2 * dt), (n, d)), axis=0)
indep = np.linalg.norm(diff, axis=1)

refl = r0 + np.concatenate([[0], np.cumsum(2 * rng.normal(0, np.sqrt(dt), n))])
hit_r = np.argmax(refl <= 0) if np.any(refl <= 0) else n
refl[hit_r:] = 0.0

ax = axes[1]
ax.plot(t, sync, color="#2ca02c", lw=1.6, label="synchronous")
ax.plot(t, indep, color="#ff7f0e", lw=1.2, label=rf"independent ($d={d}$)")
ax.plot(t, refl, color="#d62728", lw=1.4, label="reflection")
ax.axhline(0, color="gray", lw=0.8, ls=":")
ax.axvline(t[hit_r], color="black", lw=0.8, ls="--")
ax.text(t[hit_r] + 0.05, 0.92, r"$T_c$", fontsize=13, transform=ax.get_xaxis_transform())
ax.set_title(r"(b) Distance $\|X_t-Y_t\|$ with zero drift")
ax.set_xlabel(r"$t$")
ax.set_ylim(-0.3, 8.6)
ax.legend(loc="upper left", frameon=False)

for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
plt.savefig("reflection_coupling_motivation.png", dpi=160, bbox_inches="tight", transparent=True)
