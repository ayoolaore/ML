"""
Interactive Fuzzy C-Means (FCM) demo — standalone matplotlib app.

Run:
    conda activate py_313_conda
    python fcm_interactive.py

Controls
    Sliders  : clusters c, fuzzifier m, data spread, random seed, iteration
    Radio    : dataset
    Play     : animate the algorithm iteration by iteration
    Click    : click anywhere on the left plot to probe the membership of that point
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, RadioButtons, Button
from sklearn.datasets import make_blobs, make_moons, load_iris
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

COLORS = np.array([
    [0.89, 0.10, 0.11],   # red
    [0.12, 0.47, 0.71],   # blue
    [0.20, 0.63, 0.17],   # green
    [1.00, 0.50, 0.00],   # orange
    [0.42, 0.24, 0.60],   # purple
    [0.65, 0.34, 0.16],   # brown
])


# ----------------------------------------------------------------------------
# Fuzzy C-Means
# ----------------------------------------------------------------------------
def memberships(X, V, m):
    """u_ij = 1 / sum_k (d_ij / d_ik)^(2/(m-1))"""
    D = np.linalg.norm(X[:, None, :] - V[None, :, :], axis=2)
    D = np.fmax(D, 1e-10)
    ratio = (D[:, :, None] / D[:, None, :]) ** (2.0 / (m - 1.0))
    return 1.0 / ratio.sum(axis=2), D


def fuzzy_c_means(X, c, m=2.0, max_iter=100, tol=1e-5, seed=0):
    """Returns a list of (centroids V, memberships U, objective J) per iteration."""
    rng = np.random.default_rng(seed)
    U = rng.random((X.shape[0], c))
    U /= U.sum(axis=1, keepdims=True)

    history = []
    for _ in range(max_iter):
        Um = U ** m
        V = (Um.T @ X) / Um.sum(axis=0)[:, None]          # centroid update
        U_new, D = memberships(X, V, m)                     # membership update
        J = np.sum((U_new ** m) * D ** 2)                   # objective
        history.append((V, U_new, J))
        if np.max(np.abs(U_new - U)) < tol:
            break
        U = U_new
    return history


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
DATASETS = ["Blobs", "Overlapping", "Moons", "Stretched", "Iris (PCA)"]


def make_data(name, spread, seed):
    if name == "Blobs":
        X, _ = make_blobs(400, centers=4, cluster_std=spread, random_state=seed)
    elif name == "Overlapping":
        X, _ = make_blobs(400, centers=[[0, 0], [3, 0], [1.5, 2.5]],
                          cluster_std=spread * 0.9, random_state=seed)
    elif name == "Moons":
        X, _ = make_moons(400, noise=0.05 + spread * 0.08, random_state=seed)
    elif name == "Stretched":
        X, _ = make_blobs(400, centers=3, cluster_std=spread, random_state=seed)
        X = X @ np.array([[0.6, -0.64], [-0.4, 0.85]])
    else:
        X = PCA(2).fit_transform(StandardScaler().fit_transform(load_iris().data))
    return StandardScaler().fit_transform(X)


# ----------------------------------------------------------------------------
# App
# ----------------------------------------------------------------------------
class FCMApp:
    def __init__(self):
        self.fig = plt.figure(figsize=(14, 8))
        self.fig.canvas.manager.set_window_title("Fuzzy C-Means — interactive demo")
        self.ax_main = self.fig.add_axes([0.05, 0.36, 0.42, 0.54])
        self.ax_unc = self.fig.add_axes([0.53, 0.36, 0.25, 0.54])
        self.ax_J = self.fig.add_axes([0.83, 0.64, 0.15, 0.26])
        self.ax_probe = self.fig.add_axes([0.83, 0.36, 0.15, 0.22])

        s = dict(color="lightsteelblue")
        self.s_c = Slider(self.fig.add_axes([0.10, 0.25, 0.30, 0.03]), "clusters c", 2, 6, valinit=4, valstep=1, **s)
        self.s_m = Slider(self.fig.add_axes([0.10, 0.20, 0.30, 0.03]), "fuzzifier m", 1.1, 4.0, valinit=2.0, valstep=0.1, **s)
        self.s_std = Slider(self.fig.add_axes([0.10, 0.15, 0.30, 0.03]), "spread", 0.3, 3.0, valinit=1.0, valstep=0.1, **s)
        self.s_seed = Slider(self.fig.add_axes([0.10, 0.10, 0.30, 0.03]), "seed", 0, 20, valinit=0, valstep=1, **s)
        self.s_it = Slider(self.fig.add_axes([0.10, 0.04, 0.30, 0.03]), "iteration", 0, 1, valinit=1, valstep=1, color="gold")
        self.radio = RadioButtons(self.fig.add_axes([0.50, 0.04, 0.14, 0.24]), DATASETS, active=0)
        self.b_play = Button(self.fig.add_axes([0.68, 0.18, 0.10, 0.06]), "▶ Play")
        self.b_reset = Button(self.fig.add_axes([0.68, 0.08, 0.10, 0.06]), "⟲ Iter 0")

        for w in (self.s_c, self.s_m, self.s_std, self.s_seed):
            w.on_changed(lambda _: self.recompute())
        self.radio.on_clicked(lambda _: self.recompute())
        self.s_it.on_changed(lambda _: self.draw())
        self.b_play.on_clicked(self.play)
        self.b_reset.on_clicked(lambda _: self.s_it.set_val(0))
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)

        self.timer = self.fig.canvas.new_timer(interval=250)
        self.timer.add_callback(self.step)
        self.probe = None
        self.recompute()

    # -- computation --------------------------------------------------------
    def recompute(self):
        self.X = make_data(self.radio.value_selected, self.s_std.val, int(self.s_seed.val))
        self.c, self.m = int(self.s_c.val), float(self.s_m.val)
        self.hist = fuzzy_c_means(self.X, self.c, self.m, seed=int(self.s_seed.val))
        n = len(self.hist) - 1
        self.s_it.valmax = max(n, 1)
        self.s_it.ax.set_xlim(0, max(n, 1))
        self.s_it.set_val(n)          # triggers draw()

    # -- drawing ------------------------------------------------------------
    def draw(self):
        it = int(min(self.s_it.val, len(self.hist) - 1))
        V, U, _ = self.hist[it]
        X, c, m = self.X, self.c, self.m
        cols = COLORS[:c]

        # Left: points coloured by blended membership
        ax = self.ax_main
        ax.clear()
        rgb = np.clip(U @ cols, 0, 1)
        ax.scatter(X[:, 0], X[:, 1], c=rgb, s=12 + 40 * U.max(1) ** 2, edgecolor="none", alpha=0.85)
        traj = np.array([h[0] for h in self.hist[: it + 1]])
        for k in range(c):
            ax.plot(traj[:, k, 0], traj[:, k, 1], "-", color=cols[k], lw=1, alpha=0.6)
        ax.scatter(V[:, 0], V[:, 1], c=cols, marker="X", s=260, edgecolor="k", linewidth=1.5, zorder=5)
        if self.probe is not None:
            ax.scatter(*self.probe, marker="*", s=350, c="yellow", edgecolor="k", zorder=6)
        ax.set_title(f"Colour = blend of memberships   (iteration {it}/{len(self.hist) - 1})")
        ax.set_aspect("equal", "datalim")

        # Middle: uncertainty map 1 - max_j u_j over a grid
        ax = self.ax_unc
        ax.clear()
        pad = 0.5
        gx, gy = np.meshgrid(np.linspace(X[:, 0].min() - pad, X[:, 0].max() + pad, 150),
                             np.linspace(X[:, 1].min() - pad, X[:, 1].max() + pad, 150))
        G = np.c_[gx.ravel(), gy.ravel()]
        UG, _ = memberships(G, V, m)
        unc = 1 - UG.max(1)
        ax.imshow(unc.reshape(gx.shape), origin="lower", cmap="magma",
                  extent=[gx.min(), gx.max(), gy.min(), gy.max()], vmin=0, vmax=1 - 1 / c, aspect="auto")
        ax.contour(gx, gy, UG.argmax(1).reshape(gx.shape), levels=np.arange(c) + 0.5, colors="w", linewidths=0.8)
        ax.scatter(X[:, 0], X[:, 1], s=3, c="k", alpha=0.4)
        ax.scatter(V[:, 0], V[:, 1], c=cols, marker="X", s=160, edgecolor="w")
        ax.set_title("Uncertainty (bright = ambiguous)")

        # Right top: objective
        ax = self.ax_J
        ax.clear()
        Js = [h[2] for h in self.hist]
        ax.plot(Js, color="gray")
        ax.plot(it, Js[it], "o", color="crimson")
        ax.set_title("Objective $J_m$", fontsize=10)
        ax.set_xlabel("iteration", fontsize=8)
        ax.tick_params(labelsize=7)

        # Right bottom: probe memberships
        ax = self.ax_probe
        ax.clear()
        if self.probe is not None:
            up, _ = memberships(np.array([self.probe]), V, m)
            ax.bar(range(c), up[0], color=cols)
            for k, v in enumerate(up[0]):
                ax.text(k, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
            ax.set_ylim(0, 1.1)
            ax.set_title("Membership of ★", fontsize=10)
        else:
            ax.text(0.5, 0.5, "Click on the\nleft plot to\nprobe a point", ha="center", va="center")
            ax.set_xticks([]); ax.set_yticks([])
        ax.tick_params(labelsize=7)

        fpc = np.mean(np.sum(U ** 2, axis=1))
        self.fig.suptitle(f"Fuzzy C-Means   c={c}   m={m:.1f}   "
                          f"Fuzzy Partition Coefficient = {fpc:.3f}  (1 = crisp, 1/c = totally fuzzy)",
                          fontsize=12)
        self.fig.canvas.draw_idle()

    # -- interaction --------------------------------------------------------
    def on_click(self, event):
        if event.inaxes is self.ax_main and event.xdata is not None:
            self.probe = (event.xdata, event.ydata)
            self.draw()

    def play(self, _):
        self.s_it.set_val(0)
        self.timer.start()

    def step(self):
        nxt = int(self.s_it.val) + 1
        if nxt > len(self.hist) - 1:
            self.timer.stop()
            return
        self.s_it.set_val(nxt)


if __name__ == "__main__":
    app = FCMApp()
    plt.show()
