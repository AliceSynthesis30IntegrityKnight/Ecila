"""
ECILA, continuous: no level ladder anywhere.

A gear's state is one real number z, its signed log speed:
    speed = sign(z) * W_MIN * exp(max(|z| - C, 0))          W_MIN <= |speed| <= W_MAX
(|z| < C is a gear at minimum speed on its way through a reversal; a gear always turns.)

Torque on the mesh between gears i and j:   log(w_j / (r_ij w_i))
with r_ij the ratio that mesh has in a stored pattern. Each tick a gear moves z towards what
its neighbours ask for, in proportion to how far it turned (its Hz), so there is no budget,
no threshold and no rounding. Stored patterns are real-valued speeds too.
"""
import time
import numpy as np

try:
    import cupy as cp
    cp.zeros(1)
    xp, ON_GPU = cp, True
except Exception:
    xp, ON_GPU = np, False

W_MIN, W_MAX = 1.0, 6.0
C = 0.5 * float(np.log(2.0))                 # half-width of the reversal zone, in log units
Z_MAX = C + float(np.log(W_MAX / W_MIN))


def speed_of(z):
    s = xp.where(z >= 0, 1.0, -1.0).astype(xp.float32)
    return s * W_MIN * xp.exp(xp.clip(xp.abs(z) - C, 0, None))


def z_of(w):
    """Signed speed -> z. Below W_MIN it runs straight through zero (the reversal zone)."""
    a = xp.clip(xp.abs(w), 0, W_MAX)
    mag = xp.where(a >= W_MIN, C + xp.log(xp.maximum(a, W_MIN) / W_MIN), C * a / W_MIN)
    return (xp.sign(w) * mag).astype(xp.float32)


class Ecila:
    def __init__(self, layers=4, gears_per_layer=300, bridge_cogs=90, ratio=1,
                 closed_loop=True, gain=0.5, dead_band=0.0, vote_power=2.0, seed=0):
        if closed_loop and layers < 3:
            raise ValueError("a closed loop needs at least 3 layers")
        self.rng = np.random.default_rng(seed)
        self.L, self.n, self.B = layers, gears_per_layer, bridge_cogs
        self.J = layers if closed_loop else layers - 1
        self.closed = closed_loop
        self.gain, self.dead_band, self.vote_power = gain, dead_band, vote_power
        self.N = self.L * self.n + self.J * self.B

        lay, ja = np.arange(self.L), np.arange(self.J)
        jb = (ja + 1) % self.L
        self.join_b = xp.asarray(jb)
        gearing = float(ratio) ** (-lay.astype(np.float64))
        self.gearing_g = xp.asarray(gearing.astype(np.float32))[:, None]
        self.gearing_b = xp.asarray(np.sqrt(gearing[ja] * gearing[jb]).astype(np.float32))[:, None]

        # how many other gears each gear touches
        og, ob = self._touch_sum(xp.ones((self.L, self.n), xp.float32), xp.ones((self.J, self.B), xp.float32))
        self.count_g, self.count_b = og - 1, ob - 1
        self.patterns = []                    # stored patterns: real signed speeds (gears, bridges)
        self.reset()

    def random_pattern(self):
        """Random real speeds, 1..6 either way."""
        def draw(shape):
            return (self.rng.uniform(W_MIN, W_MAX, shape) * self.rng.choice([-1.0, 1.0], shape)).astype(np.float32)
        return xp.asarray(draw((self.L, self.n))), xp.asarray(draw((self.J, self.B)))

    def _touch_sum(self, yg, yb):
        """Per gear: the sum of y over every gear it touches, itself included."""
        Sb = yb.sum(axis=1)
        G = yg.sum(axis=1)
        G[:self.J] += Sb
        if self.closed:
            G += xp.roll(Sb, 1)
        else:
            G[1:] += Sb
        out_g = xp.broadcast_to(G[:, None], yg.shape)
        out_b = xp.broadcast_to((G[:self.J] + G[self.join_b] - Sb)[:, None], yb.shape)
        return out_g, out_b

    def store(self, pattern):
        self.patterns.append((pattern[0].astype(xp.float32), pattern[1].astype(xp.float32)))

    def _mesh(self, xg, xb, k):
        vg, vb = self.patterns[k]
        ug, ub = xp.log(xp.abs(xg) / xp.abs(vg)), xp.log(xp.abs(xb) / xp.abs(vb))
        Ug, Ub = self._touch_sum(ug, ub)
        qg, qb = vg * xg, vb * xb                       # direction vote, weighted by speed
        Qg, Qb = self._touch_sum(qg, qb)
        Ag, Ab = self._touch_sum(xp.abs(qg), xp.abs(qb))
        ubar = ((Ug - ug) / self.count_g, (Ub - ub) / self.count_b)
        vote = ((Qg - qg) / (Ag - xp.abs(qg) + 1e-9), (Qb - qb) / (Ab - xp.abs(qb) + 1e-9))
        return (ug, ub), ubar, vote

    def log_torque(self, state, k=0):
        """Mean over a gear's meshes of log(w_j / (r_ij w_i)) for pattern k. Zero = no slip."""
        (ug, ub), (Ug, Ub), _ = self._mesh(speed_of(state[0]), speed_of(state[1]), k)
        return Ug - ug, Ub - ub

    def pull(self, state):
        """The signed speed the neighbours ask of each gear."""
        xg, xb = speed_of(state[0]), speed_of(state[1])
        fg = fb = 0
        for k, (vg, vb) in enumerate(self.patterns):
            _, (Ug, Ub), (Qg, Qb) = self._mesh(xg, xb, k)
            fg = fg + xp.sign(Qg) * xp.abs(Qg) ** self.vote_power * vg * xp.exp(Ug)
            fb = fb + xp.sign(Qb) * xp.abs(Qb) ** self.vote_power * vb * xp.exp(Ub)
        return fg, fb

    def hz(self, state):
        return (xp.abs(speed_of(state[0])) / W_MAX * self.gearing_g,
                xp.abs(speed_of(state[1])) / W_MAX * self.gearing_b)

    def _step(self, z, pull, turned):
        gap = z_of(pull) - z
        if self.dead_band:
            gap = xp.sign(gap) * xp.maximum(xp.abs(gap) - self.dead_band, 0)
        return xp.clip(z + self.gain * turned * gap, -Z_MAX, Z_MAX)

    def run(self, state, ticks, hold_layers=None, hold_to=None):
        g, b = state[0].astype(xp.float32).copy(), state[1].astype(xp.float32).copy()
        for _ in range(ticks):
            fg, fb = self.pull((g, b))
            tg, tb = self.hz((g, b))
            self.turns_g += tg * xp.sign(g)
            self.turns_b += tb * xp.sign(b)
            g, b = self._step(g, fg, tg), self._step(b, fb, tb)
            if hold_layers is not None:
                g[hold_layers] = hold_to[0][hold_layers]
        return g, b

    def reset(self):
        self.turns_g = xp.zeros((self.L, self.n), dtype=xp.float32)
        self.turns_b = xp.zeros((self.J, self.B), dtype=xp.float32)

    # ---- states and reading them -------------------------------------------
    def state_of(self, pattern):
        return z_of(pattern[0]), z_of(pattern[1])

    def random_state(self):
        return self.state_of(self.random_pattern())

    def direction_match(self, state, pattern):
        return _to_numpy((xp.sign(speed_of(state[0])) == xp.sign(pattern[0])).mean(axis=1))

    def speed_error(self, state, pattern):
        """Per layer: median of |speed / stored speed - 1| (size only, direction ignored)."""
        return _to_numpy(xp.median(xp.abs(xp.abs(speed_of(state[0])) / xp.abs(pattern[0]) - 1), axis=1))


def _to_numpy(a):
    return cp.asnumpy(a) if ON_GPU else np.asarray(a)


def show(label, values, fmt="%.2f"):
    print("  %-34s %s" % (label, "  ".join(fmt % x for x in values)))


def demo(ratio, n_patterns, ticks):
    print("\n=== gear ratio %d between layers, %d stored pattern(s) ===" % (ratio, n_patterns))
    net = Ecila(ratio=ratio, seed=1)
    for _ in range(n_patterns):
        net.store(net.random_pattern())
    target = net.patterns[0]
    state = net.random_state()
    held = net.state_of(target)
    state[0][0] = held[0][0]
    print("  per layer (layers 1 2 3 4)")
    show("start, turning right way:", net.direction_match(state, target))
    state = net.run(state, ticks, hold_layers=[0], hold_to=held)
    show("input held, right way:", net.direction_match(state, target))
    show("input held, median speed error:", net.speed_error(state, target), "%.3f")
    state = net.run(state, ticks)
    show("input let go, right way:", net.direction_match(state, target))
    show("input let go, median speed error:", net.speed_error(state, target), "%.3f")


def benchmark(layers, gears_per_layer, n_patterns, ticks=5):
    net = Ecila(layers=layers, gears_per_layer=gears_per_layer, bridge_cogs=int(0.3 * gears_per_layer), seed=2)
    for _ in range(n_patterns):
        net.store(net.random_pattern())
    state = net.random_state()
    net.run(state, 1)
    t0 = time.perf_counter()
    net.run(state, ticks)
    if ON_GPU:
        cp.cuda.Stream.null.synchronize()
    dt = (time.perf_counter() - t0) / ticks
    print("  %9d gears (%d layers of %d), %d patterns: %.3f s per tick, %.0f million gear-updates per second"
          % (net.N, layers, gears_per_layer, n_patterns, dt, net.N / dt / 1e6))


if __name__ == "__main__":
    print("ECILA continuous demo, running on the %s" % ("GPU (CuPy)" if ON_GPU else "CPU (numpy)"))
    demo(ratio=1, n_patterns=1, ticks=1500)
    demo(ratio=1, n_patterns=8, ticks=1500)
    demo(ratio=2, n_patterns=1, ticks=6000)
    print("\n=== how fast it turns ===")
    benchmark(layers=1000, gears_per_layer=300, n_patterns=5)
    benchmark(layers=1000, gears_per_layer=3000, n_patterns=5)
