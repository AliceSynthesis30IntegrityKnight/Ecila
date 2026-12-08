import time
import numpy as np

try:                                   # use the GPU if CuPy and a GPU are there
    import cupy as cp
    cp.zeros(1)
    xp, ON_GPU = cp, True
except Exception:
    xp, ON_GPU = np, False

# The 12 signed speed levels a gear can sit at (no zero: a gear always turns).
LEVELS_NP = np.array([-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6], dtype=np.float32)
LEVELS = xp.asarray(LEVELS_NP)
TOP = len(LEVELS_NP) - 1


class Ecila:
    def __init__(self, layers=4, gears_per_layer=300, bridge_cogs=90, ratio=1,
                 closed_loop=True, threshold=2.0, dead_band=0.5,
                 softness=0.4, live_gate=True, seed=0):
        if closed_loop and layers < 3:
            raise ValueError("a closed loop needs at least 3 layers")
        self.rng = np.random.default_rng(seed)
        self.L, self.n, self.B = layers, gears_per_layer, bridge_cogs
        self.J = layers if closed_loop else layers - 1          # number of joins
        self.closed, self.live_gate = closed_loop, live_gate
        self.threshold, self.dead_band = threshold, dead_band
        self.N = self.L * self.n + self.J * self.B

        # Legality between the 6 speeds.
        s = np.arange(1, 7, dtype=np.float32)
        slip = np.abs(s[:, None] - s[None, :]) / np.maximum(s[:, None], s[None, :])
        K = (slip == 0).astype(np.float32) if softness == 0 else np.exp(-slip / softness)
        self.K = xp.asarray(K.astype(np.float32))
        # legality at the stored speeds * legality at the current speeds:
        # a 36 x 36 table indexed by (stored speed * 6 + current speed)
        self.KK = xp.asarray(np.kron(K, K).astype(np.float32))

        # Gear ratio = Hz. A bridge cog runs at the rate of the faster of its two layers.
        lay = np.arange(self.L)
        join_a = np.arange(self.J)
        self.join_b = xp.asarray((join_a + 1) % self.L)         # the join's second layer
        self.row_g = xp.asarray(lay)[:, None]
        self.row_b = xp.asarray(join_a)[:, None]
        self.period_g = xp.asarray((ratio ** lay).astype(np.int64))[:, None]
        self.period_b = xp.asarray((ratio ** np.minimum(join_a, (join_a + 1) % self.L)).astype(np.int64))[:, None]

        self.patterns = []          # stored patterns: (gears, bridges) level indices, int8
        self.scale = []             # only used with live_gate=False
        self.reset()

    # ---- patterns ---------------------------------------------------------
    def random_pattern(self):
        g = self.rng.integers(0, TOP + 1, (self.L, self.n), dtype=np.int8)
        b = self.rng.integers(0, TOP + 1, (self.J, self.B), dtype=np.int8)
        return xp.asarray(g), xp.asarray(b)

    # ---- the trick that replaces the wire table ---------------------------
    def _neighbour_sum(self, yg, yb, kg, kb, table):
        """
        For every gear i: the sum over all gears j it shares a layer with
        (itself included) of table[class of i, class of j] * y_j.
        yg, yb : a value per gear / bridge cog
        kg, kb : each one's class (an index into `table`)
        """
        nc = table.shape[0]
        # totals of y per layer and per class
        Sg = xp.bincount((self.row_g * nc + kg).ravel(), weights=yg.ravel(),
                         minlength=self.L * nc).reshape(self.L, nc).astype(xp.float32)
        Sb = xp.bincount((self.row_b * nc + kb).ravel(), weights=yb.ravel(),
                         minlength=self.J * nc).reshape(self.J, nc).astype(xp.float32)
        G = Sg.copy()                       # everything sitting in each layer
        G[:self.J] += Sb                    # join j sits in layer j ...
        if self.closed:
            G += xp.roll(Sb, 1, axis=0)     # ... and in layer j+1 (wrapping round)
        else:
            G[1:] += Sb
        out_g = xp.take_along_axis(G @ table, kg, axis=1)
        # a bridge cog touches both its layers; its own join would be counted twice
        both = G[:self.J] + G[self.join_b] - Sb
        out_b = xp.take_along_axis(both @ table, kb, axis=1)
        return out_g, out_b

    @staticmethod
    def _speed_class(v):
        return (xp.abs(v) - 1).astype(xp.int64)        # 0..5

    # ---- rule 3: Hebbian wiring (implicit) --------------------------------
    def store(self, pattern):
        pg, pb = pattern
        self.patterns.append((pg.astype(xp.int8), pb.astype(xp.int8)))
        if not self.live_gate:
            # fixed wires: scale so a gear's own wires add up to its own stored speed
            vg, vb = LEVELS[pg], LEVELS[pb]
            cg, cb = self._speed_class(vg), self._speed_class(vb)
            rg, rb = self._neighbour_sum(vg * vg, vb * vb, cg, cb, self.K)
            rg, rb = rg - vg * vg, rb - vb * vb         # a gear is not wired to itself
            rg[rg == 0] = 1
            rb[rb == 0] = 1
            self.scale.append(((vg / rg).astype(xp.float32), (vb / rb).astype(xp.float32)))

    # ---- rules 2 and 4: what the live neighbours ask for ------------------
    def pull(self, state):
        xg, xb = LEVELS[state[0]], LEVELS[state[1]]
        ag, ab = self._speed_class(xg), self._speed_class(xb)       # current speeds
        fg, fb = xp.zeros_like(xg), xp.zeros_like(xb)
        for m, (pg, pb) in enumerate(self.patterns):
            vg, vb = LEVELS[pg], LEVELS[pb]
            cg, cb = self._speed_class(vg), self._speed_class(vb)   # stored speeds
            yg, yb = vg * xg, vb * xb           # > 0 where a gear turns as stored
            if self.live_gate:
                kg, kb = cg * 6 + ag, cb * 6 + ab
                ng, nb = self._neighbour_sum(yg, yb, kg, kb, self.KK)
                dg, db = self._neighbour_sum(xp.abs(yg), xp.abs(yb), kg, kb, self.KK)
                # agreement of the live neighbours with this pattern, -1..+1
                # (the gear's own term is taken out of both sums)
                fg += vg * (ng - yg) / xp.maximum(dg - xp.abs(yg), 1e-6)
                fb += vb * (nb - yb) / xp.maximum(db - xp.abs(yb), 1e-6)
            else:
                ng, nb = self._neighbour_sum(yg, yb, cg, cb, self.K)
                fg += self.scale[m][0] * (ng - yg)
                fb += self.scale[m][1] * (nb - yb)
        return fg, fb

    def _step(self, level, pull, budget, active):
        gap = pull - LEVELS[level]
        push = xp.sign(gap) * xp.maximum(xp.abs(gap) - self.dead_band, 0)
        budget += push * active                                   # accumulate, signed
        up = active & (budget >= self.threshold)
        down = active & (budget <= -self.threshold)
        budget[up | down] = 0
        return xp.clip(level + up.astype(xp.int8) - down.astype(xp.int8), 0, TOP).astype(xp.int8)

    def run(self, state, ticks, hold_layers=None, hold_to=None):
        """
        Turn the machine for `ticks` ticks and return the new state.
        hold_layers : list of layers whose gears are forced to stay at `hold_to` (the input)
        """
        g, b = state[0].astype(xp.int8), state[1].astype(xp.int8)
        for t in range(ticks):
            fg, fb = self.pull((g, b))
            g = self._step(g, fg, self.budget_g, (t % self.period_g) == 0)
            b = self._step(b, fb, self.budget_b, (t % self.period_b) == 0)
            if hold_layers is not None:
                g[hold_layers] = hold_to[0][hold_layers]
        return g, b

    def reset(self):
        self.budget_g = xp.zeros((self.L, self.n), dtype=xp.float32)
        self.budget_b = xp.zeros((self.J, self.B), dtype=xp.float32)

    # ---- reading the result -----------------------------------------------
    def direction_match(self, state, pattern):
        """Per layer: share of gears turning the same way as in `pattern`."""
        same = xp.sign(LEVELS[state[0]]) == xp.sign(LEVELS[pattern[0]])
        return _to_numpy(same.mean(axis=1))

    def speed_match(self, state, pattern):
        """Per layer: share of gears at exactly the stored speed level."""
        return _to_numpy((state[0] == pattern[0]).mean(axis=1))

    def meshed_now(self, state):
        """Average legality, at the current speeds, between gears of the same layer."""
        a = self._speed_class(LEVELS[state[0]])
        counts = xp.stack([(a == c).sum(axis=1) for c in range(6)], axis=1).astype(xp.float32)
        pairs = ((counts @ self.K) * counts).sum(axis=1) - self.n       # leave out self-pairs
        return float(pairs.sum() / (self.L * self.n * (self.n - 1)))


def _to_numpy(a):
    return cp.asnumpy(a) if ON_GPU else np.asarray(a)


def show(label, values):
    print("  %-28s %s" % (label, "  ".join("%.2f" % x for x in values)))


def demo(n_patterns, ticks=300, ratio=1, live_gate=True):
    kind = "LIVE MESHING" if live_gate else "fixed wires (as ECILA 3)"
    print("\n=== %s, gear ratio %d, %d stored pattern(s) ===" % (kind, ratio, n_patterns))
    net = Ecila(layers=4, gears_per_layer=300, bridge_cogs=90, ratio=ratio,
                live_gate=live_gate, seed=1)
    for _ in range(n_patterns):
        net.store(net.random_pattern())
    target = net.patterns[0]

    # Input: layer 1 is held at the stored pattern. Everything else starts random.
    state = net.random_pattern()
    state[0][0] = target[0][0]
    print("  share of gears per layer (layers 1 2 3 4)")
    show("start, turning right way:", net.direction_match(state, target))

    state = net.run(state, ticks, hold_layers=[0], hold_to=target)
    show("input held, right way:", net.direction_match(state, target))
    show("input held, exact speed:", net.speed_match(state, target))

    state = net.run(state, ticks)                  # let go of the input
    show("input let go, right way:", net.direction_match(state, target))
    show("input let go, exact speed:", net.speed_match(state, target))
    print("  average legality between same-layer gears at the end: %.2f" % net.meshed_now(state))


def benchmark(layers, gears_per_layer, n_patterns, ticks=5):
    net = Ecila(layers=layers, gears_per_layer=gears_per_layer,
                bridge_cogs=int(0.3 * gears_per_layer), seed=2)
    for _ in range(n_patterns):
        net.store(net.random_pattern())
    state = net.random_pattern()
    net.run(state, 1)                              # warm up
    t0 = time.perf_counter()
    state = net.run(state, ticks)
    if ON_GPU:
        cp.cuda.Stream.null.synchronize()
    dt = (time.perf_counter() - t0) / ticks
    print("  %9d gears (%d layers of %d), %d patterns: %.3f s per tick, %.1f million gear-updates per second"
          % (net.N, layers, gears_per_layer, n_patterns, dt, net.N / dt / 1e6))


if __name__ == "__main__":
    print("ECILA 4 demo, running on the %s" % ("GPU (CuPy)" if ON_GPU else "CPU (numpy)"))
    demo(n_patterns=1)
    demo(n_patterns=1, live_gate=False)            # the same task with fixed wires
    demo(n_patterns=3)
    demo(n_patterns=3, live_gate=False)
    demo(n_patterns=8)
    demo(n_patterns=1, ticks=2400, ratio=2)
    print("\n=== how fast it turns ===")
    benchmark(layers=1000, gears_per_layer=300, n_patterns=5)
    benchmark(layers=1000, gears_per_layer=3000, n_patterns=5)
    # On a 16 GB GPU, try e.g. benchmark(layers=10000, gears_per_layer=3000, n_patterns=5)
