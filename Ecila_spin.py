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
TOP_SPEED = float(np.abs(LEVELS_NP).max())


class Ecila:
    """
    spin=True  : every gear really turns. Its rate in Hz is
                     |its speed| / top speed  *  the gearing of its layer (1 / ratio**layer)
                 and it integrates its neighbours' pull in proportion to how far it turned
                 this tick. Nothing is scheduled: a fast gear in a fast layer listens often,
                 a slow gear in a geared-down layer listens rarely, and everything in between.
                 A bridge cog meshes with two layers, so its gearing is the geometric mean
                 of theirs (the ratio between the two, split evenly).
    torque=True: the pull is a torque, and it is geared: what crosses a mesh from a faster
                 stage to a slower one is multiplied by their ratio (and divided going back).
                 torque=False leaves the pull blind to the gearing, as before.
    spin=False : the old behaviour, a layer updates all at once every ratio**layer ticks.
    """

    def __init__(self, layers=4, gears_per_layer=300, bridge_cogs=90, ratio=1,
                 closed_loop=True, threshold=2.0, dead_band=0.5,
                 softness=0.15, seed=0, spin=True, torque=True):
        if closed_loop and layers < 3:
            raise ValueError("a closed loop needs at least 3 layers")
        self.rng = np.random.default_rng(seed)
        self.L, self.n, self.B = layers, gears_per_layer, bridge_cogs
        self.J = layers if closed_loop else layers - 1          # number of joins
        self.closed = closed_loop
        self.spin = spin
        self.torque = torque        # True: a mesh between two gearings trades speed for torque
        self.threshold, self.dead_band = threshold, dead_band
        self.N = self.L * self.n + self.J * self.B

        # Legality between the 6 speeds (rule 2, speed only).
        s = np.arange(1, 7, dtype=np.float32)
        slip = np.abs(s[:, None] - s[None, :]) / np.maximum(s[:, None], s[None, :])
        K = (slip == 0).astype(np.float32) if softness == 0 else np.exp(-slip / softness)
        self.K = xp.asarray(K.astype(np.float32))

        lay = np.arange(self.L)
        join_a = np.arange(self.J)
        join_b = (join_a + 1) % self.L                          # the join's second layer
        self.join_b = xp.asarray(join_b)

        # Gear ratio = Hz. Gearing of each layer, and of each join (from the two layers it meshes).
        gearing = float(ratio) ** (-lay.astype(np.float64))
        self.gearing_g = xp.asarray(gearing.astype(np.float32))[:, None]
        self.gearing_b = xp.asarray(np.sqrt(gearing[join_a] * gearing[join_b]).astype(np.float32))[:, None]

        # Old fixed schedule (spin=False only).
        self.period_g = xp.asarray((ratio ** lay).astype(np.int64))[:, None]
        self.period_b = xp.asarray((ratio ** np.minimum(join_a, join_b)).astype(np.int64))[:, None]

        self.patterns = []          # stored patterns: (gears, bridges) level indices, int8
        self.scale = []             # per pattern: stored speed / total wire weight, per gear
        self.reset()

    # ---- patterns ---------------------------------------------------------
    def random_pattern(self):
        g = self.rng.integers(0, TOP + 1, (self.L, self.n), dtype=np.int8)
        b = self.rng.integers(0, TOP + 1, (self.J, self.B), dtype=np.int8)
        return xp.asarray(g), xp.asarray(b)

    # ---- the trick that replaces the wire table ---------------------------
    def _neighbour_sum(self, yg, yb, cg, cb):
        """
        For every gear i: the sum over all gears j it shares a layer with
        (itself included) of legality(stored speed of i, stored speed of j) * y_j.
        yg, yb : a value per gear / bridge cog
        cg, cb : each one's stored speed class 0..5 in the pattern in question
        """
        Sg = xp.stack([(yg * (cg == c)).sum(axis=1) for c in range(6)], axis=1)   # (layers, 6)
        Sb = xp.stack([(yb * (cb == c)).sum(axis=1) for c in range(6)], axis=1)   # (joins, 6)
        G = Sg.copy()                       # everything sitting in each layer
        G[:self.J] += Sb                    # join j sits in layer j ...
        if self.closed:
            G += xp.roll(Sb, 1, axis=0)     # ... and in layer j+1 (wrapping round)
        else:
            G[1:] += Sb
        out_g = xp.take_along_axis(G @ self.K, cg, axis=1)
        # a bridge cog touches both its layers; its own join would be counted twice
        both = G[:self.J] + G[self.join_b] - Sb
        out_b = xp.take_along_axis(both @ self.K, cb, axis=1)
        return out_g, out_b

    # ---- rule 3: Hebbian wiring (implicit) --------------------------------
    def store(self, pattern):
        pg, pb = pattern
        vg, vb = LEVELS[pg], LEVELS[pb]
        cg, cb = (xp.abs(vg) - 1).astype(xp.int64), (xp.abs(vb) - 1).astype(xp.int64)
        rg, rb = self._neighbour_sum(vg * vg, vb * vb, cg, cb)
        rg, rb = rg - vg * vg, rb - vb * vb             # a gear is not wired to itself
        rg[rg == 0] = 1
        rb[rb == 0] = 1
        # scaled so a gear's own wires add up to its own stored speed
        self.patterns.append((pg.astype(xp.int8), pb.astype(xp.int8)))
        self.scale.append(((vg / rg).astype(xp.float32), (vb / rb).astype(xp.float32)))

    # ---- rule 4: what the neighbours ask for ------------------------------
    def pull(self, state):
        xg, xb = LEVELS[state[0]], LEVELS[state[1]]
        fg, fb = xp.zeros_like(xg), xp.zeros_like(xb)
        for (pg, pb), (sg, sb) in zip(self.patterns, self.scale):
            vg, vb = LEVELS[pg], LEVELS[pb]
            cg, cb = (xp.abs(vg) - 1).astype(xp.int64), (xp.abs(vb) - 1).astype(xp.int64)
            yg, yb = vg * xg, vb * xb
            if self.torque:
                # The object is torque. What gear j delivers to gear i is multiplied by
                # gearing_j / gearing_i: stepping down to a slower stage multiplies the torque
                # by the ratio, stepping up divides it, so torque x Hz is what crosses a mesh.
                # Gears in the same layer share a gearing, so nothing changes between them.
                ng, nb = self._neighbour_sum(yg * self.gearing_g, yb * self.gearing_b, cg, cb)
                ng, nb = ng / self.gearing_g, nb / self.gearing_b
            else:
                ng, nb = self._neighbour_sum(yg, yb, cg, cb)
            fg += sg * (ng - yg)                        # minus the gear's own term
            fb += sb * (nb - yb)
        return fg, fb

    # ---- turn = Hz --------------------------------------------------------
    def hz(self, state):
        """How far each gear / bridge cog turns in one tick (0..1], from its speed and its gearing."""
        return (xp.abs(LEVELS[state[0]]) / TOP_SPEED * self.gearing_g,
                xp.abs(LEVELS[state[1]]) / TOP_SPEED * self.gearing_b)

    def _step(self, level, pull, budget, turned):
        """`turned` is how much of a turn each gear made this tick (or a 0/1 mask in the old mode)."""
        gap = pull - LEVELS[level]
        push = xp.sign(gap) * xp.maximum(xp.abs(gap) - self.dead_band, 0)
        budget += push * turned                                   # integrate, signed, in proportion to the turn
        on = turned > 0
        up = on & (budget >= self.threshold)
        down = on & (budget <= -self.threshold)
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
            if self.spin:
                tg, tb = self.hz((g, b))
                self.turns_g += tg * xp.sign(LEVELS[g])           # signed angle, in turns
                self.turns_b += tb * xp.sign(LEVELS[b])
            else:
                tg, tb = (t % self.period_g) == 0, (t % self.period_b) == 0
            g = self._step(g, fg, self.budget_g, tg)
            b = self._step(b, fb, self.budget_b, tb)
            if hold_layers is not None:
                g[hold_layers] = hold_to[0][hold_layers]
        return g, b

    def reset(self):
        self.budget_g = xp.zeros((self.L, self.n), dtype=xp.float32)
        self.budget_b = xp.zeros((self.J, self.B), dtype=xp.float32)
        self.turns_g = xp.zeros((self.L, self.n), dtype=xp.float32)
        self.turns_b = xp.zeros((self.J, self.B), dtype=xp.float32)

    # ---- reading the result -----------------------------------------------
    def direction_match(self, state, pattern):
        """Per layer: share of gears turning the same way as in `pattern`."""
        same = xp.sign(LEVELS[state[0]]) == xp.sign(LEVELS[pattern[0]])
        return _to_numpy(same.mean(axis=1))

    def speed_match(self, state, pattern):
        """Per layer: share of gears at exactly the stored speed level."""
        return _to_numpy((state[0] == pattern[0]).mean(axis=1))


def _to_numpy(a):
    return cp.asnumpy(a) if ON_GPU else np.asarray(a)


def show(label, values):
    print("  %-28s %s" % (label, "  ".join("%.2f" % x for x in values)))


def demo(ratio, n_patterns, ticks, spin=True):
    print("\n=== gear ratio %d between layers, %d stored pattern(s), %s ==="
          % (ratio, n_patterns, "spinning" if spin else "fixed schedule"))
    net = Ecila(layers=4, gears_per_layer=300, bridge_cogs=90, ratio=ratio, seed=1, spin=spin)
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
    print("  %9d gears (%d layers of %d), %d patterns: %.3f s per tick, %.0f million gear-updates per second"
          % (net.N, layers, gears_per_layer, n_patterns, dt, net.N / dt / 1e6))


if __name__ == "__main__":
    print("ECILA 3 (spinning) demo, running on the %s" % ("GPU (CuPy)" if ON_GPU else "CPU (numpy)"))
    demo(ratio=1, n_patterns=1, ticks=1200)
    demo(ratio=1, n_patterns=8, ticks=1200)
    demo(ratio=2, n_patterns=1, ticks=4800)
    print("\n=== how fast it turns ===")
    benchmark(layers=1000, gears_per_layer=300, n_patterns=5)
    benchmark(layers=1000, gears_per_layer=3000, n_patterns=5)
