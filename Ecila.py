import numpy as np

# The 12 signed speed levels a gear can sit at (no zero: a gear always turns).
LEVELS = np.array([-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6], dtype=np.float32)
SIZES = np.array([1, 2, 3, 4, 6], dtype=np.float32)


def _slip(a):
    """Pairwise mismatch of a positive quantity, as a fraction of the larger one."""
    return np.abs(a[:, None] - a[None, :]) / np.maximum(a[:, None], a[None, :])


class Ecila:
    def __init__(self, layers=4, gears_per_layer=300, bridge_cogs=90, ratio=1,
                 closed_loop=True, threshold=2.0, dead_band=0.5,
                 softness=0.15, live_gate=False, seed=0):
        self.rng = np.random.default_rng(seed)
        self.L, self.n, self.B = layers, gears_per_layer, bridge_cogs
        self.threshold, self.dead_band = threshold, dead_band
        self.softness, self.live_gate = softness, live_gate

        joins = layers if closed_loop else layers - 1
        self.N = layers * gears_per_layer + joins * bridge_cogs

        # member[i, l] = 1 if gear i sits in layer l. Bridge cogs sit in two layers.
        member = np.zeros((self.N, layers), dtype=np.float32)
        for l in range(layers):
            member[l * gears_per_layer:(l + 1) * gears_per_layer, l] = 1
        for j in range(joins):
            s = layers * gears_per_layer + j * bridge_cogs
            member[s:s + bridge_cogs, j] = 1
            member[s:s + bridge_cogs, (j + 1) % layers] = 1
        self.member = member
        self.same_layer = (member @ member.T) > 0      # pairs allowed to touch

        # Gear ratio = Hz: a gear updates once every `period` ticks.
        # A bridge cog runs at the rate of the faster of its two layers.
        first_layer = member.argmax(axis=1)
        self.period = (ratio ** first_layer).astype(int)

        self.size = self.rng.choice(SIZES, self.N)
        self.W = np.zeros((self.N, self.N), dtype=np.float32)   # the wires
        self.patterns = []
        self.reset()

    # ---- patterns ---------------------------------------------------------
    def random_pattern(self):
        """A pattern is one speed level (index 0..11 into LEVELS) per gear."""
        return self.rng.integers(0, len(LEVELS), self.N)

    def layer_slice(self, l):
        return slice(l * self.n, (l + 1) * self.n)

    # ---- rule 2: continuous legality --------------------------------------
    def legality(self, pattern):
        """
        How well each pair can connect when the gears sit at `pattern`:
        1 = perfect mesh, fading towards 0 as the pair slips. 0 across layers.
        """
        speed = np.abs(LEVELS[pattern])
        rim = speed * self.size
        slip = np.minimum(_slip(rim), _slip(speed))
        if self.softness == 0:
            leg = (slip == 0).astype(np.float32)          # the old yes/no rule
        else:
            leg = np.exp(-slip / self.softness).astype(np.float32)
        leg *= self.same_layer
        np.fill_diagonal(leg, 0)
        return leg

    # ---- rule 3: Hebbian wiring, weighted by legality ---------------------
    def store(self, pattern):
        """Wire every pair with (legality * product of its stored signed speeds)."""
        v = LEVELS[pattern]
        leg = self.legality(pattern)
        # Scale so a gear's own wires add up to its own stored speed. With the
        # live gate on, each wire is multiplied by legality once more at recall.
        gate = leg if self.live_gate else 1.0
        row = (leg * gate * (v * v)[None, :]).sum(axis=1)
        row[row == 0] = 1
        self.W += (leg * v[None, :]) * (v / row)[:, None]
        self.patterns.append(pattern.copy())

    # ---- rule 4 and 6: signed accumulated budget, layer rates -------------
    def pull(self, state):
        """What each gear's neighbours ask its signed speed to be."""
        v = LEVELS[state]
        if self.live_gate:
            return (self.W * self.legality(state)) @ v    # only live links push
        return self.W @ v

    def run(self, state, ticks, hold=None, hold_to=None):
        """
        Turn the machine for `ticks` ticks and return the new state.
        state   : current speed level index per gear
        hold    : boolean mask of gears forced to stay at `hold_to` (the input)
        """
        state = state.copy()
        top = len(LEVELS) - 1
        for t in range(ticks):
            active = (t % self.period) == 0
            gap = self.pull(state) - LEVELS[state]
            push = np.sign(gap) * np.maximum(np.abs(gap) - self.dead_band, 0)
            self.budget[active] += push[active]               # accumulate, signed
            up = active & (self.budget >= self.threshold)
            down = active & (self.budget <= -self.threshold)
            state = np.clip(state + up.astype(int) - down.astype(int), 0, top)
            self.budget[up | down] = 0
            if hold is not None:
                state[hold] = hold_to[hold]
        return state

    def reset(self):
        self.budget = np.zeros(self.N, dtype=np.float32)

    # ---- reading the result -----------------------------------------------
    def direction_match(self, state, pattern):
        """Per layer: share of gears turning the same way as in `pattern`."""
        same = np.sign(LEVELS[state]) == np.sign(LEVELS[pattern])
        return [float(same[self.layer_slice(l)].mean()) for l in range(self.L)]

    def speed_match(self, state, pattern):
        """Per layer: share of gears at exactly the stored speed level."""
        same = state == pattern
        return [float(same[self.layer_slice(l)].mean()) for l in range(self.L)]

    def legality_now(self, state):
        """
        Average legality of the wires right now, counting strong wires more
        (each pair weighted by the strength of its wire). 1 = every wire that
        matters joins a perfectly meshed pair.
        """
        strength = np.abs(self.W)
        return float((self.legality(state) * strength).sum() / max(strength.sum(), 1e-9))


def show(label, values):
    print("  %-28s %s" % (label, "  ".join("%.2f" % x for x in values)))


def demo(ratio, n_patterns, ticks, softness=0.15):
    kind = "yes/no legality" if softness == 0 else "continuous legality (softness %.2f)" % softness
    print("\n=== %s, gear ratio %d, %d stored pattern(s) ===" % (kind, ratio, n_patterns))
    net = Ecila(layers=4, gears_per_layer=300, bridge_cogs=90, ratio=ratio,
                closed_loop=True, softness=softness, seed=1)
    for _ in range(n_patterns):
        net.store(net.random_pattern())
    target = net.patterns[0]

    # Input: layer 1 is held at the stored pattern. Everything else starts random.
    state = net.random_pattern()
    hold = np.zeros(net.N, dtype=bool)
    hold[net.layer_slice(0)] = True
    state[hold] = target[hold]

    print("  share of gears per layer (layers 1 2 3 4)")
    show("start, turning right way:", net.direction_match(state, target))

    net.reset()
    state = net.run(state, ticks, hold=hold, hold_to=target)
    show("input held, right way:", net.direction_match(state, target))
    show("input held, exact speed:", net.speed_match(state, target))

    state = net.run(state, ticks)                  # let go of the input
    show("input let go, right way:", net.direction_match(state, target))
    show("input let go, exact speed:", net.speed_match(state, target))
    print("  average legality of the wires at the end: %.2f" % net.legality_now(state))


if __name__ == "__main__":
    print("ECILA 2 demo: 4 layers of 300 gears, 90 bridge cogs per join, loop closed")
    demo(ratio=1, n_patterns=1, ticks=300)
    demo(ratio=1, n_patterns=8, ticks=300)
    demo(ratio=1, n_patterns=8, ticks=300, softness=0)     # the old rule, for comparison
    demo(ratio=2, n_patterns=1, ticks=2400)
