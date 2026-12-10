# Ecila
Signed connection

λᵢⱼ = cᵢⱼ · wᵢⱼ · Lᵢⱼ

cᵢⱼ ∈ {−1, +1}, wᵢⱼ ∈ [0, 1], Lᵢⱼ ∈ [0, 1], λᵢⱼ ∈ [−1, 1]

Pair update

ẋᵢ = λᵢⱼ · xⱼ − |λᵢⱼ| · xᵢ
ẋⱼ = λᵢⱼ · xᵢ − |λᵢⱼ| · xⱼ

Conservation for an isolated pair with fixed orientation and equal response rates

d/dt (xᵢ + cᵢⱼ · xⱼ) = 0

cᵢⱼ = +1 ⇒ xᵢ + xⱼ is constant.
cᵢⱼ = −1 ⇒ xᵢ − xⱼ is constant.

ẋᵢ = ∑ⱼ∈𝒩₍ᵢ₎ wᵢⱼ · Lᵢⱼ · (cᵢⱼ · xⱼ − xᵢ)

Ecila · All-to-all coupling with binary gates

Every distinct pair (i, j) is a possible connection.

Lᵢⱼ ∈ {0, 1}  0 = off, 1 = on
wᵢⱼ = 1    full strength when on
cᵢⱼ ∈ {−1, +1} −1 = opposite, +1 = aligned
λᵢⱼ = cᵢⱼ · Lᵢⱼ ∈ {−1, 0, +1}

Signed update

ẋᵢ = ∑ⱼ≠ᵢ Lᵢⱼ · (cᵢⱼ · xⱼ − xᵢ)

Averaging

When every gate is on and every sign is +1, let μ be the mean of all N states.

μ = (1/N) · ∑ⱼ xⱼ
ẋᵢ = N · (μ − xᵢ)

To keep the averaging rate independent of N, divide the update by N.

ẋᵢ = μ − xᵢ

Gear interpretation · equal-size gears with slip

ωᵢ = angular speed  Iᵢ = moment of inertia  k = coupling strength

τᵢⱼ = k · Lᵢⱼ · (cᵢⱼ · ωⱼ − ωᵢ)
Iᵢ · dωᵢ/dt = ∑ⱼ≠ᵢ τᵢⱼ

An engaged pair produces zero torque when ωᵢ = cᵢⱼ · ωⱼ. For cᵢⱼ = +1, the speeds match in the same direction. For cᵢⱼ = −1, they match in opposite directions.

Three-gear example

With c₁₂ = c₂₃ = c₁₃ = −1 and symmetric gates:

L₁₂ = L₂₃ = L₁₃ = 1 ⇒ (ω₁, ω₂, ω₃) → (0, 0, 0)
L₁₂ = L₂₃ = 1, L₁₃ = 0 ⇒ (+ω, −ω, +ω) is a steady motion.

Each node stores one sign, sᵢ ∈ {−1, +1}, and the whole network shares one signed mean:

m = (1/N) · ∑ⱼ sⱼ · xⱼ
ẋᵢ = N · (sᵢ · m − xᵢ)

The striking part is that m stays constant while the orientations are fixed and the network is isolated. So you can compute m once and jump directly to the state at any time t:

xᵢ(t) = sᵢ · m + (xᵢ(0) − sᵢ · m) · exp(−N · t)

That gives you O(N) for the entire state at any chosen time

O(N) signed gear version. Give each gear one orientation sᵢ ∈ {−1, +1}, open all gates, and set cᵢⱼ = sᵢ · sⱼ. Compute S = ∑ⱼ sⱼ · xⱼ once. Then every node follows ẋᵢ = sᵢ · S − N · xᵢ.

it is actually still able to do nonlinear logic though the gear ratios
