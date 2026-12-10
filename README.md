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
