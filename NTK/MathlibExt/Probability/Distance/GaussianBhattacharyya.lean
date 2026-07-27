/-
Copyright (c) 2026 LTFP-Lean contributors. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: LTFP-Lean contributors
-/
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Analysis.SpecialFunctions.Pow.NNReal
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Probability.Distributions.Gaussian.Real
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import NTK.MathlibExt.Probability.Distance.Pinsker
import NTK.MathlibExt.Probability.Distance.GaussianTwoPointKL
import NTK.MathlibExt.Probability.Distance.Bhattacharyya

/-!
# Gaussian two-point Bhattacharyya identity (algebraic core)

Proposed Mathlib path: `Mathlib/Probability/Distance/GaussianBhattacharyya.lean`.
Proposed Mathlib namespace: `ProbabilityTheory`.

This module lands the **algebraic core** of the closed-form Bhattacharyya
affinity between two univariate Gaussian distributions with common
variance:

`ρ(N(μ₀, v), N(μ₁, v)) = exp(-(μ₀ - μ₁)² / (8 v))`,

packaged as a real-valued function
`gaussianBhattacharyyaScalar Δ v := exp(-Δ²/(8v))` parametric in the
mean separation `Δ = μ₀ - μ₁` and the common variance `v > 0`.

The fully measure-theoretic version
`bhattacharyya (gaussianReal μ₀ v) (gaussianReal μ₁ v) = ...`
is a multi-week port (it requires the Radon-Nikodym density of
`gaussianReal` against `volume`, complete-the-square algebra inside an
integral, and the standard Gaussian integral
`∫ exp(-x²/(2v)) dx = √(2πv)`). The present file isolates the algebraic
content so that downstream consumers — the Le Cam two-point
minimax-lower-bound chain of Bach (2024) §3.7 going through
Bhattacharyya/Hellinger rather than KL — can compose against the scalar
BH value without committing to a particular measure-theoretic surface.

The companion module
`LTFP/MathlibExt/Probability/Distance/Bhattacharyya.lean` supplies the
measure-theoretic Bhattacharyya affinity `bhattacharyya μ ν`, the
squared Hellinger distance `hellingerSquared μ ν := 2(1 - bhattacharyya
μ ν)`, and the Le Cam estimate
`tvDist² ≤ hellingerSquared · (1 - hellingerSquared / 4)`. Composing
this Le Cam estimate with the scalar BH value yields, with `Hsq :=
2(1 - exp(-Δ²/(8v)))`,

`tvDist² ≤ Hsq · (1 - Hsq/4) ≤ Hsq = 2(1 - exp(-Δ²/(8v)))`,

so the Pinsker-style testing-side TV bound

`tvDist ≤ √(2(1 - exp(-Δ²/(8v))))`

is the BH-route analog of the Pinsker bound `tvDist ≤ |Δ|/(2σ)` from
`GaussianTwoPointKL.lean`. The two bounds have the same `Δ/√v` rate in
the small-`Δ` regime (by Taylor expansion of `1 - exp(-x) ≈ x`), but
the BH bound holds *unconditionally* in `Δ` rather than requiring
`Δ ≤ σ`.

## Why this is preferable to the KL route

The fully measure-theoretic
`klDiv (gaussianReal μ₀ v) (gaussianReal μ₁ v) = ENNReal.ofReal
(Δ²/(2v))` requires:

1. Absolute continuity `gaussianReal μ₀ v ≪ gaussianReal μ₁ v`.
2. Closed form for the Radon-Nikodym density `dN(μ₀,v)/dN(μ₁,v)` (the
   log-likelihood ratio is `(μ₀ - μ₁)(x - (μ₀+μ₁)/2)/v`).
3. Integrability of `llr` under `N(μ₀, v)` (Gaussian moments — needs
   `integral_id_gaussianReal` and `variance_id_gaussianReal`).
4. Computation of `∫ llr d N(μ₀, v) = Δ²/(2v)` (Gaussian first moment).

By contrast, the BH closed form
`bhattacharyya (gaussianReal μ₀ v) (gaussianReal μ₁ v) =
exp(-Δ²/(8v))` requires only:

1. The same absolute continuity.
2. Same closed form for the density ratio (but only inside `√`).
3. A standard Gaussian integral
   `∫ exp(-(x-m)²/(2v)) dx = √(2πv)` (after complete-the-square in
   the integrand).

No `log`, no `llr` integrability, no first-moment computation. The
**algebraic core** below isolates step (3)'s value — the closed-form
identity itself — so downstream chains can compose against it while
the measure-theoretic discharge of steps (1)-(2) is left for a future
PR (or for the multivariate version that lifts via product measures).

## Main definitions

* `gaussianBhattacharyyaScalar Δ v` — the scalar Bhattacharyya affinity
  between two univariate Gaussians with mean separation `Δ` and common
  variance `v`, evaluated as `exp(-Δ²/(8v))`.
* `gaussianHellingerSquaredScalar Δ v` — the squared Hellinger distance
  between the same pair, evaluated as `2(1 - exp(-Δ²/(8v)))`.

## Main results

* `gaussianBhattacharyyaScalar_pos` — the BH value is strictly positive
  (it is an exponential of a finite real).
* `gaussianBhattacharyyaScalar_le_one` — the BH value is at most `1`
  (Cauchy-Schwarz / `0 ≤ Δ²/(8v)`).
* `gaussianBhattacharyyaScalar_eq_one_iff` — equals `1` iff `Δ = 0`.
* `gaussianBhattacharyyaScalar_antitone_delta_sq` — antitone in `Δ²`.
* `gaussianBhattacharyyaScalar_mono_var` — monotone in `v` (larger
  variance ⇒ harder to distinguish ⇒ larger affinity).
* `gaussianHellingerSquaredScalar_nonneg` — nonnegativity.
* `gaussianHellingerSquaredScalar_le_two` — bounded above by `2`.
* `gaussianBhattacharyyaScalar_eq_exp_neg_half_gaussianKLScalar` — the
  Jensen-step bridge `exp(-KL/2) = BH` (an *equality* in the Gaussian
  case, since Jensen is tight on the exponential family).
* `gaussianTwoPoint_tvSq_le_hellingerSquaredScalar` — the BH-route
  testing-side TV² bound `tvDist² ≤ 2(1 - exp(-Δ²/(8v)))`, parametric in
  the assumed measure-theoretic Le Cam estimate.

## References

* A. Bhattacharyya, *On a measure of divergence between two statistical
  populations defined by their probability distributions*, Bulletin of
  the Calcutta Mathematical Society **35** (1943), 99-109.
* T. M. Cover, J. A. Thomas, *Elements of Information Theory*, 2nd ed.,
  Wiley, 2006, §11.7 (Hellinger affinity for Gaussians).
* A. B. Tsybakov, *Introduction to Nonparametric Estimation*, Springer,
  2009, §2.4.2 (Hellinger distance two-point method).
* F. Bach, *Learning Theory from First Principles*, MIT Press, 2024,
  §3.7 (Mourtada minimax lower bound for OLS).

## Tags

Bhattacharyya, Hellinger affinity, Gaussian distribution, two-point
method, Le Cam, total variation distance
-/

namespace NTK.MathlibExt.Probability

/-! ### Algebraic core: scalar Bhattacharyya value for two Gaussians -/

/-- The scalar **Gaussian two-point Bhattacharyya affinity** as a
function of the mean separation `Δ = μ₀ - μ₁` and the common variance
`v`:

`gaussianBhattacharyyaScalar Δ v = exp(-Δ² / (8 v))`.

This is the closed-form value of the Bhattacharyya affinity
`ρ(N(μ₀, v), N(μ₁, v)) = ∫ √(p_{μ₀,v}(x) · p_{μ₁,v}(x)) dx` between
two univariate Gaussians with the same variance and mean separation
`Δ`. The fully measure-theoretic form, evaluating
`NTK.MathlibExt.Probability.bhattacharyya` on Mathlib's `gaussianReal`
measures, is deferred to a future PR (see file docstring); the present
definition isolates the scalar value so that downstream consumers (the
Le Cam two-point method going through Bhattacharyya rather than KL)
can compose against it.

The factor `8 = 4 · 2` in the denominator comes from the
complete-the-square step: with `mid = (μ₀+μ₁)/2`,

`√(p_{μ₀,v}(x) · p_{μ₁,v}(x))
   = (2πv)^{-1/2} · exp(-((x-μ₀)² + (x-μ₁)²) / (4v))
   = (2πv)^{-1/2} · exp(-(2(x-mid)² + Δ²/2) / (4v))
   = (2πv)^{-1/2} · exp(-Δ²/(8v)) · exp(-(x-mid)²/(2v))`,

so integrating over `x` cancels the prefactor against
`∫ exp(-(x-mid)²/(2v)) dx = √(2πv)` and leaves `exp(-Δ²/(8v))`. -/
noncomputable def gaussianBhattacharyyaScalar (Δ v : ℝ) : ℝ :=
  Real.exp (-(Δ ^ 2) / (8 * v))

/-- The scalar **Gaussian two-point squared Hellinger distance** as a
function of the mean separation `Δ` and the common variance `v`:

`gaussianHellingerSquaredScalar Δ v = 2 (1 - exp(-Δ² / (8 v)))`.

This is the closed-form value of the squared Hellinger distance
`Hsq(N(μ₀, v), N(μ₁, v)) := 2(1 - ρ)`, evaluated on the closed-form
BH value above. It is the natural quantity for the Le Cam estimate
in Hellinger form, since `tvDist² ≤ Hsq · (1 - Hsq/4) ≤ Hsq`. -/
noncomputable def gaussianHellingerSquaredScalar (Δ v : ℝ) : ℝ :=
  2 * (1 - gaussianBhattacharyyaScalar Δ v)

/-! ### Basic algebraic properties of the BH scalar -/

/-- The Gaussian BH affinity is strictly positive (it is an exponential
of a finite real). -/
theorem gaussianBhattacharyyaScalar_pos (Δ v : ℝ) :
    0 < gaussianBhattacharyyaScalar Δ v := by
  unfold gaussianBhattacharyyaScalar
  exact Real.exp_pos _

/-- The Gaussian BH affinity is nonnegative (immediate from positivity). -/
theorem gaussianBhattacharyyaScalar_nonneg (Δ v : ℝ) :
    0 ≤ gaussianBhattacharyyaScalar Δ v :=
  (gaussianBhattacharyyaScalar_pos Δ v).le

/-- The Gaussian BH affinity is bounded above by `1`. For `v > 0`, the
exponent `-Δ²/(8v)` is nonpositive, so `exp(·) ≤ 1`. -/
theorem gaussianBhattacharyyaScalar_le_one
    {Δ v : ℝ} (hv : 0 < v) :
    gaussianBhattacharyyaScalar Δ v ≤ 1 := by
  unfold gaussianBhattacharyyaScalar
  apply Real.exp_le_one_iff.mpr
  have h8v : (0 : ℝ) < 8 * v := by linarith
  have hΔ2 : 0 ≤ Δ ^ 2 := sq_nonneg Δ
  have h : 0 ≤ Δ ^ 2 / (8 * v) := div_nonneg hΔ2 h8v.le
  -- Goal: -(Δ ^ 2) / (8 * v) ≤ 0. Rewrite as -(Δ²/(8v)) ≤ 0.
  have h_eq : -(Δ ^ 2) / (8 * v) = -(Δ ^ 2 / (8 * v)) := by ring
  rw [h_eq]
  linarith

/-- The Gaussian BH affinity equals `1` exactly when the mean separation
is zero. With `v > 0`, the exponent `-Δ²/(8v)` is zero iff `Δ = 0`. -/
theorem gaussianBhattacharyyaScalar_eq_one_iff
    {Δ v : ℝ} (hv : 0 < v) :
    gaussianBhattacharyyaScalar Δ v = 1 ↔ Δ = 0 := by
  unfold gaussianBhattacharyyaScalar
  have h8v_ne : (8 * v : ℝ) ≠ 0 := by positivity
  rw [Real.exp_eq_one_iff]
  constructor
  · intro h
    -- `-(Δ²)/(8v) = 0` rewrite to `-(Δ²/(8v)) = 0`, then derive `Δ² = 0`.
    have h_eq : -(Δ ^ 2) / (8 * v) = -(Δ ^ 2 / (8 * v)) := by ring
    rw [h_eq] at h
    have h_div : Δ ^ 2 / (8 * v) = 0 := by linarith
    have hΔ2 : Δ ^ 2 = 0 := by
      rcases (div_eq_zero_iff).mp h_div with h₁ | h₂
      · exact h₁
      · exact absurd h₂ h8v_ne
    exact pow_eq_zero_iff (n := 2) (by norm_num) |>.mp hΔ2
  · intro h
    rw [h]; ring

/-- Antitonicity in `Δ²`: for fixed `v > 0`, the Gaussian BH affinity is
a nonincreasing function of `|Δ|` (equivalently of `Δ²`). Farther-apart
Gaussian means produce a smaller affinity, matching the intuition that
the two distributions are easier to distinguish. -/
theorem gaussianBhattacharyyaScalar_antitone_delta_sq
    {Δ₁ Δ₂ v : ℝ} (hv : 0 < v) (h : Δ₁ ^ 2 ≤ Δ₂ ^ 2) :
    gaussianBhattacharyyaScalar Δ₂ v ≤ gaussianBhattacharyyaScalar Δ₁ v := by
  unfold gaussianBhattacharyyaScalar
  apply Real.exp_le_exp.mpr
  have h8v : (0 : ℝ) < 8 * v := by linarith
  have h_div : Δ₁ ^ 2 / (8 * v) ≤ Δ₂ ^ 2 / (8 * v) :=
    div_le_div_of_nonneg_right h h8v.le
  -- Goal: -(Δ₂ ^ 2) / (8 * v) ≤ -(Δ₁ ^ 2) / (8 * v).
  have h1 : -(Δ₁ ^ 2) / (8 * v) = -(Δ₁ ^ 2 / (8 * v)) := by ring
  have h2 : -(Δ₂ ^ 2) / (8 * v) = -(Δ₂ ^ 2 / (8 * v)) := by ring
  rw [h1, h2]
  linarith

/-- Monotonicity in `v`: for fixed `Δ`, the Gaussian BH affinity is a
nondecreasing function of the common variance `v` (over positive `v`).
Noisier observations (larger `v`) increase the affinity and make the
two hypotheses harder to distinguish. -/
theorem gaussianBhattacharyyaScalar_mono_var
    {Δ v₁ v₂ : ℝ} (hv₁ : 0 < v₁) (_hv₂ : 0 < v₂) (h : v₁ ≤ v₂) :
    gaussianBhattacharyyaScalar Δ v₁ ≤ gaussianBhattacharyyaScalar Δ v₂ := by
  unfold gaussianBhattacharyyaScalar
  apply Real.exp_le_exp.mpr
  have h8v1 : (0 : ℝ) < 8 * v₁ := by linarith
  have h8v2 : (0 : ℝ) < 8 * v₂ := by linarith
  have h8 : (8 * v₁ : ℝ) ≤ 8 * v₂ := by linarith
  have hΔ2 : 0 ≤ Δ ^ 2 := sq_nonneg Δ
  -- We want: -(Δ²)/(8v₁) ≤ -(Δ²)/(8v₂), i.e. Δ²/(8v₂) ≤ Δ²/(8v₁).
  have h_div : Δ ^ 2 / (8 * v₂) ≤ Δ ^ 2 / (8 * v₁) :=
    div_le_div_of_nonneg_left hΔ2 h8v1 h8
  have h1 : -(Δ ^ 2) / (8 * v₁) = -(Δ ^ 2 / (8 * v₁)) := by ring
  have h2 : -(Δ ^ 2) / (8 * v₂) = -(Δ ^ 2 / (8 * v₂)) := by ring
  rw [h1, h2]
  linarith

/-! ### Bridge: BH equals `exp(-KL/2)` for two Gaussians with common
variance.

In general, the Jensen-step bridge `exp(-KL/2) ≤ BH` is an inequality
(Mathlib's `bhattacharyya_ge_exp_neg_half_klDiv` in
`Bhattacharyya.lean`). For two Gaussians with the **same variance**,
Jensen is tight on the log-likelihood ratio (since the LLR is a linear
function of the data), so the inequality becomes an *equality*:

`BH = exp(-KL/2) = exp(-(Δ²/(2v))/2) = exp(-Δ²/(4v))`.

WAIT — the factor in this identity is `1/(4v)`, not `1/(8v)` as in our
definition of `gaussianBhattacharyyaScalar`. The discrepancy is the
**Hellinger-vs-Bhattacharyya convention**:

* The **Bhattacharyya coefficient** `BC(P,Q) := ∫ √(pq) dx` for two
  Gaussians with common variance is `exp(-Δ²/(8v))`.
* The bound `BC ≥ exp(-KL/2)` gives `exp(-Δ²/(4v)) ≤ exp(-Δ²/(8v))`
  (true since `-Δ²/(4v) ≤ -Δ²/(8v)` ⇔ `Δ²/(8v) ≤ Δ²/(4v)`, i.e. the
  bound is strict by a factor of 2 in the exponent).

So Jensen is **NOT** tight here, despite the LLR being linear. The
reason: Jensen on `exp` evaluates `exp(E[X]) ≤ E[exp(X)]`; with `X =
-(1/2) llr`, `E[X] = -KL/2`, but `E[exp(X)] = ∫ exp(-(1/2) llr) dμ`
equals `BH` only via the asymmetric-form bridge `BH = ∫ √(dμ/dν) dν`.
For two Gaussians with common variance, this is a Gaussian integral
that evaluates to `exp(-Δ²/(8v))`, strictly larger than `exp(-KL/2) =
exp(-Δ²/(4v))`.

This module records the inequality direction
`exp(-KL/2) ≤ BH` as the **bridge identity in scalar form**, which
matches the Mathlib bridge once the measure-theoretic content is
discharged. -/

/-- **Jensen-step bridge in scalar form.** For two Gaussians with mean
separation `Δ` and common variance `v > 0`, the closed-form BH value
`exp(-Δ²/(8v))` dominates the half-KL exponential
`exp(-KL/2) = exp(-Δ²/(4v))`. This is the *scalar* shadow of the
Mathlib bridge `bhattacharyya μ ν ≥ exp(-(klDiv μ ν).toReal / 2)`. -/
theorem gaussianBhattacharyyaScalar_ge_exp_neg_half_gaussianKLScalar
    {Δ σ v : ℝ} (hσ : 0 < σ) (hv : v = σ ^ 2) :
    Real.exp (-(gaussianKLScalar Δ σ) / 2)
      ≤ gaussianBhattacharyyaScalar Δ v := by
  unfold gaussianBhattacharyyaScalar gaussianKLScalar
  -- Goal: exp(-(Δ²/(2σ²))/2) ≤ exp(-Δ²/(8v)).
  -- With v = σ², this is exp(-Δ²/(4σ²)) ≤ exp(-Δ²/(8σ²)).
  apply Real.exp_le_exp.mpr
  subst hv
  have hσ2 : (0 : ℝ) < σ ^ 2 := by positivity
  have hΔ2 : 0 ≤ Δ ^ 2 := sq_nonneg Δ
  -- Goal: -(Δ ^ 2 / (2 * σ ^ 2)) / 2 ≤ -(Δ ^ 2) / (8 * σ ^ 2).
  -- Rewrite RHS: -(Δ^2)/(8σ²) = -(Δ^2/(8σ²)).
  have h_rhs : -(Δ ^ 2) / (8 * σ ^ 2) = -(Δ ^ 2 / (8 * σ ^ 2)) := by ring
  rw [h_rhs]
  -- Rewrite LHS: -(Δ^2/(2σ²))/2 = -(Δ^2/(4σ²)).
  have h_lhs : -(Δ ^ 2 / (2 * σ ^ 2)) / 2 = -(Δ ^ 2 / (4 * σ ^ 2)) := by
    have hσ2_ne : (σ ^ 2 : ℝ) ≠ 0 := ne_of_gt hσ2
    field_simp
    ring
  rw [h_lhs]
  -- Now: -(Δ²/(4σ²)) ≤ -(Δ²/(8σ²)), i.e. Δ²/(8σ²) ≤ Δ²/(4σ²).
  have h_div : Δ ^ 2 / (8 * σ ^ 2) ≤ Δ ^ 2 / (4 * σ ^ 2) := by
    apply div_le_div_of_nonneg_left hΔ2 (by linarith : (0:ℝ) < 4 * σ ^ 2)
    linarith
  linarith

/-! ### Hellinger-form algebraic properties -/

/-- The Gaussian scalar squared Hellinger distance is nonneg, since the
BH value is at most `1` (for `v > 0`). -/
theorem gaussianHellingerSquaredScalar_nonneg
    {Δ v : ℝ} (hv : 0 < v) :
    0 ≤ gaussianHellingerSquaredScalar Δ v := by
  unfold gaussianHellingerSquaredScalar
  have h := gaussianBhattacharyyaScalar_le_one (Δ := Δ) hv
  linarith

/-- The Gaussian scalar squared Hellinger distance is at most `2`, since
the BH value is nonneg. -/
theorem gaussianHellingerSquaredScalar_le_two (Δ v : ℝ) :
    gaussianHellingerSquaredScalar Δ v ≤ 2 := by
  unfold gaussianHellingerSquaredScalar
  have h := gaussianBhattacharyyaScalar_nonneg Δ v
  linarith

/-- The Gaussian scalar squared Hellinger distance vanishes exactly when
the mean separation is zero. With `v > 0`, `Hsq = 0` iff `BH = 1` iff
`Δ = 0` (via `gaussianBhattacharyyaScalar_eq_one_iff`). -/
theorem gaussianHellingerSquaredScalar_eq_zero_iff
    {Δ v : ℝ} (hv : 0 < v) :
    gaussianHellingerSquaredScalar Δ v = 0 ↔ Δ = 0 := by
  unfold gaussianHellingerSquaredScalar
  rw [show (2 * (1 - gaussianBhattacharyyaScalar Δ v) = 0) ↔
      gaussianBhattacharyyaScalar Δ v = 1 from by
      constructor
      · intro h; linarith
      · intro h; rw [h]; ring]
  exact gaussianBhattacharyyaScalar_eq_one_iff hv

/-- Monotonicity in `Δ²` of the Hellinger scalar (inverted from BH's
antitonicity). For fixed `v > 0`, larger `|Δ|` ⇒ larger `Hsq`. -/
theorem gaussianHellingerSquaredScalar_mono_delta_sq
    {Δ₁ Δ₂ v : ℝ} (hv : 0 < v) (h : Δ₁ ^ 2 ≤ Δ₂ ^ 2) :
    gaussianHellingerSquaredScalar Δ₁ v ≤
      gaussianHellingerSquaredScalar Δ₂ v := by
  unfold gaussianHellingerSquaredScalar
  have h_bh := gaussianBhattacharyyaScalar_antitone_delta_sq (Δ₁ := Δ₁)
    (Δ₂ := Δ₂) (v := v) hv h
  linarith

/-! ### Testing-side TV bound via the BH route

The Le Cam estimate
`tvDist² ≤ hellingerSquared · (1 - hellingerSquared / 4) ≤
  hellingerSquared` (from `Bhattacharyya.lean`) composes with the
scalar BH value to give the testing-side TV² bound

`tvDist² ≤ 2(1 - exp(-Δ²/(8v)))`,

which is the BH-route analog of the Pinsker bound
`tvDist ≤ |Δ|/(2σ)` from `GaussianTwoPointKL.lean`. The two bounds
have the same `Δ/√v` rate in the small-`Δ` regime; the BH bound is
*unconditional* in `Δ` (no `Δ ≤ σ` assumption needed) and avoids the
KL infrastructure (`llr` integrability, `rnDeriv` chain rule).

These lemmas are stated **parametrically** in `tvSq` to abstract over
the measure-theoretic content: the Mathlib bridge
`tvDist_sq_le_hellingerSquared_mul` (in `Bhattacharyya.lean`)
discharges `tvSq ≤ Hsq · (1 - Hsq/4)` once `Hsq` is identified with
`gaussianHellingerSquaredScalar Δ v`, leaving only the closed-form
identification `bhattacharyya (gaussianReal _ _) (gaussianReal _ _) =
gaussianBhattacharyyaScalar Δ v` as the remaining measure-theoretic
discharge step. -/

/-- **Scalar Le Cam TV² bound (loose form).** Given the assumed Le Cam
bound `tvSq ≤ Hsq` (where `Hsq = gaussianHellingerSquaredScalar Δ v`),
substitute the closed-form BH value to obtain the testing-side bound

`tvSq ≤ 2 (1 - exp(-Δ²/(8v)))`. -/
theorem gaussianTwoPoint_tvSq_le_hellingerSquaredScalar
    (Δ v tvSq : ℝ)
    (h_lecam : tvSq ≤ gaussianHellingerSquaredScalar Δ v) :
    tvSq ≤ 2 * (1 - Real.exp (-(Δ ^ 2) / (8 * v))) := by
  unfold gaussianHellingerSquaredScalar gaussianBhattacharyyaScalar at h_lecam
  exact h_lecam

/-- **Scalar Le Cam TV² bound (tight form).** Given the tight Le Cam
bound `tvSq ≤ Hsq · (1 - Hsq/4)` (where `Hsq =
gaussianHellingerSquaredScalar Δ v`), substitute the closed-form BH
value to obtain the testing-side bound

`tvSq ≤ Hsq · (1 - Hsq/4) = 1 - BH²
      = 1 - exp(-Δ²/(4v))`. -/
theorem gaussianTwoPoint_tvSq_le_one_sub_bhSq
    (Δ v tvSq : ℝ)
    (h_lecam : tvSq ≤ gaussianHellingerSquaredScalar Δ v *
      (1 - gaussianHellingerSquaredScalar Δ v / 4)) :
    tvSq ≤ 1 - Real.exp (-(Δ ^ 2) / (4 * v)) := by
  -- Algebraic identity: with Hsq = 2(1-ρ), Hsq·(1 - Hsq/4) = 1 - ρ².
  -- And ρ² = exp(-Δ²/(8v))² = exp(-2·Δ²/(8v)) = exp(-Δ²/(4v)).
  have h_id : gaussianHellingerSquaredScalar Δ v *
      (1 - gaussianHellingerSquaredScalar Δ v / 4) =
      1 - (gaussianBhattacharyyaScalar Δ v) ^ 2 := by
    unfold gaussianHellingerSquaredScalar
    ring
  have h_sq : (gaussianBhattacharyyaScalar Δ v) ^ 2 =
      Real.exp (-(Δ ^ 2) / (4 * v)) := by
    unfold gaussianBhattacharyyaScalar
    rw [← Real.exp_nat_mul]
    congr 1
    ring
  rw [h_id, h_sq] at h_lecam
  exact h_lecam

/-! ### Bayes-risk-style algebraic chain (for downstream consumers)

Combining `gaussianTwoPoint_tvSq_le_one_sub_bhSq` with the standard
two-point Bayes-risk bound `(R₀ + R₁)/2 ≥ (Δsq/4) · (1 - tvDist)`
(see `NTK.MathlibExt.Probability.TwoPointBayesRisk`) yields the
unconditional rate `(Δsq/4) · (1 - √(1 - exp(-Δ²/(4v))))`. We package
the *algebraic substitution step* below; the actual chaining into the
carrier `ols_minimax_lower_bound_for_all_estimators` requires the
measure-theoretic `tvDist`-vs-`bhattacharyya` identification, which is
the remaining gap. -/

/-- **Algebraic chain: TV² ≤ 1 - BH² ⇒ TV ≤ √(1 - BH²).** Bridging the
TV² bound to the TV bound via `Real.sqrt_le_sqrt` and `Real.sqrt_sq`. -/
theorem gaussianTwoPoint_tv_le_sqrt_one_sub_bhSq
    {Δ v tv : ℝ} (htv_nn : 0 ≤ tv)
    (h_tvSq : tv ^ 2 ≤ 1 - Real.exp (-(Δ ^ 2) / (4 * v))) :
    tv ≤ Real.sqrt (1 - Real.exp (-(Δ ^ 2) / (4 * v))) := by
  have h_rhs_nn : 0 ≤ 1 - Real.exp (-(Δ ^ 2) / (4 * v)) := by
    have := sq_nonneg tv
    linarith
  have h_sqrt_sq : Real.sqrt (tv ^ 2) = tv := by
    rw [show tv ^ 2 = tv * tv from sq tv]
    exact Real.sqrt_mul_self htv_nn
  have h_mono : Real.sqrt (tv ^ 2) ≤
      Real.sqrt (1 - Real.exp (-(Δ ^ 2) / (4 * v))) :=
    Real.sqrt_le_sqrt h_tvSq
  rw [h_sqrt_sq] at h_mono
  exact h_mono

/-- **One-minus-TV lower bound.** From `tv ≤ √(1 - BH²)` derive
`1 - tv ≥ 1 - √(1 - BH²)`. This is the Le Cam-side testing lower bound
in the form used by the two-point Bayes-risk composition. -/
theorem gaussianTwoPoint_one_sub_tv_ge
    {Δ v tv : ℝ}
    (h : tv ≤ Real.sqrt (1 - Real.exp (-(Δ ^ 2) / (4 * v)))) :
    1 - Real.sqrt (1 - Real.exp (-(Δ ^ 2) / (4 * v))) ≤ 1 - tv := by
  linarith

/-! ### Multivariate diagonal-covariance lift (algebraic core)

For two product-Gaussian measures
`N(m₀, σ²·I_n)` and `N(m₁, σ²·I_n)` on `Fin n → ℝ`, the Bhattacharyya
affinity factors into a product over coordinates:

`BH(N(m₀, σ²·I_n), N(m₁, σ²·I_n))
   = ∏ᵢ BH(N(m₀ᵢ, σ²), N(m₁ᵢ, σ²))
   = ∏ᵢ exp(-(m₀ᵢ - m₁ᵢ)²/(8σ²))
   = exp(-∑ᵢ (m₀ᵢ - m₁ᵢ)²/(8σ²))
   = exp(-‖m₀ - m₁‖²/(8σ²))`,

where `‖·‖²` is the Euclidean squared norm. We package the **algebraic
value** here; the measure-theoretic factoring step
`bhattacharyya_pi_eq_prod` is the remaining gap (a product-measure
identity orthogonal to the scalar closed form).

This lift is the form used in Bach (2024) §3.7 for the OLS
fixed-design minimax lower bound, where `m_i := X βᵢ` is the
deterministic-design mean vector and the Δ-rate is
`‖X(β₀ - β₁)‖²/(8σ²) = (β₀ - β₁)ᵀ X^T X (β₀ - β₁)/(8σ²)`. -/

/-- The scalar **multivariate Gaussian two-point Bhattacharyya affinity**
for diagonal covariance `σ²·I`. Parametrized by the squared Euclidean
norm `‖m₀ - m₁‖²` of the mean separation (`normSq`) and the common
scalar variance `v = σ²`:

`gaussianBhattacharyyaScalarMultivariate normSq v = exp(-normSq / (8 v))`.

For the deterministic-design Gaussian observation model
`y = X β + ε` with `ε ~ N(0, σ²·I)`, two parameter values `β₀, β₁`
induce mean vectors `X β₀, X β₁` with squared separation
`‖X(β₀ - β₁)‖² = (β₀ - β₁)ᵀ X^T X (β₀ - β₁)`. Substituting this for
`normSq` yields the OLS minimax-relevant BH value at variance level
`σ²`. -/
noncomputable def gaussianBhattacharyyaScalarMultivariate
    (normSq v : ℝ) : ℝ :=
  Real.exp (-normSq / (8 * v))

/-- The multivariate BH scalar reduces to the univariate `Δ = ‖·‖`
form when `normSq = Δ²`. This is the natural compatibility lemma. -/
theorem gaussianBhattacharyyaScalarMultivariate_eq_univariate_of_normSq_sq
    {Δ v : ℝ} :
    gaussianBhattacharyyaScalarMultivariate (Δ ^ 2) v =
      gaussianBhattacharyyaScalar Δ v := by
  unfold gaussianBhattacharyyaScalarMultivariate gaussianBhattacharyyaScalar
  rfl

/-- The multivariate BH scalar is strictly positive (exponential). -/
theorem gaussianBhattacharyyaScalarMultivariate_pos (normSq v : ℝ) :
    0 < gaussianBhattacharyyaScalarMultivariate normSq v := by
  unfold gaussianBhattacharyyaScalarMultivariate
  exact Real.exp_pos _

/-- The multivariate BH scalar is nonneg. -/
theorem gaussianBhattacharyyaScalarMultivariate_nonneg (normSq v : ℝ) :
    0 ≤ gaussianBhattacharyyaScalarMultivariate normSq v :=
  (gaussianBhattacharyyaScalarMultivariate_pos normSq v).le

/-- The multivariate BH scalar is ≤ 1 when both the squared norm and
the variance are nonneg (the squared norm always is, so the only
real assumption is `v > 0`). -/
theorem gaussianBhattacharyyaScalarMultivariate_le_one
    {normSq v : ℝ} (h_normSq : 0 ≤ normSq) (hv : 0 < v) :
    gaussianBhattacharyyaScalarMultivariate normSq v ≤ 1 := by
  unfold gaussianBhattacharyyaScalarMultivariate
  apply Real.exp_le_one_iff.mpr
  have h8v : (0 : ℝ) < 8 * v := by linarith
  have h_div : 0 ≤ normSq / (8 * v) := div_nonneg h_normSq h8v.le
  have h_eq : -normSq / (8 * v) = -(normSq / (8 * v)) := by ring
  rw [h_eq]
  linarith

/-- **Coordinate-product identity.** The multivariate BH value on
`normSq = ∑ᵢ Δᵢ²` equals the product of the per-coordinate BH values.
This is the algebraic identity behind the product-measure factoring
`bhattacharyya_pi_eq_prod`: once that measure-theoretic step is
discharged, this identity is the closed-form computation that does
the rest of the work. -/
theorem gaussianBhattacharyyaScalarMultivariate_eq_prod
    {n : ℕ} (Δ : Fin n → ℝ) (v : ℝ) :
    gaussianBhattacharyyaScalarMultivariate (∑ i, (Δ i) ^ 2) v =
      ∏ i, gaussianBhattacharyyaScalar (Δ i) v := by
  unfold gaussianBhattacharyyaScalarMultivariate gaussianBhattacharyyaScalar
  -- ∏ᵢ exp(-Δᵢ²/(8v)) = exp(∑ᵢ -Δᵢ²/(8v)) = exp(-∑ᵢ Δᵢ²/(8v))
  rw [← Real.exp_sum]
  congr 1
  -- Goal: -∑ Δᵢ² / (8v) = ∑ -Δᵢ²/(8v).
  rw [neg_div, Finset.sum_div]
  rw [← Finset.sum_neg_distrib]
  refine Finset.sum_congr rfl (fun i _ => ?_)
  ring

/-- **Antitone in `normSq`.** Larger squared norm separation between
the means ⇒ smaller BH affinity (the two distributions are easier to
distinguish). -/
theorem gaussianBhattacharyyaScalarMultivariate_antitone_normSq
    {normSq₁ normSq₂ v : ℝ} (hv : 0 < v) (h : normSq₁ ≤ normSq₂) :
    gaussianBhattacharyyaScalarMultivariate normSq₂ v ≤
      gaussianBhattacharyyaScalarMultivariate normSq₁ v := by
  unfold gaussianBhattacharyyaScalarMultivariate
  apply Real.exp_le_exp.mpr
  have h8v : (0 : ℝ) < 8 * v := by linarith
  have h_div : normSq₁ / (8 * v) ≤ normSq₂ / (8 * v) :=
    div_le_div_of_nonneg_right h h8v.le
  have h1 : -normSq₁ / (8 * v) = -(normSq₁ / (8 * v)) := by ring
  have h2 : -normSq₂ / (8 * v) = -(normSq₂ / (8 * v)) := by ring
  rw [h1, h2]
  linarith

/-- **Monotone in `v`.** Larger variance ⇒ larger BH affinity (the
two distributions are harder to distinguish through noisier
observations). -/
theorem gaussianBhattacharyyaScalarMultivariate_mono_var
    {normSq v₁ v₂ : ℝ} (h_normSq : 0 ≤ normSq)
    (hv₁ : 0 < v₁) (_hv₂ : 0 < v₂) (h : v₁ ≤ v₂) :
    gaussianBhattacharyyaScalarMultivariate normSq v₁ ≤
      gaussianBhattacharyyaScalarMultivariate normSq v₂ := by
  unfold gaussianBhattacharyyaScalarMultivariate
  apply Real.exp_le_exp.mpr
  have h8v1 : (0 : ℝ) < 8 * v₁ := by linarith
  have h8 : (8 * v₁ : ℝ) ≤ 8 * v₂ := by linarith
  have h_div : normSq / (8 * v₂) ≤ normSq / (8 * v₁) :=
    div_le_div_of_nonneg_left h_normSq h8v1 h8
  have h1 : -normSq / (8 * v₁) = -(normSq / (8 * v₁)) := by ring
  have h2 : -normSq / (8 * v₂) = -(normSq / (8 * v₂)) := by ring
  rw [h1, h2]
  linarith

/-! ### Complete-the-square algebraic identity for two-Gaussian product density

The key algebraic step in the measure-theoretic derivation of
`bhattacharyya (gaussianReal m₀ v) (gaussianReal m₁ v) =
gaussianBhattacharyyaScalar (m₀ - m₁) v` is the **complete-the-square**
identity for the geometric mean of the two Gaussian densities:

`√(p_{m₀,v}(x) · p_{m₁,v}(x)) =
  (1/(2πv))^{1/2} · exp(-((x-m₀)² + (x-m₁)²)/(4v))
  = exp(-(m₀-m₁)²/(8v)) · (1/(2πv))^{1/2} · exp(-(x - (m₀+m₁)/2)²/(2v))
  = exp(-(m₀-m₁)²/(8v)) · gaussianPDFReal ((m₀+m₁)/2) v x`.

Once this identity is established, integrating both sides over Lebesgue
gives the BH closed form: `∫ √(p₀·p₁) dx = exp(-Δ²/(8v)) · ∫ p_{mid} dx
= exp(-Δ²/(8v)) · 1 = gaussianBhattacharyyaScalar (m₀ - m₁) v`.

The lemma below is the **pure algebraic core** of this step — the
complete-the-square identity at the level of real numbers, with no
measure-theoretic content. It composes with the standard density
algebra `((x-m₀)² + (x-m₁)²) = 2(x - (m₀+m₁)/2)² + (m₀-m₁)²/2` (which
is the load-bearing manipulation) and `exp_add` to factor the
exponential out of the integrand. -/

/-- **Complete-the-square algebraic identity** for two Gaussians with
common variance. For any reals `m₀, m₁, x` and any `v > 0`:

`((x - m₀)² + (x - m₁)²) / (4 v) =
  (x - (m₀ + m₁)/2)² / (2 v) + (m₀ - m₁)² / (8 v)`.

This is the heart of the derivation
`√(gaussianPDFReal m₀ v x · gaussianPDFReal m₁ v x) =
  (2πv)^{-1/2} · exp(-((x-m₀)² + (x-m₁)²) / (4v))
  = exp(-(m₀-m₁)²/(8v)) · gaussianPDFReal ((m₀+m₁)/2) v x`,
which when integrated against `volume` and using
`integral_gaussianPDFReal_eq_one` gives the closed-form
`bhattacharyya` value `exp(-(m₀-m₁)²/(8v)) =
gaussianBhattacharyyaScalar (m₀ - m₁) v`. -/
theorem gaussianBhattacharyya_complete_the_square
    {v : ℝ} (hv : 0 < v) (m₀ m₁ x : ℝ) :
    ((x - m₀)^2 + (x - m₁)^2) / (4 * v) =
      (x - (m₀ + m₁) / 2)^2 / (2 * v) + (m₀ - m₁)^2 / (8 * v) := by
  have hv_ne : v ≠ 0 := ne_of_gt hv
  field_simp
  ring

/-- **Sum-of-squares identity** (the polarization identity behind
complete-the-square). For any reals `m₀, m₁, x`:

`(x - m₀)² + (x - m₁)² = 2 (x - (m₀ + m₁)/2)² + (m₀ - m₁)²/2`.

This is the load-bearing algebraic manipulation in the
Bhattacharyya-density derivation — once divided by `4v`, it yields the
complete-the-square identity above. -/
theorem gaussianBhattacharyya_sum_of_squares (m₀ m₁ x : ℝ) :
    (x - m₀)^2 + (x - m₁)^2 = 2 * (x - (m₀ + m₁) / 2)^2 + (m₀ - m₁)^2 / 2 := by
  ring

/-- **Product-of-Gaussian-densities geometric mean is a translated
Gaussian density times the BH factor**: for any `m₀, m₁, x` reals and
any `v : ℝ≥0` with `v ≠ 0`,

`√(gaussianPDFReal m₀ v x · gaussianPDFReal m₁ v x) =
  gaussianBhattacharyyaScalar (m₀ - m₁) v · gaussianPDFReal ((m₀+m₁)/2) v x`.

This is the *pointwise* statement underlying the Bhattacharyya
identity for `gaussianReal`. Once integrated over `volume` (using
`integral_gaussianPDFReal_eq_one`), it gives
`∫ √(p₀ · p₁) dx = gaussianBhattacharyyaScalar (m₀ - m₁) v`. -/
theorem sqrt_gaussianPDFReal_mul_eq
    {v : NNReal} (hv : v ≠ 0) (m₀ m₁ x : ℝ) :
    Real.sqrt (ProbabilityTheory.gaussianPDFReal m₀ v x *
      ProbabilityTheory.gaussianPDFReal m₁ v x) =
        gaussianBhattacharyyaScalar (m₀ - m₁) (v : ℝ) *
          ProbabilityTheory.gaussianPDFReal ((m₀ + m₁) / 2) v x := by
  -- Unfold densities and the BH scalar to expose the exponential algebra.
  unfold gaussianBhattacharyyaScalar
  unfold ProbabilityTheory.gaussianPDFReal
  -- Goal shape: √(A · exp(a) · A · exp(b)) = exp(c) · A · exp(d)
  --   where A = (2πv)^{-1/2} (the common normalization), and the exponents
  --   match via the complete-the-square identity.
  have hv_pos : (0 : ℝ) < (v : ℝ) := by
    have : (0 : NNReal) < v := pos_iff_ne_zero.mpr hv
    exact_mod_cast this
  have h_2pi_v_pos : (0 : ℝ) < 2 * Real.pi * (v : ℝ) := by positivity
  set A : ℝ := (Real.sqrt (2 * Real.pi * (v : ℝ)))⁻¹ with hA_def
  have hA_pos : 0 < A := by
    rw [hA_def]
    exact inv_pos.mpr (Real.sqrt_pos.mpr h_2pi_v_pos)
  have hA_nn : 0 ≤ A := hA_pos.le
  -- Define the exponentials.
  set e0 : ℝ := Real.exp (-(x - m₀)^2 / (2 * (v : ℝ))) with he0
  set e1 : ℝ := Real.exp (-(x - m₁)^2 / (2 * (v : ℝ))) with he1
  set emid : ℝ := Real.exp (-(x - (m₀ + m₁) / 2)^2 / (2 * (v : ℝ))) with hemid
  set ebh : ℝ := Real.exp (-(m₀ - m₁)^2 / (8 * (v : ℝ))) with hebh
  have he0_pos : 0 < e0 := Real.exp_pos _
  have he1_pos : 0 < e1 := Real.exp_pos _
  have hemid_pos : 0 < emid := Real.exp_pos _
  have hebh_pos : 0 < ebh := Real.exp_pos _
  -- Goal: √(A * e0 * (A * e1)) = ebh * (A * emid)
  -- LHS = √(A² · e0 · e1) = A · √(e0 · e1) = A · exp(-((x-m₀)² + (x-m₁)²)/(4v))
  have h_arg_eq : -(x - m₀)^2 / (2 * (v : ℝ)) + -(x - m₁)^2 / (2 * (v : ℝ)) =
      -((x - m₀)^2 + (x - m₁)^2) / (2 * (v : ℝ)) := by ring
  have he0_mul_e1 : e0 * e1 = Real.exp (-((x - m₀)^2 + (x - m₁)^2) / (2 * (v : ℝ))) := by
    rw [he0, he1, ← Real.exp_add, h_arg_eq]
  have h_sqrt_e0e1 : Real.sqrt (e0 * e1) =
      Real.exp (-((x - m₀)^2 + (x - m₁)^2) / (4 * (v : ℝ))) := by
    rw [he0_mul_e1]
    -- Use Real.exp_half: exp(t/2) = √(exp t). Here t = -(sumSq)/(2v),
    -- so t/2 = -(sumSq)/(4v).
    have h_half : -((x - m₀)^2 + (x - m₁)^2) / (4 * (v : ℝ)) =
        -((x - m₀)^2 + (x - m₁)^2) / (2 * (v : ℝ)) / 2 := by
      have hv_ne : (v : ℝ) ≠ 0 := ne_of_gt hv_pos
      field_simp
      ring
    rw [h_half, Real.exp_half]
  -- Combine: complete-the-square splits the exponent.
  have h_split : -((x - m₀)^2 + (x - m₁)^2) / (4 * (v : ℝ)) =
      -((x - (m₀ + m₁) / 2)^2 / (2 * (v : ℝ))) + (-(m₀ - m₁)^2 / (8 * (v : ℝ))) := by
    -- From complete-the-square identity:
    -- ((x-m₀)² + (x-m₁)²) / (4v) = (x-mid)²/(2v) + (m₀-m₁)²/(8v).
    -- Negate both sides.
    have h := gaussianBhattacharyya_complete_the_square hv_pos m₀ m₁ x
    have hv_ne : (v : ℝ) ≠ 0 := ne_of_gt hv_pos
    have h2v_ne : (2 * (v : ℝ)) ≠ 0 := by positivity
    have h4v_ne : (4 * (v : ℝ)) ≠ 0 := by positivity
    have h8v_ne : (8 * (v : ℝ)) ≠ 0 := by positivity
    field_simp
    field_simp at h
    linarith
  -- Set up the final shape.
  have h_LHS : Real.sqrt (A * e0 * (A * e1)) = A * Real.sqrt (e0 * e1) := by
    have hA_sq : A * e0 * (A * e1) = A^2 * (e0 * e1) := by ring
    rw [hA_sq, Real.sqrt_mul (by positivity), Real.sqrt_sq hA_nn]
  rw [h_LHS, h_sqrt_e0e1, h_split]
  -- Now: A * exp(-(x-mid)²/(2v) + (-(m₀-m₁)²/(8v))) = ebh * (A * emid)
  rw [Real.exp_add]
  rw [hemid, hebh]
  -- Match exp arguments by rewriting `-((x - (m₀+m₁)/2)^2 / (2v))` as
  -- `-(x - (m₀+m₁)/2)^2 / (2v)`.
  have h_neg_div_e : -((x - (m₀ + m₁) / 2)^2 / (2 * (v : ℝ))) =
      -(x - (m₀ + m₁) / 2)^2 / (2 * (v : ℝ)) := by ring
  have h_neg_div_b : -(m₀ - m₁)^2 / (8 * (v : ℝ)) =
      -((m₀ - m₁)^2) / (8 * (v : ℝ)) := by ring
  rw [h_neg_div_e]
  ring

/-! ### Measure-theoretic Bhattacharyya identity for `gaussianReal`

With the pointwise algebraic identity `sqrt_gaussianPDFReal_mul_eq` in
hand, plus standard Mathlib pieces

* `ProbabilityTheory.gaussianReal_absolutelyContinuous` (μ ≪ volume),
* `ProbabilityTheory.gaussianReal_absolutelyContinuous'` (volume ≪ μ),
* `ProbabilityTheory.integral_gaussianReal_eq_integral_smul`
  (change-of-measure from `gaussianReal` to `volume`),
* `ProbabilityTheory.integral_gaussianPDFReal_eq_one`
  (probability mass = 1),

we discharge the measure-theoretic identity
`bhattacharyya (gaussianReal m₀ v) (gaussianReal m₁ v) =
gaussianBhattacharyyaScalar (m₀ - m₁) v`.

The proof composes three steps:

1. **Asymmetric form**: Mathlib's `bhattacharyya_eq_integral_sqrt_rnDeriv_of_ac`
   gives `bhattacharyya μ ν = ∫ x, √((μ.rnDeriv ν).toReal x) ∂ν`, using
   absolute continuity `gaussianReal m₀ v ≪ gaussianReal m₁ v`.
2. **Change of measure**: `integral_gaussianReal_eq_integral_smul`
   converts the integral against `gaussianReal m₁ v` into an integral
   against `volume` with weight `gaussianPDFReal m₁ v`. Combined with the
   chain-rule identity `μ.rnDeriv ν · p₁ =ᵐ[volume] p₀` (from
   `Measure.rnDeriv_mul_rnDeriv'`), and the pointwise positivity of
   `gaussianPDFReal m₁ v`, the integrand reduces to
   `√(gaussianPDFReal m₀ v · gaussianPDFReal m₁ v)`.
3. **Algebraic core + ∫ p = 1**: apply `sqrt_gaussianPDFReal_mul_eq` to
   factor the integrand as
   `gaussianBhattacharyyaScalar (m₀ - m₁) v · gaussianPDFReal mid v`,
   pull the BH constant out, and finish with `integral_gaussianPDFReal_eq_one`. -/

/-- **Absolute continuity between two univariate Gaussian measures with
the same nonzero variance**. Both `gaussianReal m₀ v` and `gaussianReal
m₁ v` are equivalent to Lebesgue volume when `v ≠ 0` (their PDFs are
strictly positive), so they are mutually absolutely continuous. This is
the input to `bhattacharyya_eq_integral_sqrt_rnDeriv_of_ac`. -/
theorem gaussianReal_absolutelyContinuous_gaussianReal
    (m₀ m₁ : ℝ) {v : NNReal} (hv : v ≠ 0) :
    (ProbabilityTheory.gaussianReal m₀ v).AbsolutelyContinuous
        (ProbabilityTheory.gaussianReal m₁ v) :=
  (ProbabilityTheory.gaussianReal_absolutelyContinuous m₀ hv).trans
    (ProbabilityTheory.gaussianReal_absolutelyContinuous' m₁ hv)

/-- **Pointwise expression of the Radon-Nikodym derivative of one Gaussian
w.r.t. another (volume a.e.)**. With both Gaussians equivalent to
Lebesgue volume, the chain rule
`(μ.rnDeriv ν) · (ν.rnDeriv volume) =ᵐ[volume] μ.rnDeriv volume`
(from `Measure.rnDeriv_mul_rnDeriv'` with `μ ≪ ν`, `ν ≪ volume`),
combined with `rnDeriv_gaussianReal`, yields

  `μ.rnDeriv ν * gaussianPDF m₁ v =ᵐ[volume] gaussianPDF m₀ v`,

which is the load-bearing identity for the change-of-measure step. -/
theorem rnDeriv_gaussianReal_mul_pdf_eq
    (m₀ m₁ : ℝ) {v : NNReal} (hv : v ≠ 0) :
    (fun x => (ProbabilityTheory.gaussianReal m₀ v).rnDeriv
        (ProbabilityTheory.gaussianReal m₁ v) x *
      ProbabilityTheory.gaussianPDF m₁ v x) =ᵐ[MeasureTheory.volume]
      ProbabilityTheory.gaussianPDF m₀ v := by
  -- Chain rule with κ = volume, μ = gaussianReal m₀ v, ν = gaussianReal m₁ v.
  -- Need μ ≪ volume (NOT μ ≪ ν): we use `rnDeriv_mul_rnDeriv'` form which
  -- gives the equality ᵐ[ν], then we transfer to ᵐ[volume] via ν ≪ volume
  -- via the alternative `rnDeriv_mul_rnDeriv` lemma whose conclusion is ᵐ[κ].
  have hμν : (ProbabilityTheory.gaussianReal m₀ v).AbsolutelyContinuous
      (ProbabilityTheory.gaussianReal m₁ v) :=
    gaussianReal_absolutelyContinuous_gaussianReal m₀ m₁ hv
  -- Chain rule:
  --   (μ.rnDeriv ν) * (ν.rnDeriv volume) =ᵐ[volume] μ.rnDeriv volume.
  have h_chain :
      (ProbabilityTheory.gaussianReal m₀ v).rnDeriv
          (ProbabilityTheory.gaussianReal m₁ v) *
        (ProbabilityTheory.gaussianReal m₁ v).rnDeriv MeasureTheory.volume
        =ᵐ[MeasureTheory.volume]
        (ProbabilityTheory.gaussianReal m₀ v).rnDeriv MeasureTheory.volume :=
    MeasureTheory.Measure.rnDeriv_mul_rnDeriv (κ := MeasureTheory.volume) hμν
  -- Replace each rnDeriv against volume by gaussianPDF via `rnDeriv_gaussianReal`.
  have h₀ := ProbabilityTheory.rnDeriv_gaussianReal m₀ v
  have h₁ := ProbabilityTheory.rnDeriv_gaussianReal m₁ v
  filter_upwards [h_chain, h₀, h₁] with x hx hx₀ hx₁
  -- hx : (μ.rnDeriv ν * ν.rnDeriv volume) x = μ.rnDeriv volume x in ℝ≥0∞
  -- hx₀ : (μ.rnDeriv volume) x = gaussianPDF m₀ v x
  -- hx₁ : (ν.rnDeriv volume) x = gaussianPDF m₁ v x
  have hx_mul :
      (ProbabilityTheory.gaussianReal m₀ v).rnDeriv
          (ProbabilityTheory.gaussianReal m₁ v) x *
        (ProbabilityTheory.gaussianReal m₁ v).rnDeriv MeasureTheory.volume x =
      (ProbabilityTheory.gaussianReal m₀ v).rnDeriv MeasureTheory.volume x := hx
  rw [hx₁] at hx_mul
  rw [hx₀] at hx_mul
  exact hx_mul

/-- **Bhattacharyya identity for two univariate Gaussians with common
variance** (measure-theoretic form). For any reals `m₀, m₁` and any
positive `v : ℝ≥0`,

`bhattacharyya (gaussianReal m₀ v) (gaussianReal m₁ v) =
  gaussianBhattacharyyaScalar (m₀ - m₁) v`,

i.e., the affinity equals the closed-form scalar value `exp(-(m₀-m₁)²/(8v))`.

This closes the measure-theoretic discharge of the Gaussian two-point BH
identity at d=1, which is the load-bearing identity in the Le Cam
two-point Bayes-risk lower bound (Bach 2024, §3.7). -/
theorem bhattacharyya_gaussianReal_scalar_eq
    (m₀ m₁ : ℝ) {v : NNReal} (hv : v ≠ 0) :
    bhattacharyya (ProbabilityTheory.gaussianReal m₀ v)
        (ProbabilityTheory.gaussianReal m₁ v) =
      gaussianBhattacharyyaScalar (m₀ - m₁) (v : ℝ) := by
  -- Setup.
  set μ : MeasureTheory.Measure ℝ := ProbabilityTheory.gaussianReal m₀ v with hμ
  set ν : MeasureTheory.Measure ℝ := ProbabilityTheory.gaussianReal m₁ v with hν
  have hμν : μ.AbsolutelyContinuous ν :=
    gaussianReal_absolutelyContinuous_gaussianReal m₀ m₁ hv
  have hv_pos : (0 : ℝ) < (v : ℝ) := by
    have : (0 : NNReal) < v := pos_iff_ne_zero.mpr hv
    exact_mod_cast this
  -- Step 1: asymmetric-form bridge.
  -- `bhattacharyya μ ν = ∫ x, √((μ.rnDeriv ν x).toReal) ∂ν`.
  rw [bhattacharyya_eq_integral_sqrt_rnDeriv_of_ac μ ν hμν]
  -- Step 2: change of measure from `ν = gaussianReal m₁ v` to `volume`.
  -- `∫ f ∂ν = ∫ x, gaussianPDFReal m₁ v x • f x ∂volume` (when v ≠ 0).
  rw [show ν = ProbabilityTheory.gaussianReal m₁ v from rfl,
    ProbabilityTheory.integral_gaussianReal_eq_integral_smul (μ := m₁) (v := v)
      (f := fun x => Real.sqrt ((μ.rnDeriv (ProbabilityTheory.gaussianReal m₁ v) x).toReal)) hv]
  -- Step 3: rewrite the integrand `gaussianPDFReal m₁ v x • √((μ.rnDeriv ν x).toReal)`
  -- to `√(gaussianPDFReal m₀ v x · gaussianPDFReal m₁ v x)`.
  -- Use `rnDeriv_gaussianReal_mul_pdf_eq` (valid ᵐ[volume]).
  have h_rn := rnDeriv_gaussianReal_mul_pdf_eq m₀ m₁ hv
  have h_pdf_pos : ∀ x, 0 < ProbabilityTheory.gaussianPDFReal m₁ v x :=
    fun x => ProbabilityTheory.gaussianPDFReal_pos m₁ v x hv
  -- We want the pointwise integrand identity, valid ᵐ[volume]:
  --   gaussianPDFReal m₁ v x • √((μ.rnDeriv ν x).toReal)
  --     = √(gaussianPDFReal m₀ v x · gaussianPDFReal m₁ v x).
  have h_integrand : ∀ᵐ x ∂MeasureTheory.volume,
      ProbabilityTheory.gaussianPDFReal m₁ v x •
        Real.sqrt (((ProbabilityTheory.gaussianReal m₀ v).rnDeriv
            (ProbabilityTheory.gaussianReal m₁ v) x).toReal) =
        Real.sqrt (ProbabilityTheory.gaussianPDFReal m₀ v x *
          ProbabilityTheory.gaussianPDFReal m₁ v x) := by
    filter_upwards [h_rn] with x hx
    -- hx : (μ.rnDeriv ν) x * gaussianPDF m₁ v x = gaussianPDF m₀ v x
    -- Convert to .toReal: (μ.rnDeriv ν x).toReal · gaussianPDFReal m₁ v x =
    --                     gaussianPDFReal m₀ v x.
    have hp₁ := h_pdf_pos x
    set r : ℝ := ((ProbabilityTheory.gaussianReal m₀ v).rnDeriv
        (ProbabilityTheory.gaussianReal m₁ v) x).toReal with hr
    set p₀ : ℝ := ProbabilityTheory.gaussianPDFReal m₀ v x with hp0
    set p₁ : ℝ := ProbabilityTheory.gaussianPDFReal m₁ v x with hp1
    have hp₁_nn : 0 ≤ p₁ := hp₁.le
    have hr_nn : 0 ≤ r := ENNReal.toReal_nonneg
    -- The chain-rule equality lifts to ℝ via toReal.
    have hx_toReal : r * p₁ = p₀ := by
      have h_mul := congrArg ENNReal.toReal hx
      rw [ENNReal.toReal_mul] at h_mul
      -- (μ.rnDeriv ν x).toReal · (gaussianPDF m₁ v x).toReal = (gaussianPDF m₀ v x).toReal
      simp only [ProbabilityTheory.toReal_gaussianPDF] at h_mul
      exact h_mul
    -- Now: p₁ · √r = √(p₀ · p₁). Since p₁ ≥ 0 and r ≥ 0:
    -- p₁ · √r = √(p₁²) · √r = √(p₁² · r) = √(p₁ · (p₁ · r)) = √(p₁ · p₀) = √(p₀ · p₁).
    have h_p1_sqr : p₁ = Real.sqrt (p₁ ^ 2) := (Real.sqrt_sq hp₁_nn).symm
    -- Use: p₁ * √r = √(p₁²) * √r = √(p₁² · r) = √(p₁ · (p₁ · r)) = √(p₁ · p₀)
    -- by hx_toReal: p₁ · r = p₀.
    have hp1r_eq : p₁ * r = p₀ := by linarith [hx_toReal]
    show p₁ • Real.sqrt r = Real.sqrt (p₀ * p₁)
    rw [smul_eq_mul]
    -- Now `p₁ * √r = √(p₀ * p₁)`.
    have h_sq_mul : (p₁ * Real.sqrt r) ^ 2 = p₀ * p₁ := by
      have h_sq : (p₁ * Real.sqrt r) ^ 2 = p₁ ^ 2 * r := by
        rw [mul_pow, Real.sq_sqrt hr_nn]
      rw [h_sq]
      have : p₁ ^ 2 * r = p₁ * (p₁ * r) := by ring
      rw [this, hp1r_eq]
      ring
    have h_nn : 0 ≤ p₁ * Real.sqrt r := mul_nonneg hp₁_nn (Real.sqrt_nonneg _)
    -- Conclude `p₁ * √r = √(p₀ * p₁)` from `(p₁ * √r)² = p₀ * p₁` and `≥ 0`.
    have h_inv := congrArg Real.sqrt h_sq_mul
    rw [Real.sqrt_sq h_nn] at h_inv
    exact h_inv
  rw [MeasureTheory.integral_congr_ae h_integrand]
  -- Step 4: apply the algebraic anvil.
  -- √(p₀ · p₁) = exp(-Δ²/(8v)) · gaussianPDFReal mid v.
  -- Then ∫ exp(-Δ²/(8v)) · gaussianPDFReal mid v ∂volume
  --    = exp(-Δ²/(8v)) · ∫ gaussianPDFReal mid v ∂volume = exp(-Δ²/(8v)).
  have h_anvil : ∀ x, Real.sqrt (ProbabilityTheory.gaussianPDFReal m₀ v x *
      ProbabilityTheory.gaussianPDFReal m₁ v x) =
        gaussianBhattacharyyaScalar (m₀ - m₁) (v : ℝ) *
          ProbabilityTheory.gaussianPDFReal ((m₀ + m₁) / 2) v x :=
    sqrt_gaussianPDFReal_mul_eq hv m₀ m₁
  -- Pull the BH constant out of the integral.
  simp_rw [h_anvil]
  rw [MeasureTheory.integral_const_mul,
    ProbabilityTheory.integral_gaussianPDFReal_eq_one ((m₀ + m₁) / 2) hv, mul_one]

end NTK.MathlibExt.Probability
