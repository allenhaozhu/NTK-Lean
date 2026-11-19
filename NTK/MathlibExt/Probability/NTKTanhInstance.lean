/-
Copyright (c) 2026 Hao Zhu. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Hao Zhu
-/
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import NTK.MathlibExt.Probability.NTKLazyTrainingWhpExists

/-!
# `tanh` satisfies the hypotheses of the end-to-end lazy-training theorem

The paper uses `σ = tanh` as the running example of every formal result.
This file proves, in Lean, that `Real.tanh` meets the activation hypotheses of

* the end-to-end theorem
  `ProbabilityTheory.fullNet_gradient_flow_lazy_training_whp_exists_uniform`
  (`σ` differentiable, `|σ| ≤ 1`, `|σ'| ≤ 1`, `σ'` is `1`-Lipschitz), and
* the `L²` linearisation results (`σ ∈ C²`, `|σ'| ≤ 1`, `|σ''| ≤ 1`),

and instantiates the end-to-end theorem at `σ = tanh` with `M = M' = 1`,
`Lip(σ') ≤ 1`.  Pinned Mathlib has no derivative lemma for `Real.tanh`, so we
go through `tanh = sinh / cosh`.

## Main results

* `NTK.Tanh.hasDerivAt_tanh` : `tanh' x = 1 - tanh x ^ 2`.
* `NTK.Tanh.deriv_tanh`, `NTK.Tanh.differentiable_tanh`.
* `NTK.Tanh.abs_tanh_le_one`, `NTK.Tanh.abs_deriv_tanh_le_one`.
* `NTK.Tanh.lipschitzWith_deriv_tanh` : `deriv tanh` is `1`-Lipschitz.
* `NTK.Tanh.contDiff_two_tanh`, `NTK.Tanh.abs_iteratedDeriv_two_tanh_le_one`.
* `ProbabilityTheory.fullNet_gradient_flow_lazy_training_whp_exists_uniform_tanh`.

The remaining hypotheses of the end-to-end theorem (the data assumption
`hpop : λ₀ • 1 ≤ populationFullNTK tanh (deriv tanh) xs ν` and the explicit
width conditions) are *not* discharged here; they stay explicit.
-/

open Real

namespace NTK.Tanh

/-- Derivative of `tanh`: `tanh' x = 1 - tanh x ^ 2`. -/
theorem hasDerivAt_tanh (x : ℝ) : HasDerivAt Real.tanh (1 - Real.tanh x ^ 2) x := by
  have hc : cosh x ≠ 0 := (cosh_pos x).ne'
  have h := (hasDerivAt_sinh x).div (hasDerivAt_cosh x) hc
  have heq : Real.tanh = fun y => sinh y / cosh y := funext tanh_eq_sinh_div_cosh
  rw [heq]
  convert h using 1
  · show 1 - (sinh x / cosh x) ^ 2 = (cosh x * cosh x - sinh x * sinh x) / cosh x ^ 2
    rw [div_pow, eq_div_iff (pow_ne_zero 2 hc), sub_mul, div_mul_cancel₀ _ (pow_ne_zero 2 hc)]
    ring

theorem deriv_tanh : deriv Real.tanh = fun x => 1 - Real.tanh x ^ 2 :=
  funext fun x => (hasDerivAt_tanh x).deriv

theorem differentiable_tanh : Differentiable ℝ Real.tanh :=
  fun x => (hasDerivAt_tanh x).differentiableAt

theorem abs_tanh_le_one (z : ℝ) : |Real.tanh z| ≤ 1 := (abs_tanh_lt_one z).le

theorem tanh_sq_lt_one (z : ℝ) : Real.tanh z ^ 2 < 1 := by
  have h1 := tanh_lt_one z
  have h2 := neg_one_lt_tanh z
  nlinarith

theorem abs_deriv_tanh_le_one (z : ℝ) : |deriv Real.tanh z| ≤ 1 := by
  rw [deriv_tanh]
  have h := tanh_sq_lt_one z
  have h0 : 0 ≤ Real.tanh z ^ 2 := sq_nonneg _
  rw [abs_le]
  constructor <;> linarith

/-- Derivative of `σ' = 1 - tanh²`. -/
theorem hasDerivAt_deriv_tanh (x : ℝ) :
    HasDerivAt (deriv Real.tanh) (-(2 * Real.tanh x * (1 - Real.tanh x ^ 2))) x := by
  rw [deriv_tanh]
  have h := ((hasDerivAt_tanh x).pow 2).const_sub 1
  convert h using 1
  push_cast
  ring

/-- `|2 t (1 - t²)| ≤ 1` for `-1 < t < 1` (the sharp constant is `4/(3√3)`). -/
theorem abs_two_mul_one_sub_sq_le_one {t : ℝ} (h1 : t < 1) (h2 : -1 < t) :
    |2 * t * (1 - t ^ 2)| ≤ 1 := by
  rw [abs_le]
  constructor
  · nlinarith [mul_nonneg (by linarith : (0 : ℝ) ≤ 1 + t) (sq_nonneg (t + 1 / 2)),
      sq_nonneg (t + 5 / 8), sq_nonneg (t - 1 / 2)]
  · nlinarith [mul_nonneg (by linarith : (0 : ℝ) ≤ 1 - t) (sq_nonneg (t - 1 / 2)),
      sq_nonneg (t - 5 / 8), sq_nonneg (t + 1 / 2)]

theorem abs_deriv_deriv_tanh_le_one (x : ℝ) : |deriv (deriv Real.tanh) x| ≤ 1 := by
  rw [(hasDerivAt_deriv_tanh x).deriv, abs_neg]
  exact abs_two_mul_one_sub_sq_le_one (tanh_lt_one x) (neg_one_lt_tanh x)

/-- `deriv tanh` is `1`-Lipschitz. -/
theorem lipschitzWith_deriv_tanh : LipschitzWith 1 (deriv Real.tanh) := by
  refine lipschitzWith_of_nnnorm_deriv_le
    (fun x => (hasDerivAt_deriv_tanh x).differentiableAt) fun x => ?_
  rw [← NNReal.coe_le_coe, coe_nnnorm, Real.norm_eq_abs, NNReal.coe_one]
  exact abs_deriv_deriv_tanh_le_one x

/-- `tanh` is `C²` (indeed `C^∞`). -/
theorem contDiff_two_tanh : ContDiff ℝ 2 Real.tanh := by
  have heq : Real.tanh = fun y => sinh y / cosh y := funext tanh_eq_sinh_div_cosh
  rw [heq]
  exact contDiff_sinh.div contDiff_cosh fun x => (cosh_pos x).ne'

theorem abs_iteratedDeriv_two_tanh_le_one (x : ℝ) : |iteratedDeriv 2 Real.tanh x| ≤ 1 := by
  rw [iteratedDeriv_succ, iteratedDeriv_one]
  exact abs_deriv_deriv_tanh_le_one x

end NTK.Tanh

namespace ProbabilityTheory

open MeasureTheory Matrix Set
open scoped MatrixOrder Matrix.Norms.L2Operator

variable {d : ℕ}

/-- **End-to-end lazy training for `σ = tanh`.** The instance of
`fullNet_gradient_flow_lazy_training_whp_exists_uniform` with `σ = tanh`,
`M = M' = 1` and `Lip(σ') ≤ 1`; all activation hypotheses are discharged by
the lemmas above.  The data assumption `hpop` and the width conditions remain
explicit hypotheses. -/
theorem fullNet_gradient_flow_lazy_training_whp_exists_uniform_tanh
    {n k : ℕ} [Nonempty (Fin n)] (hk : 0 < k)
    (y : Fin n → ℝ) (xs : Fin n → EuclideanSpace ℝ (Fin d))
    {X : ℝ} (hX_pos : 0 < X) (hX : ∀ i, ‖xs i‖ ≤ X)
    {ν : Measure (EuclideanSpace ℝ (Fin d) × ℝ)} [IsProbabilityMeasure ν]
    {lam₀ : ℝ} (hlam : 0 < lam₀)
    (hpop : lam₀ • (1 : Matrix (Fin n) (Fin n) ℝ) ≤
      populationFullNTK Real.tanh (deriv Real.tanh) xs ν)
    {δ : ℝ} (hδ : 0 < δ)
    (hWσ : ntkBernsteinWidth n (1 ^ 2) (lam₀ / 4) δ ≤ k)
    (hWσ' : ntkBernsteinWidth n (1 ^ 2 * X ^ 2) (lam₀ / 4) δ ≤ k)
    (hW₁ : gfMovementBound n (k + k) (lam₀ / 2) 1 1 X
      ‖(EuclideanSpace.equiv (Fin n) ℝ).symm y‖ < 1)
    (hW₂ : (n : ℝ) * gfDriftConst 1 1 (1 : NNReal) X *
      gfMovementBound n (k + k) (lam₀ / 2) 1 1 X
        ‖(EuclideanSpace.equiv (Fin n) ℝ).symm y‖ < lam₀ / 4) :
    ∃ G : Set (Fin k → EuclideanSpace ℝ (Fin d) × ℝ), MeasurableSet G ∧
      1 - δ ≤ (Measure.pi (fun _ : Fin k => ν)).real G ∧
      ∀ ω ∈ G, ∀ T : ℝ,
        (∃ θ : ℝ → Param d (k + k), θ 0 = antisymInitParam ω ∧ ContinuousOn θ (Icc 0 T) ∧
          ∀ t ∈ Ico 0 T, HasDerivWithinAt θ
            (gfFieldFullNet Real.tanh (antisymInitBias ω) y xs (θ t)) (Ici t) t) ∧
        (∀ θ θ' : ℝ → Param d (k + k), θ 0 = antisymInitParam ω →
          θ' 0 = antisymInitParam ω → ContinuousOn θ (Icc 0 T) →
          ContinuousOn θ' (Icc 0 T) →
          (∀ t ∈ Ico 0 T, HasDerivWithinAt θ
            (gfFieldFullNet Real.tanh (antisymInitBias ω) y xs (θ t)) (Ici t) t) →
          (∀ t ∈ Ico 0 T, HasDerivWithinAt θ'
            (gfFieldFullNet Real.tanh (antisymInitBias ω) y xs (θ' t)) (Ici t) t) →
          EqOn θ θ' (Icc 0 T)) ∧
        (∀ θ : ℝ → Param d (k + k), θ 0 = antisymInitParam ω → ContinuousOn θ (Icc 0 T) →
          (∀ t ∈ Ico 0 T, HasDerivWithinAt θ
            (gfFieldFullNet Real.tanh (antisymInitBias ω) y xs (θ t)) (Ici t) t) →
          ∀ t ∈ Icc 0 T,
            ‖residualFullNet Real.tanh (antisymInitBias ω) y xs (θ t)‖ ^ 2 ≤
              ‖(EuclideanSpace.equiv (Fin n) ℝ).symm y‖ ^ 2 *
                Real.exp (-(lam₀ / 2 * t))) :=
  fullNet_gradient_flow_lazy_training_whp_exists_uniform hk Real.tanh
    NTK.Tanh.differentiable_tanh one_pos one_pos NTK.Tanh.abs_tanh_le_one
    NTK.Tanh.abs_deriv_tanh_le_one NTK.Tanh.lipschitzWith_deriv_tanh y xs hX_pos hX hlam hpop
    hδ hWσ hWσ' hW₁ hW₂

end ProbabilityTheory
