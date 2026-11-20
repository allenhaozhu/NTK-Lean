/-
Copyright (c) 2026 Hao Zhu. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Hao Zhu
-/
import NTK.MathlibExt.Calculus.FullNetworkSupNormHessianLowerBound
import NTK.MathlibExt.Probability.NTKAntisymmetricInit
import Mathlib.Probability.Moments.SubGaussian
import Mathlib.MeasureTheory.Integral.Pi

/-!
# The sup-norm Hessian lower bound at random initialisation, with high probability

We work in the initialisation model of the end-to-end theorem
(`fullNet_gradient_flow_lazy_training_whp_exists_uniform`): `k` iid pairs
`ω i = (w_i, b_i) ∼ ν` (a probability measure on `ℝ^d × ℝ`), sampled under
`Measure.pi (fun _ : Fin k => ν)`, and the paired (antisymmetric) network of
width `m = k + k` with parameter `antisymInitParam ω` and frozen biases
`antisymInitBias ω`. Each pair contributes two identical summands
`deriv tanh (⟪w_i, x⟫ + b_i)` to the deterministic lower bound
`fullNet_supNorm_hessian_lower_bound_general`, so there are `k` independent
`[0,1]`-valued summands and Hoeffding gives a tail `exp (-2 k t²)`.

## Main definitions

* `tanhInitMean ν x` — `μ = ∫ deriv tanh (⟪w, x⟫ + b) dν(w, b)`.

## Main results

* `tanhInitMean_pos` — `0 < μ` for every probability law `ν`.
* `fullNet_tanh_supNorm_hessian_lower_bound_init_whp` —
  `P(‖D²f(θ₀)‖ < √m ‖x‖ (μ - t)) ≤ exp (-2 k t²)`.
* `not_hHess_tanh_supNorm_init_whp` — if `L₀ < m ‖x‖ (μ - t)`, then
  `P(‖D²f(θ₀)‖ ≤ L₀ / √m) ≤ exp (-2 k t²)`: the sup-norm hypothesis `hHess`
  (which in particular constrains `D²f` at `θ₀`) fails with high probability
  unless `L₀` grows linearly in the width.
-/

open MeasureTheory BigOperators Real

namespace ProbabilityTheory

variable {d : ℕ}

/-- The per-pair tanh-derivative summand `deriv tanh (⟪w, x⟫ + b)`. -/
noncomputable def tanhInitSummand (x : EuclideanSpace ℝ (Fin d))
    (p : EuclideanSpace ℝ (Fin d) × ℝ) : ℝ :=
  deriv Real.tanh (inner ℝ p.1 x + p.2)

/-- Population mean of the summand, `μ = ∫ deriv tanh (⟪w, x⟫ + b) dν`. -/
noncomputable def tanhInitMean (ν : Measure (EuclideanSpace ℝ (Fin d) × ℝ))
    (x : EuclideanSpace ℝ (Fin d)) : ℝ :=
  ∫ p, tanhInitSummand x p ∂ν

theorem continuous_tanhInitSummand (x : EuclideanSpace ℝ (Fin d)) :
    Continuous (tanhInitSummand x) := by
  have hc : Continuous (deriv Real.tanh) := by
    rw [NTK.Tanh.deriv_tanh]
    exact continuous_const.sub (NTK.Tanh.differentiable_tanh.continuous.pow 2)
  unfold tanhInitSummand
  exact hc.comp ((continuous_fst.inner continuous_const).add continuous_snd)

theorem tanhInitSummand_pos (x : EuclideanSpace ℝ (Fin d))
    (p : EuclideanSpace ℝ (Fin d) × ℝ) : 0 < tanhInitSummand x p := by
  unfold tanhInitSummand
  rw [NTK.Tanh.deriv_tanh]
  have := NTK.Tanh.tanh_sq_lt_one (inner ℝ p.1 x + p.2)
  linarith

theorem tanhInitSummand_le_one (x : EuclideanSpace ℝ (Fin d))
    (p : EuclideanSpace ℝ (Fin d) × ℝ) : tanhInitSummand x p ≤ 1 :=
  (le_abs_self _).trans (NTK.Tanh.abs_deriv_tanh_le_one _)

theorem integrable_tanhInitSummand (ν : Measure (EuclideanSpace ℝ (Fin d) × ℝ))
    [IsProbabilityMeasure ν] (x : EuclideanSpace ℝ (Fin d)) :
    Integrable (tanhInitSummand x) ν :=
  Integrable.of_mem_Icc 0 1 (continuous_tanhInitSummand x).measurable.aemeasurable
    (Filter.Eventually.of_forall fun p =>
      ⟨(tanhInitSummand_pos x p).le, tanhInitSummand_le_one x p⟩)

/-- **Positivity of the mean.** For every probability law `ν` of `(w, b)` and
every `x`, `0 < ∫ deriv tanh (⟪w, x⟫ + b) dν`. -/
theorem tanhInitMean_pos (ν : Measure (EuclideanSpace ℝ (Fin d) × ℝ))
    [IsProbabilityMeasure ν] (x : EuclideanSpace ℝ (Fin d)) :
    0 < tanhInitMean ν x := by
  unfold tanhInitMean
  rw [integral_pos_iff_support_of_nonneg (fun p => (tanhInitSummand_pos x p).le)
    (integrable_tanhInitSummand ν x)]
  have : Function.support (tanhInitSummand x) = Set.univ :=
    Set.eq_univ_of_forall fun p => (tanhInitSummand_pos x p).ne'
  rw [this, measure_univ]
  exact one_pos

theorem tanhInitMean_le_one (ν : Measure (EuclideanSpace ℝ (Fin d) × ℝ))
    [IsProbabilityMeasure ν] (x : EuclideanSpace ℝ (Fin d)) :
    tanhInitMean ν x ≤ 1 := by
  unfold tanhInitMean
  calc ∫ p, tanhInitSummand x p ∂ν ≤ ∫ _p, (1 : ℝ) ∂ν :=
        integral_mono (integrable_tanhInitSummand ν x) (integrable_const _)
          (tanhInitSummand_le_one x)
    _ = 1 := by simp

/-- Under the paired initialisation, the tanh-derivative sum of the doubled
network is twice the sum over the `k` sampled pairs. -/
theorem sum_abs_deriv_tanh_antisymInit {k : ℕ}
    (ω : Fin k → EuclideanSpace ℝ (Fin d) × ℝ) (x : EuclideanSpace ℝ (Fin d)) :
    ∑ j : Fin (k + k), |deriv Real.tanh
        (inner ℝ ((antisymInitParam ω).2 j) x + antisymInitBias ω j)| =
      2 * ∑ i : Fin k, tanhInitSummand x (ω i) := by
  rw [Fin.sum_univ_add]
  simp only [antisymInitParam, antisymInitBias, Fin.append_left, Fin.append_right]
  have h : ∀ i : Fin k, |deriv Real.tanh (inner ℝ (ω i).1 x + (ω i).2)| =
      tanhInitSummand x (ω i) := fun i => abs_of_pos (tanhInitSummand_pos x (ω i))
  simp only [h]
  ring

/-- **Sup-norm Hessian lower bound at random initialisation, w.h.p.**

In the paired-initialisation model of the end-to-end theorem (`k` iid pairs
`(w_i, b_i) ∼ ν`, width `m = k + k`, frozen biases `antisymInitBias ω`), for a
fixed input `x ≠ 0` and every `t > 0`,
`P(‖D²_θ f(θ₀(ω), x)‖ < √m ‖x‖ (μ - t)) ≤ exp (-2 k t²)`
with `μ = tanhInitMean ν x > 0`. -/
theorem fullNet_tanh_supNorm_hessian_lower_bound_init_whp {k : ℕ}
    (ν : Measure (EuclideanSpace ℝ (Fin d) × ℝ)) [IsProbabilityMeasure ν]
    (x : EuclideanSpace ℝ (Fin d)) (hx : x ≠ 0) {t : ℝ} (ht : 0 < t) :
    (Measure.pi (fun _ : Fin k => ν)).real
      {ω | ‖iteratedFDeriv ℝ 2
          (fun θ' : Param d (k + k) => fullNet Real.tanh (antisymInitBias ω) θ' x)
          (antisymInitParam ω)‖ <
        Real.sqrt ((k + k : ℕ) : ℝ) * ‖x‖ * (tanhInitMean ν x - t)} ≤
      Real.exp (-2 * k * t ^ 2) := by
  classical
  set P := Measure.pi (fun _ : Fin k => ν)
  set μ := tanhInitMean ν x
  set g := tanhInitSummand x
  have hgm : Measurable g := (continuous_tanhInitSummand x).measurable
  -- Centred, negated summands `X i ω = μ - g (ω i)`.
  set X : Fin k → (Fin k → EuclideanSpace ℝ (Fin d) × ℝ) → ℝ :=
    fun i ω => μ - g (ω i) with hX
  have hind : iIndepFun X P :=
    iIndepFun_pi (X := fun _ (p : EuclideanSpace ℝ (Fin d) × ℝ) => μ - g p)
      (fun _ => (measurable_const.sub hgm).aemeasurable)
  have hsub : ∀ i ∈ (Finset.univ : Finset (Fin k)),
      HasSubgaussianMGF (X i) ((‖(0 : ℝ) - (-1)‖₊ / 2) ^ 2) P := by
    intro i _
    have hmeas : AEMeasurable (fun ω : Fin k → EuclideanSpace ℝ (Fin d) × ℝ => -g (ω i)) P :=
      (hgm.comp (measurable_pi_apply i)).neg.aemeasurable
    have h := hasSubgaussianMGF_of_mem_Icc (μ := P) (a := -1) (b := 0) hmeas
      (Filter.Eventually.of_forall fun ω =>
        ⟨by have := tanhInitSummand_le_one x (ω i); simp only [g] at *; linarith,
         by have := tanhInitSummand_pos x (ω i); simp only [g] at *; linarith⟩)
    have hint : P[fun ω : Fin k → EuclideanSpace ℝ (Fin d) × ℝ => -g (ω i)] = -μ := by
      rw [integral_neg]
      congr 1
      exact integral_comp_eval (μ := fun _ : Fin k => ν) (f := g) hgm.aestronglyMeasurable
    rw [hint] at h
    convert h using 1
    funext ω
    simp only [hX]
    ring
  have hH := HasSubgaussianMGF.measure_sum_ge_le_of_iIndepFun hind hsub
    (mul_nonneg (Nat.cast_nonneg k) ht.le)
  -- The bad event lies inside the Hoeffding event.
  have hincl : {ω | ‖iteratedFDeriv ℝ 2
          (fun θ' : Param d (k + k) => fullNet Real.tanh (antisymInitBias ω) θ' x)
          (antisymInitParam ω)‖ <
        Real.sqrt ((k + k : ℕ) : ℝ) * ‖x‖ * (μ - t)} ⊆
      {ω | (k : ℝ) * t ≤ ∑ i ∈ Finset.univ, X i ω} := by
    intro ω hω
    simp only [Set.mem_setOf_eq] at hω ⊢
    have hlow := fullNet_supNorm_hessian_lower_bound_general Real.tanh
      NTK.Tanh.contDiff_two_tanh (antisymInitBias ω) (antisymInitParam ω) x hx
    rw [sum_abs_deriv_tanh_antisymInit] at hlow
    have hlt := hlow.trans_lt hω
    set s := Real.sqrt ((k + k : ℕ) : ℝ)
    have hs0 : 0 ≤ s := Real.sqrt_nonneg _
    have hss : s * s = 2 * (k : ℝ) := by
      rw [Real.mul_self_sqrt (Nat.cast_nonneg _)]; push_cast; ring
    have hxpos : 0 < ‖x‖ := norm_pos_iff.mpr hx
    have hspos : 0 < s := by
      rcases hs0.lt_or_eq with h | h
      · exact h
      · exfalso
        rw [← h] at hlt
        simp only [div_zero, zero_mul] at hlt
        exact lt_irrefl _ hlt
    have hS : ∑ i : Fin k, X i ω = (k : ℝ) * μ - ∑ i : Fin k, g (ω i) := by
      simp only [hX, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ,
        Fintype.card_fin, nsmul_eq_mul]
    rw [hS]
    -- multiply `hlt` by `s`, then cancel `‖x‖`
    have h1 : ‖x‖ * (2 * ∑ i : Fin k, g (ω i)) < s * s * ‖x‖ * (μ - t) := by
      calc ‖x‖ * (2 * ∑ i : Fin k, g (ω i))
          = s * (‖x‖ * (2 * ∑ i : Fin k, g (ω i)) / s) := by field_simp
        _ < s * (s * ‖x‖ * (μ - t)) := by
            have e : ‖x‖ / s * (2 * ∑ i : Fin k, g (ω i)) =
                ‖x‖ * (2 * ∑ i : Fin k, g (ω i)) / s := by ring
            rw [← e]; exact mul_lt_mul_of_pos_left hlt hspos
        _ = s * s * ‖x‖ * (μ - t) := by ring
    rw [hss] at h1
    have h2 : 2 * ∑ i : Fin k, g (ω i) < 2 * (k : ℝ) * (μ - t) := by
      have : ‖x‖ * (2 * ∑ i : Fin k, g (ω i)) < ‖x‖ * (2 * (k : ℝ) * (μ - t)) := by
        linarith
      exact lt_of_mul_lt_mul_left this hxpos.le
    linarith
  calc P.real _ ≤ P.real {ω | (k : ℝ) * t ≤ ∑ i ∈ Finset.univ, X i ω} :=
        measureReal_mono hincl
    _ ≤ _ := hH
    _ = Real.exp (-2 * k * t ^ 2) := by
        congr 1
        simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        norm_num
        rcases Nat.eq_zero_or_pos k with hk | hk
        · subst hk; simp
        · have hk' : (k : ℝ) ≠ 0 := by exact_mod_cast hk.ne'
          field_simp
          ring

/-- **`hHess` fails at initialisation, w.h.p.** If `L₀ < m ‖x‖ (μ - t)` with
`m = k + k`, then `P(‖D²_θ f(θ₀(ω), x)‖ ≤ L₀ / √m) ≤ exp (-2 k t²)`. Since
`θ₀` lies on every segment from `θ₀`, the sup-norm hypothesis `hHess` of
`ChizatBachAnalytical` fails with probability at least `1 - exp (-2 k t²)`
unless `L₀` grows linearly in the width. -/
theorem not_hHess_tanh_supNorm_init_whp {k : ℕ}
    (ν : Measure (EuclideanSpace ℝ (Fin d) × ℝ)) [IsProbabilityMeasure ν]
    (x : EuclideanSpace ℝ (Fin d)) (hx : x ≠ 0) {t : ℝ} (ht : 0 < t) {L₀ : ℝ}
    (hL : L₀ < ((k + k : ℕ) : ℝ) * ‖x‖ * (tanhInitMean ν x - t)) :
    (Measure.pi (fun _ : Fin k => ν)).real
      {ω | ‖iteratedFDeriv ℝ 2
          (fun θ' : Param d (k + k) => fullNet Real.tanh (antisymInitBias ω) θ' x)
          (antisymInitParam ω)‖ ≤ L₀ / Real.sqrt ((k + k : ℕ) : ℝ)} ≤
      Real.exp (-2 * k * t ^ 2) := by
  rcases Nat.eq_zero_or_pos k with hk | hk
  · subst hk
    simp only [CharP.cast_eq_zero, mul_zero, zero_mul, Real.exp_zero]
    exact measureReal_le_one
  refine le_trans (measureReal_mono ?_) (fullNet_tanh_supNorm_hessian_lower_bound_init_whp
    ν x hx ht)
  intro ω hω
  simp only [Set.mem_setOf_eq] at hω ⊢
  refine hω.trans_lt ?_
  set s := Real.sqrt ((k + k : ℕ) : ℝ)
  have hss : s * s = ((k + k : ℕ) : ℝ) := Real.mul_self_sqrt (Nat.cast_nonneg _)
  have hs : 0 < s := Real.sqrt_pos.mpr (by exact_mod_cast Nat.add_pos_left hk k)
  rw [div_lt_iff₀ hs]
  calc L₀ < ((k + k : ℕ) : ℝ) * ‖x‖ * (tanhInitMean ν x - t) := hL
    _ = s * ‖x‖ * (tanhInitMean ν x - t) * s := by rw [← hss]; ring

end ProbabilityTheory
