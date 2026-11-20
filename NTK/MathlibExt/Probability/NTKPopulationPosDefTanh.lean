/-
Copyright (c) 2026 Hao Zhu. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Hao Zhu
-/
import Mathlib.Analysis.Matrix.Order
import Mathlib.Analysis.Matrix.HermitianFunctionalCalculus
import Mathlib.Analysis.CStarAlgebra.ContinuousFunctionalCalculus.Order
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Data.Real.Sign
import Mathlib.MeasureTheory.Measure.Lebesgue.EqHaar
import Mathlib.MeasureTheory.Measure.OpenPos
import Mathlib.MeasureTheory.Constructions.Pi
import Mathlib.Probability.Distributions.Gaussian.Real
import NTK.MathlibExt.Probability.NTKTanhInstance

/-!
# Positive definiteness of the population full NTK for `σ = tanh`

This file discharges the data hypothesis

    `hpop : lam₀ • 1 ≤ populationFullNTK Real.tanh (deriv Real.tanh) xs ν`

of the end-to-end lazy-training theorem
`ProbabilityTheory.fullNet_gradient_flow_lazy_training_whp_exists_uniform_tanh`
for **pairwise distinct** inputs `xs` and **any** weight/bias law `ν` on
`EuclideanSpace ℝ (Fin d) × ℝ` with full support (`ν.IsOpenPosMeasure`).

## Proof

* The `σ'`-block `E[σ'(z_a) σ'(z_b)] ⟨x_a, x_b⟩` is positive semidefinite: its
  quadratic form is `∫ ‖∑_a c_a σ'(z_a) x_a‖² dν ≥ 0`.
* The `σ`-block quadratic form is `∫ (∑_a c_a tanh(⟨w, x_a⟩ + b))² dν(w, b)`.
  If it vanishes, the continuous nonnegative integrand vanishes `ν`-a.e., hence
  everywhere (full support).
* If `∑_a c_a tanh(⟨w, x_a⟩ + b) = 0` for all `(w, b)` and the `x_a` are distinct,
  then `c = 0`: choose `u` with `⟨u, x_a⟩` pairwise distinct (the bad set is a
  finite union of proper hyperplanes, which is Haar-null), put `w = r u`,
  `b = -r β` and let `r → ∞`; since `tanh (r t) → sign t`, we get
  `∑_a c_a sign(⟨u, x_a⟩ - β) = 0` for all `β`, and comparing `β` just below and
  just above `⟨u, x_a⟩` yields `2 c_a = 0`.
* A positive definite finite matrix dominates `lam₀ • 1` for some `lam₀ > 0`
  (minimum of the spectrum).

## Remarks

* The results give **existence** of `lam₀ > 0`; no computable value is produced.
* A random bias with full support is essential: with zero bias, `tanh` is odd and
  `tanh'` is even, so for inputs `x_1 = x`, `x_2 = -x` the vector `c = (1, 1)` lies in
  the kernel of both blocks and the full population NTK is singular.

## Main results

* `ProbabilityTheory.populationFullNTK_tanh_posDef`
* `ProbabilityTheory.exists_lam0_populationFullNTK_tanh`
* `ProbabilityTheory.fullNet_gradient_flow_lazy_training_whp_exists_uniform_tanh_of_injective`
* `ProbabilityTheory.stdGaussianWeightBias` (the law `N(0, I_d) ⊗ N(0, 1)`) is a probability
  measure with full support, so the results above apply to it
  (`ProbabilityTheory.exists_lam0_populationFullNTK_tanh_stdGaussian`).
-/

namespace ProbabilityTheory

open MeasureTheory Matrix Set Filter Topology
open scoped MatrixOrder Matrix.Norms.L2Operator

variable {d : ℕ}

/-! ### `tanh (r t) → sign t` as `r → ∞` -/

theorem tanh_eq_one_sub_exp_div (x : ℝ) :
    Real.tanh x = (1 - Real.exp (-(2 * x))) / (1 + Real.exp (-(2 * x))) := by
  rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq]
  have h1 : Real.exp (-(2 * x)) = Real.exp (-x) * Real.exp (-x) := by
    rw [← Real.exp_add]; ring_nf
  have h2 : Real.exp x * Real.exp (-x) = 1 := by rw [← Real.exp_add]; simp
  have hpos : 0 < Real.exp x + Real.exp (-x) := by positivity
  have hpos' : 0 < 1 + Real.exp (-(2 * x)) := by positivity
  rw [div_div_div_cancel_right₀ (two_ne_zero), div_eq_div_iff hpos.ne' hpos'.ne', h1]
  linear_combination 2 * Real.exp (-x) * h2

theorem tendsto_tanh_atTop : Tendsto Real.tanh atTop (𝓝 1) := by
  have he : Tendsto (fun x : ℝ => Real.exp (-(2 * x))) atTop (𝓝 0) := by
    refine Real.tendsto_exp_atBot.comp ?_
    exact tendsto_neg_atTop_atBot.comp (tendsto_id.const_mul_atTop two_pos)
  have h := ((tendsto_const_nhds (x := (1 : ℝ))).sub he).div
    ((tendsto_const_nhds (x := (1 : ℝ))).add he) (by norm_num)
  simp only [sub_zero, add_zero, div_one] at h
  exact h.congr fun x => (tanh_eq_one_sub_exp_div x).symm

/-- `tanh (r t) → sign t` as `r → ∞`, for every real `t`. -/
theorem tendsto_tanh_mul_sign (t : ℝ) :
    Tendsto (fun r : ℝ => Real.tanh (r * t)) atTop (𝓝 (Real.sign t)) := by
  rcases lt_trichotomy t 0 with ht | ht | ht
  · rw [Real.sign_of_neg ht]
    have : Tendsto (fun r : ℝ => Real.tanh (r * -t)) atTop (𝓝 1) :=
      tendsto_tanh_atTop.comp (tendsto_id.atTop_mul_const (neg_pos.mpr ht))
    convert this.neg using 1
    · funext r; simp [mul_neg, Real.tanh_neg]
  · subst ht; simp
  · rw [Real.sign_of_pos ht]
    exact tendsto_tanh_atTop.comp (tendsto_id.atTop_mul_const ht)

/-! ### Linear independence of shifted sign functions -/

theorem eq_zero_of_sum_mul_sign_eq_zero {n : ℕ} {s : Fin n → ℝ} (hs : Function.Injective s)
    (c : Fin n → ℝ) (h : ∀ β : ℝ, ∑ a, c a * Real.sign (s a - β) = 0) : c = 0 := by
  funext a
  have hev : ∀ᶠ ε in 𝓝[>] (0 : ℝ), 0 < ε ∧ ∀ b, b ≠ a → ε < |s b - s a| := by
    refine (eventually_mem_nhdsWithin (s := Ioi (0:ℝ)) (a := 0)).and ?_
    refine Filter.eventually_all.2 fun b => ?_
    by_cases hb : b = a
    · exact Filter.Eventually.of_forall fun _ h => absurd hb h
    · have hpos : 0 < |s b - s a| := abs_pos.mpr (sub_ne_zero.mpr fun h => hb (hs h))
      exact ((eventually_lt_nhds hpos).filter_mono nhdsWithin_le_nhds).mono fun _ h _ => h
  obtain ⟨ε, hε, hεb⟩ := hev.exists
  have h1 := h (s a - ε)
  have h2 := h (s a + ε)
  have key : ∀ b, c b * Real.sign (s b - (s a - ε)) - c b * Real.sign (s b - (s a + ε)) =
      if b = a then 2 * c a else 0 := by
    intro b
    split_ifs with hb
    · subst hb
      rw [show s b - (s b - ε) = ε by ring, show s b - (s b + ε) = -ε by ring,
        Real.sign_of_pos hε, Real.sign_of_neg (neg_neg_of_pos hε)]
      ring
    · have hlt := hεb b hb
      rcases lt_or_gt_of_ne (sub_ne_zero.mpr fun h => hb (hs h) : s b - s a ≠ 0) with hn | hp
      · rw [abs_of_neg hn] at hlt
        rw [Real.sign_of_neg (by linarith), Real.sign_of_neg (by linarith)]
        ring
      · rw [abs_of_pos hp] at hlt
        rw [Real.sign_of_pos (by linarith), Real.sign_of_pos (by linarith)]
        ring
  have hsum : ∑ b, (c b * Real.sign (s b - (s a - ε)) - c b * Real.sign (s b - (s a + ε))) =
      2 * c a := by
    rw [Finset.sum_congr rfl fun b _ => key b]
    simp
  rw [Finset.sum_sub_distrib, h1, h2] at hsum
  simp only [Pi.zero_apply]
  linarith

/-! ### A direction separating finitely many distinct points -/

theorem exists_inner_injective {n : ℕ} {xs : Fin n → EuclideanSpace ℝ (Fin d)}
    (hxs : Function.Injective xs) :
    ∃ u : EuclideanSpace ℝ (Fin d), Function.Injective fun a => inner ℝ u (xs a) := by
  let K : Fin n → Fin n → Submodule ℝ (EuclideanSpace ℝ (Fin d)) := fun a b =>
    (ℝ ∙ (xs a - xs b))ᗮ
  let μ : Measure (EuclideanSpace ℝ (Fin d)) := Measure.addHaar
  have hK : ∀ a b, a ≠ b → μ (K a b : Set (EuclideanSpace ℝ (Fin d))) = 0 := by
    intro a b hab
    refine Measure.addHaar_submodule μ _ fun htop => ?_
    have hmem : xs a - xs b ∈ K a b := by rw [htop]; trivial
    rw [Submodule.mem_orthogonal_singleton_iff_inner_right, real_inner_self_eq_norm_sq] at hmem
    have : xs a - xs b = 0 := by
      have := pow_eq_zero_iff (n := 2) (by norm_num) |>.mp hmem
      exact norm_eq_zero.mp this
    exact hab (hxs (sub_eq_zero.mp this))
  have hnull : μ (⋃ a, ⋃ b, ⋃ (_ : a ≠ b), (K a b : Set (EuclideanSpace ℝ (Fin d)))) = 0 := by
    refine measure_iUnion_null fun a => measure_iUnion_null fun b =>
      measure_iUnion_null fun hab => hK a b hab
  have hne : (⋃ a, ⋃ b, ⋃ (_ : a ≠ b), (K a b : Set (EuclideanSpace ℝ (Fin d)))) ≠ univ := by
    intro h
    rw [h] at hnull
    exact (Measure.measure_univ_pos.mpr (NeZero.ne μ)).ne' hnull
  obtain ⟨u, hu⟩ := (Set.ne_univ_iff_exists_notMem _).mp hne
  refine ⟨u, fun a b hab => ?_⟩
  by_contra hne'
  apply hu
  simp only [mem_iUnion]
  refine ⟨a, b, hne', ?_⟩
  show u ∈ K a b
  rw [Submodule.mem_orthogonal_singleton_iff_inner_right, inner_sub_left,
    real_inner_comm u (xs a), real_inner_comm u (xs b)]
  exact sub_eq_zero.mpr hab

/-! ### Linear independence of `tanh` ridge functions with bias -/

/-- If `∑_a c_a tanh(⟨w, x_a⟩ + b) = 0` for all `w, b` and the `x_a` are pairwise
distinct, then `c = 0`. -/
theorem eq_zero_of_sum_mul_tanh_eq_zero {n : ℕ} {xs : Fin n → EuclideanSpace ℝ (Fin d)}
    (hxs : Function.Injective xs) (c : Fin n → ℝ)
    (h : ∀ (w : EuclideanSpace ℝ (Fin d)) (b : ℝ),
      ∑ a, c a * Real.tanh (inner ℝ w (xs a) + b) = 0) : c = 0 := by
  obtain ⟨u, hu⟩ := exists_inner_injective hxs
  refine eq_zero_of_sum_mul_sign_eq_zero hu c fun β => ?_
  have hlim : Tendsto (fun r : ℝ => ∑ a, c a * Real.tanh (r * (inner ℝ u (xs a) - β))) atTop
      (𝓝 (∑ a, c a * Real.sign (inner ℝ u (xs a) - β))) :=
    tendsto_finset_sum _ fun a _ => (tendsto_tanh_mul_sign _).const_mul (c a)
  have hzero : (fun r : ℝ => ∑ a, c a * Real.tanh (r * (inner ℝ u (xs a) - β))) = fun _ => 0 := by
    funext r
    have := h (r • u) (-(r * β))
    rw [← this]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [real_inner_smul_left]
    ring_nf
  rw [hzero] at hlim
  exact tendsto_nhds_unique hlim tendsto_const_nhds

/-! ### Quadratic forms of the two population blocks -/

theorem continuous_preact (x : EuclideanSpace ℝ (Fin d)) :
    Continuous fun wb : EuclideanSpace ℝ (Fin d) × ℝ => inner ℝ wb.1 x + wb.2 :=
  (continuous_fst.inner continuous_const).add continuous_snd

theorem integrable_of_continuous_bdd {ν : Measure (EuclideanSpace ℝ (Fin d) × ℝ)}
    [IsFiniteMeasure ν] {f : EuclideanSpace ℝ (Fin d) × ℝ → ℝ} (hf : Continuous f) {C : ℝ}
    (hC : ∀ wb, |f wb| ≤ C) : Integrable f ν :=
  Integrable.of_bound hf.aestronglyMeasurable C (Filter.Eventually.of_forall hC)

/-- Quadratic form of an entrywise-integral matrix. -/
theorem dotProduct_mulVec_integral {n : ℕ} {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    (F : Fin n → Fin n → Ω → ℝ) (hF : ∀ a b, Integrable (F a b) μ) (c : Fin n → ℝ) :
    star c ⬝ᵥ ((fun a b => ∫ ω, F a b ω ∂μ : Matrix (Fin n) (Fin n) ℝ) *ᵥ c) =
      ∫ ω, ∑ a, ∑ b, c a * F a b ω * c b ∂μ := by
  rw [integral_finset_sum _ fun a _ => integrable_finset_sum _ fun b _ =>
    ((hF a b).const_mul (c a)).mul_const (c b)]
  simp only [dotProduct, mulVec, star_trivial]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [integral_finset_sum _ fun b _ => ((hF a b).const_mul (c a)).mul_const (c b),
    Finset.mul_sum]
  refine Finset.sum_congr rfl fun b _ => ?_
  rw [integral_mul_const, integral_const_mul]
  ring

theorem populationNTK_tanh_quadForm {n : ℕ} (xs : Fin n → EuclideanSpace ℝ (Fin d))
    (ν : Measure (EuclideanSpace ℝ (Fin d) × ℝ)) [IsProbabilityMeasure ν] (c : Fin n → ℝ) :
    star c ⬝ᵥ (populationNTK Real.tanh xs ν *ᵥ c) =
      ∫ wb, (∑ a, c a * Real.tanh (inner ℝ wb.1 (xs a) + wb.2)) ^ 2 ∂ν := by
  have hF : ∀ a b, Integrable (fun wb => neuronNTK Real.tanh (xs a) (xs b) wb) ν := by
    intro a b
    refine integrable_of_continuous_bdd
      ((NTK.Tanh.differentiable_tanh.continuous.comp (continuous_preact _)).mul
        (NTK.Tanh.differentiable_tanh.continuous.comp (continuous_preact _))) (C := 1) fun wb => ?_
    simp only [neuronNTK]
    rw [abs_mul]
    exact mul_le_one₀ (NTK.Tanh.abs_tanh_le_one _) (abs_nonneg _) (NTK.Tanh.abs_tanh_le_one _)
  have := dotProduct_mulVec_integral (μ := ν)
    (fun a b wb => neuronNTK Real.tanh (xs a) (xs b) wb) hF c
  rw [show populationNTK Real.tanh xs ν =
    (fun a b => ∫ wb, neuronNTK Real.tanh (xs a) (xs b) wb ∂ν) from rfl, this]
  congr 1
  funext wb
  rw [sq, Finset.sum_mul_sum]
  refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun b _ => ?_
  simp only [neuronNTK]
  ring

theorem populationGradNTK_tanh_quadForm_nonneg {n : ℕ} (xs : Fin n → EuclideanSpace ℝ (Fin d))
    (ν : Measure (EuclideanSpace ℝ (Fin d) × ℝ)) [IsProbabilityMeasure ν] (c : Fin n → ℝ) :
    0 ≤ star c ⬝ᵥ (populationGradNTK (deriv Real.tanh) xs ν *ᵥ c) := by
  have hcont : Continuous (deriv Real.tanh) := by
    rw [NTK.Tanh.deriv_tanh]
    exact continuous_const.sub (NTK.Tanh.differentiable_tanh.continuous.pow 2)
  have hF : ∀ a b, Integrable (fun wb => gradNeuronNTK (deriv Real.tanh) (xs a) (xs b) wb) ν := by
    intro a b
    refine integrable_of_continuous_bdd
      (((hcont.comp (continuous_preact _)).mul (hcont.comp (continuous_preact _))).mul
        continuous_const) (C := |inner ℝ (xs a) (xs b)|) fun wb => ?_
    simp only [gradNeuronNTK, abs_mul]
    have h1 := NTK.Tanh.abs_deriv_tanh_le_one (inner ℝ wb.1 (xs a) + wb.2)
    have h2 := NTK.Tanh.abs_deriv_tanh_le_one (inner ℝ wb.1 (xs b) + wb.2)
    have h12 : |deriv Real.tanh (inner ℝ wb.1 (xs a) + wb.2)| *
        |deriv Real.tanh (inner ℝ wb.1 (xs b) + wb.2)| ≤ 1 :=
      mul_le_one₀ h1 (abs_nonneg _) h2
    calc _ ≤ 1 * |inner ℝ (xs a) (xs b)| := by gcongr
      _ = _ := one_mul _
  have := dotProduct_mulVec_integral (μ := ν)
    (fun a b wb => gradNeuronNTK (deriv Real.tanh) (xs a) (xs b) wb) hF c
  rw [show populationGradNTK (deriv Real.tanh) xs ν =
    (fun a b => ∫ wb, gradNeuronNTK (deriv Real.tanh) (xs a) (xs b) wb ∂ν) from rfl, this]
  refine integral_nonneg fun wb => ?_
  set v : Fin n → EuclideanSpace ℝ (Fin d) := fun a =>
    (c a * deriv Real.tanh (inner ℝ wb.1 (xs a) + wb.2)) • xs a
  have hv : ∑ a, ∑ b, c a * gradNeuronNTK (deriv Real.tanh) (xs a) (xs b) wb * c b =
      inner ℝ (∑ a, v a) (∑ b, v b) := by
    rw [sum_inner]
    refine Finset.sum_congr rfl fun a _ => ?_
    rw [inner_sum]
    refine Finset.sum_congr rfl fun b _ => ?_
    simp only [v, gradNeuronNTK, real_inner_smul_left, real_inner_smul_right]
    ring
  rw [hv]
  exact real_inner_self_nonneg

/-! ### Main results -/

/-- **Positive definiteness of the population full NTK for `tanh`.**

For pairwise distinct inputs `xs` and any probability law `ν` of the first-layer
weight/bias pair `(w, b)` with full support (`ν.IsOpenPosMeasure`: every nonempty
open set has positive mass), the population full NTK
`E[tanh(z_a) tanh(z_b)] + E[tanh'(z_a) tanh'(z_b)] ⟨x_a, x_b⟩`,
`z_a = ⟨w, x_a⟩ + b`, is positive definite.

Full support *including the bias* is needed for a guarantee over all distinct
inputs: with zero bias, `tanh` is odd and `tanh'` even, so for `x_2 = -x_1 ≠ 0`
the full population NTK is singular. -/
theorem populationFullNTK_tanh_posDef {n : ℕ} {xs : Fin n → EuclideanSpace ℝ (Fin d)}
    (hxs : Function.Injective xs)
    (ν : Measure (EuclideanSpace ℝ (Fin d) × ℝ)) [IsProbabilityMeasure ν]
    [ν.IsOpenPosMeasure] :
    (populationFullNTK Real.tanh (deriv Real.tanh) xs ν).PosDef := by
  refine Matrix.PosDef.of_dotProduct_mulVec_pos
    (populationFullNTK_isHermitian _ _ xs ν) fun c hc => ?_
  rw [populationFullNTK, add_mulVec, dotProduct_add, populationNTK_tanh_quadForm]
  refine add_pos_of_pos_of_nonneg ?_ (populationGradNTK_tanh_quadForm_nonneg xs ν c)
  set g : EuclideanSpace ℝ (Fin d) × ℝ → ℝ := fun wb =>
    (∑ a, c a * Real.tanh (inner ℝ wb.1 (xs a) + wb.2)) ^ 2 with hg_def
  have hg_cont : Continuous g :=
    (continuous_finset_sum _ fun a _ =>
      continuous_const.mul (NTK.Tanh.differentiable_tanh.continuous.comp (continuous_preact _))).pow 2
  have hg_nn : 0 ≤ g := fun wb => sq_nonneg _
  have hg_int : Integrable g ν := by
    refine integrable_of_continuous_bdd hg_cont (C := (∑ a, |c a|) ^ 2) fun wb => ?_
    have hS : |∑ a, c a * Real.tanh (inner ℝ wb.1 (xs a) + wb.2)| ≤ ∑ a, |c a| := by
      refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun a _ => ?_)
      rw [abs_mul]
      exact mul_le_of_le_one_right (abs_nonneg _) (NTK.Tanh.abs_tanh_le_one _)
    rw [abs_of_nonneg (sq_nonneg _)]
    exact sq_le_sq' (abs_le.mp hS).1 (abs_le.mp hS).2
  refine lt_of_le_of_ne (integral_nonneg hg_nn) fun h0 => hc ?_
  have hae : g =ᵐ[ν] 0 := (integral_eq_zero_iff_of_nonneg hg_nn hg_int).mp h0.symm
  have hzero : g = 0 := (hg_cont.ae_eq_iff_eq ν continuous_const).mp hae
  refine eq_zero_of_sum_mul_tanh_eq_zero hxs c fun w b => ?_
  have := congrFun hzero (w, b)
  simpa [hg_def] using this

/-- A positive definite real matrix dominates `lam₀ • 1` for some `lam₀ > 0`. -/
theorem exists_pos_smul_one_le_of_posDef {n : ℕ} {M : Matrix (Fin n) (Fin n) ℝ}
    (hM : M.PosDef) : ∃ lam₀ : ℝ, 0 < lam₀ ∧ lam₀ • (1 : Matrix (Fin n) (Fin n) ℝ) ≤ M := by
  rcases isEmpty_or_nonempty (Fin n) with h | h
  · exact ⟨1, one_pos, by rw [Subsingleton.elim (1 • (1 : Matrix (Fin n) (Fin n) ℝ)) M]⟩
  · have hsp : IsStrictlyPositive M := hM.isStrictlyPositive
    obtain ⟨r, hr, hle⟩ := (CFC.exists_pos_algebraMap_le_iff (a := M) hsp.isSelfAdjoint).mpr
      (fun x hx => hsp.spectrum_pos hx)
    exact ⟨r, hr, by simpa [Algebra.algebraMap_eq_smul_one] using hle⟩

/-- **Existence of a population coercivity constant for `tanh`.**

For pairwise distinct inputs and a full-support weight/bias law `ν`, there is
`lam₀ > 0` with `lam₀ • 1 ≤ populationFullNTK tanh tanh' xs ν` (Loewner order).
This is an existence statement: `lam₀` is some positive lower bound (e.g. the
minimal eigenvalue of the population NTK) and is not computed. -/
theorem exists_lam0_populationFullNTK_tanh {n : ℕ} {xs : Fin n → EuclideanSpace ℝ (Fin d)}
    (hxs : Function.Injective xs)
    (ν : Measure (EuclideanSpace ℝ (Fin d) × ℝ)) [IsProbabilityMeasure ν]
    [ν.IsOpenPosMeasure] :
    ∃ lam₀ : ℝ, 0 < lam₀ ∧
      lam₀ • (1 : Matrix (Fin n) (Fin n) ℝ) ≤
        populationFullNTK Real.tanh (deriv Real.tanh) xs ν :=
  exists_pos_smul_one_le_of_posDef (populationFullNTK_tanh_posDef hxs ν)

/-- **End-to-end lazy training for `σ = tanh` with `hpop` discharged.**

For pairwise distinct inputs `xs` and a full-support weight/bias law `ν`, there is
a population coercivity constant `lam₀ > 0` (existence only, not computed) such
that the conclusion of `fullNet_gradient_flow_lazy_training_whp_exists_uniform_tanh`
holds for every `δ > 0` and every half-width `k` satisfying the width conditions
`hWσ, hWσ', hW₁, hW₂` stated with this `lam₀`. -/
theorem fullNet_gradient_flow_lazy_training_whp_exists_uniform_tanh_of_injective
    {n : ℕ} [Nonempty (Fin n)]
    (y : Fin n → ℝ) (xs : Fin n → EuclideanSpace ℝ (Fin d)) (hxs : Function.Injective xs)
    {X : ℝ} (hX_pos : 0 < X) (hX : ∀ i, ‖xs i‖ ≤ X)
    (ν : Measure (EuclideanSpace ℝ (Fin d) × ℝ)) [IsProbabilityMeasure ν]
    [ν.IsOpenPosMeasure] :
    ∃ lam₀ : ℝ, 0 < lam₀ ∧
      ∀ {k : ℕ} (_hk : 0 < k) {δ : ℝ} (_hδ : 0 < δ)
        (_hWσ : ntkBernsteinWidth n (1 ^ 2) (lam₀ / 4) δ ≤ k)
        (_hWσ' : ntkBernsteinWidth n (1 ^ 2 * X ^ 2) (lam₀ / 4) δ ≤ k)
        (_hW₁ : gfMovementBound n (k + k) (lam₀ / 2) 1 1 X
          ‖(EuclideanSpace.equiv (Fin n) ℝ).symm y‖ < 1)
        (_hW₂ : (n : ℝ) * gfDriftConst 1 1 (1 : NNReal) X *
          gfMovementBound n (k + k) (lam₀ / 2) 1 1 X
            ‖(EuclideanSpace.equiv (Fin n) ℝ).symm y‖ < lam₀ / 4),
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
                  Real.exp (-(lam₀ / 2 * t))) := by
  obtain ⟨lam₀, hlam, hpop⟩ := exists_lam0_populationFullNTK_tanh hxs ν
  exact ⟨lam₀, hlam, fun hk _ hδ hWσ hWσ' hW₁ hW₂ =>
    fullNet_gradient_flow_lazy_training_whp_exists_uniform_tanh hk y xs hX_pos hX hlam hpop
      hδ hWσ hWσ' hW₁ hW₂⟩

/-! ### A concrete full-support law: standard Gaussian weights and bias -/

/-- A nondegenerate real Gaussian has full support. -/
instance gaussianReal_isOpenPosMeasure (m : ℝ) {v : NNReal} [Fact (v ≠ 0)] :
    (gaussianReal m v).IsOpenPosMeasure := by
  have hv : v ≠ 0 := Fact.out
  refine ⟨fun U hU hne => ?_⟩
  rw [gaussianReal_of_var_ne_zero m hv, withDensity_apply _ hU.measurableSet]
  intro h0
  rw [lintegral_eq_zero_iff (measurable_gaussianPDF m v)] at h0
  apply hU.measure_ne_zero volume hne
  have : ∀ᵐ x ∂(volume.restrict U), False := h0.mono fun x hx =>
    (gaussianPDF_pos m hv x).ne' hx
  simpa [ae_iff, Measure.restrict_apply_univ] using this

/-- The weight/bias law `N(0, I_d) ⊗ N(0, 1)`: i.i.d. standard Gaussian weight
coordinates and an independent standard Gaussian bias. -/
noncomputable def stdGaussianWeightBias (d : ℕ) : Measure (EuclideanSpace ℝ (Fin d) × ℝ) :=
  ((Measure.pi fun _ : Fin d => gaussianReal 0 1).map
    (MeasurableEquiv.toLp 2 (Fin d → ℝ))).prod (gaussianReal 0 1)

instance stdGaussianWeightBias.instIsProbabilityMeasure (d : ℕ) :
    IsProbabilityMeasure (stdGaussianWeightBias d) := by
  unfold stdGaussianWeightBias
  have : IsProbabilityMeasure ((Measure.pi fun _ : Fin d => gaussianReal 0 1).map
      (MeasurableEquiv.toLp 2 (Fin d → ℝ))) :=
    Measure.isProbabilityMeasure_map (MeasurableEquiv.toLp 2 (Fin d → ℝ)).measurable.aemeasurable
  infer_instance

instance stdGaussianWeightBias.instIsOpenPosMeasure (d : ℕ) :
    (stdGaussianWeightBias d).IsOpenPosMeasure := by
  unfold stdGaussianWeightBias
  have : Fact ((1 : NNReal) ≠ 0) := ⟨one_ne_zero⟩
  have : ((Measure.pi fun _ : Fin d => gaussianReal 0 1).map
      (MeasurableEquiv.toLp 2 (Fin d → ℝ))).IsOpenPosMeasure :=
    Continuous.isOpenPosMeasure_map (PiLp.continuous_toLp 2 _)
      (MeasurableEquiv.toLp 2 (Fin d → ℝ)).surjective
  infer_instance

/-- For pairwise distinct inputs and standard Gaussian weights and bias, the
population full `tanh` NTK dominates `lam₀ • 1` for some (non-computed) `lam₀ > 0`. -/
theorem exists_lam0_populationFullNTK_tanh_stdGaussian {n : ℕ}
    {xs : Fin n → EuclideanSpace ℝ (Fin d)} (hxs : Function.Injective xs) :
    ∃ lam₀ : ℝ, 0 < lam₀ ∧
      lam₀ • (1 : Matrix (Fin n) (Fin n) ℝ) ≤
        populationFullNTK Real.tanh (deriv Real.tanh) xs (stdGaussianWeightBias d) :=
  exists_lam0_populationFullNTK_tanh hxs _

end ProbabilityTheory
