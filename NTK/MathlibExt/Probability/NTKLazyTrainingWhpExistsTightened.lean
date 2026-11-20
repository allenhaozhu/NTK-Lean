/-
Copyright (c) 2026 Hao Zhu. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Hao Zhu
-/
import NTK.MathlibExt.Probability.NTKLazyTrainingWhpExists
import NTK.MathlibExt.Probability.NTKTanhInstance
import NTK.MathlibExt.Probability.NTKConcentrationMatrixBernsteinTightened
import NTK.MathlibExt.MatrixAnalysis.MatrixBernsteinOpNorm
import Mathlib.Analysis.InnerProductSpace.GramMatrix

/-!
# Lazy training w.h.p. under a row-covariance (variance-proxy) width condition

`fullNet_gradient_flow_lazy_training_whp_exists_uniform` obtains initial
coercivity from two block-wise matrix-Bernstein bounds (σ-block and σ'-block),
each with the scalar proxy `R² · k`.  Here we run a **single** matrix Bernstein
(`Matrix.bernstein_op_norm_full`, built on `Matrix.bernstein_full`, which is
parametric in its variance proxy) on the per-pair full NTK matrix

  `A(w,b)_{ab} = σ(z_a)σ(z_b) + σ'(z_a)σ'(z_b)⟨x_a, x_b⟩`,  `z_a = ⟨w, x_a⟩ + b`,

so that `K_emp(ω) = (1/k) ∑ᵢ A(ωᵢ)` (`k = p/2` iid pairs of the antisymmetric
initialisation).  The width condition is stated for any range `R` and any
variance proxy `v`:

* `R ≥ ‖A(w,b) - E A‖` for all `(w,b)`;
* `v ≥ ‖E[(A - E A)²]‖` (`fullNTKCentredSecondMoment`), `v > 0`;
* `k ≥ ntkBernsteinWidthProxy n v R (λ₀/2) δ = log (4n/δ) (2v + 2R(λ₀/2)/3) / (λ₀/2)²`.

With `R = 2m` (`m = n`, `tanh`, `‖x‖ ≤ 1`) this is the paper's
`k* = log(4m/δ)(2v + 4mt/3)/t²` at `t = λ₀/2`.

## Admissible proxies

* `norm_centredFull_le_tight` : `R = n (M² + M'² G)` is admissible (`= 2n` for
  `tanh` with unit data); `norm_centredFull_le` gives the crude `2n(M² + M'²G)`.
* `norm_fullNTKCentredSecondMoment_le_sq` : the standard proxy `v = R²` is
  admissible (`4m²` for `R = 2m`).
* `norm_fullNTKCentredSecondMoment_le_secondMoment` : the paper's row-covariance
  `Σ(X) = E_w[A² | X]` (`fullNTKSecondMoment`) is admissible,
  `‖E[(A - EA)²]‖ ≤ ‖E[A²]‖`.
* `rowCov_centredFull_eq` : the row covariance of
  `ntk_matrix_bernstein_tightened` for the summands `(1/k)(A(ωᵢ) - EA)` is
  `(1/k) • E[(A - EA)²]`.

## Main results

* `empiricalFullNTK_matrix_bernstein_proxy` — single-block Bernstein tail.
* `empiricalFullNTK_coercive_whp_proxy`,
  `fullTrainingKernel_antisymInit_coercive_whp_proxy` — initial coercivity.
* `fullNet_gradient_flow_lazy_training_whp_exists_uniform_rowcov` and its
  `tanh` instance `..._rowcov_tanh`.
* `ntkBernsteinWidthProxy_le_of_ntkBernsteinWidth`,
  `fullNet_gradient_flow_lazy_training_whp_exists_uniform_of_rowcov` — the old
  block-wise width conditions imply the new one (standard proxy), so the new
  theorem generalises the old.
-/

open scoped MatrixOrder Matrix.Norms.L2Operator ComplexOrder

open MeasureTheory Matrix BigOperators Set

namespace ProbabilityTheory

variable {d : ℕ}

section Defs

variable {n : ℕ}

/-- Per-pair full NTK matrix `A(w,b)` (ℂ-cast): `A_ab = σ(z_a)σ(z_b) + σ'(z_a)σ'(z_b)⟨x_a,x_b⟩`. -/
noncomputable def fullNeuronNTKMatrixC (σ σ' : ℝ → ℝ) (xs : Fin n → EuclideanSpace ℝ (Fin d))
    (wb : EuclideanSpace ℝ (Fin d) × ℝ) : Matrix (Fin n) (Fin n) ℂ :=
  neuronNTKMatrixC σ xs wb + gradNeuronNTKMatrixC σ' xs wb

/-- Centred per-pair full NTK matrix `A(w,b) - E A` (ℂ-cast). -/
noncomputable def centredFullNeuronNTKMatrixC (σ σ' : ℝ → ℝ)
    (xs : Fin n → EuclideanSpace ℝ (Fin d)) (ν : Measure (EuclideanSpace ℝ (Fin d) × ℝ))
    (wb : EuclideanSpace ℝ (Fin d) × ℝ) : Matrix (Fin n) (Fin n) ℂ :=
  fullNeuronNTKMatrixC σ σ' xs wb - (populationFullNTK σ σ' xs ν).map (fun r : ℝ => (r : ℂ))

/-- Centred second moment `E[(A - E A)²]` of the per-pair full NTK matrix. -/
noncomputable def fullNTKCentredSecondMoment (σ σ' : ℝ → ℝ)
    (xs : Fin n → EuclideanSpace ℝ (Fin d)) (ν : Measure (EuclideanSpace ℝ (Fin d) × ℝ)) :
    Matrix (Fin n) (Fin n) ℂ :=
  ∫ wb, centredFullNeuronNTKMatrixC σ σ' xs ν wb * centredFullNeuronNTKMatrixC σ σ' xs ν wb ∂ν

end Defs

section Lemmas

variable {n : ℕ}

theorem centredFull_smul_eq (σ σ' : ℝ → ℝ) (xs : Fin n → EuclideanSpace ℝ (Fin d))
    (ν : Measure (EuclideanSpace ℝ (Fin d) × ℝ)) (m : ℕ) (wb : EuclideanSpace ℝ (Fin d) × ℝ) :
    (1 / (m : ℝ)) • centredFullNeuronNTKMatrixC σ σ' xs ν wb =
      centeredNeuronNTKSummand σ xs ν m wb + centeredGradNeuronNTKSummand σ' xs ν m wb := by
  unfold centredFullNeuronNTKMatrixC fullNeuronNTKMatrixC centeredNeuronNTKSummand
    centeredGradNeuronNTKSummand populationFullNTK
  rw [← smul_add, Matrix.map_add _ (fun a b => by push_cast; ring)]
  congr 1
  abel

theorem centredFull_isHermitian (σ σ' : ℝ → ℝ) (xs : Fin n → EuclideanSpace ℝ (Fin d))
    (ν : Measure (EuclideanSpace ℝ (Fin d) × ℝ)) (wb : EuclideanSpace ℝ (Fin d) × ℝ) :
    (centredFullNeuronNTKMatrixC σ σ' xs ν wb).IsHermitian := by
  have h := ((centeredNeuronNTKSummand_isHermitian (m := 1) σ xs ν wb).add
    (centeredGradNeuronNTKSummand_isHermitian (m := 1) σ' xs ν wb))
  rw [← centredFull_smul_eq] at h
  simpa using h

theorem centredFull_eq_one (σ σ' : ℝ → ℝ) (xs : Fin n → EuclideanSpace ℝ (Fin d))
    (ν : Measure (EuclideanSpace ℝ (Fin d) × ℝ)) :
    centredFullNeuronNTKMatrixC σ σ' xs ν = fun wb =>
      centeredNeuronNTKSummand σ xs ν 1 wb + centeredGradNeuronNTKSummand σ' xs ν 1 wb := by
  funext wb
  simpa using centredFull_smul_eq σ σ' xs ν 1 wb

theorem continuous_centredFull {σ σ' : ℝ → ℝ} (hσ : Continuous σ) (hσ' : Continuous σ')
    (xs : Fin n → EuclideanSpace ℝ (Fin d)) (ν : Measure (EuclideanSpace ℝ (Fin d) × ℝ)) :
    Continuous (centredFullNeuronNTKMatrixC σ σ' xs ν) := by
  rw [centredFull_eq_one]
  exact (continuous_centeredNeuronNTKSummand hσ xs ν 1).add
    (continuous_centeredGradNeuronNTKSummand hσ' xs ν 1)

/-- Crude admissible range: `‖A - E A‖ ≤ 2 n (M² + M'² G)`. -/
theorem norm_centredFull_le {σ σ' : ℝ → ℝ} {M M' G : ℝ} (hM : 0 ≤ M) (hσ : ∀ z, |σ z| ≤ M)
    (hM' : 0 ≤ M') (hG_nn : 0 ≤ G) (hσ' : ∀ z, |σ' z| ≤ M')
    (xs : Fin n → EuclideanSpace ℝ (Fin d)) (hG : ∀ a b : Fin n, |inner ℝ (xs a) (xs b)| ≤ G)
    (ν : Measure (EuclideanSpace ℝ (Fin d) × ℝ)) [IsProbabilityMeasure ν]
    (wb : EuclideanSpace ℝ (Fin d) × ℝ) :
    ‖centredFullNeuronNTKMatrixC σ σ' xs ν wb‖ ≤ 2 * (n : ℝ) * (M ^ 2 + M' ^ 2 * G) := by
  rw [centredFull_eq_one]
  have h1 := centeredNeuronNTKSummand_opNorm_le hM hσ xs ν Nat.one_pos wb
  have h2 := centeredGradNeuronNTKSummand_opNorm_le hM' hG_nn hσ' xs hG ν Nat.one_pos wb
  simp only [Nat.cast_one, div_one] at h1 h2
  calc _ ≤ _ := norm_add_le _ _
    _ ≤ _ := add_le_add h1 h2
    _ = _ := by ring

theorem integrable_centredFull_mul_self {σ σ' : ℝ → ℝ} (hσ : Continuous σ)
    (hσ' : Continuous σ') (xs : Fin n → EuclideanSpace ℝ (Fin d))
    (ν : Measure (EuclideanSpace ℝ (Fin d) × ℝ)) [IsProbabilityMeasure ν] {R : ℝ}
    (hR : ∀ wb, ‖centredFullNeuronNTKMatrixC σ σ' xs ν wb‖ ≤ R) :
    Integrable (fun wb => centredFullNeuronNTKMatrixC σ σ' xs ν wb *
      centredFullNeuronNTKMatrixC σ σ' xs ν wb) ν := by
  have hc := continuous_centredFull hσ hσ' xs ν
  refine Integrable.of_bound (hc.mul hc).aestronglyMeasurable (R * R)
    (Filter.Eventually.of_forall fun wb => ?_)
  exact (norm_mul_le _ _).trans
    (mul_le_mul (hR wb) (hR wb) (norm_nonneg _) ((norm_nonneg _).trans (hR wb)))

theorem fullNTKCentredSecondMoment_posSemidef {σ σ' : ℝ → ℝ} (hσ : Continuous σ)
    (hσ' : Continuous σ') (xs : Fin n → EuclideanSpace ℝ (Fin d))
    (ν : Measure (EuclideanSpace ℝ (Fin d) × ℝ)) [IsProbabilityMeasure ν] {R : ℝ}
    (hR : ∀ wb, ‖centredFullNeuronNTKMatrixC σ σ' xs ν wb‖ ≤ R) :
    (fullNTKCentredSecondMoment σ σ' xs ν).PosSemidef :=
  Matrix.posSemidef_of_integral ν _ (integrable_centredFull_mul_self hσ hσ' xs ν hR)
    fun wb => (centredFull_isHermitian σ σ' xs ν wb).mul_self_posSemidef

/-- **The standard proxy is admissible.** If `‖A - E A‖ ≤ R` pointwise then
`‖E[(A - E A)²]‖ ≤ R²`. -/
theorem norm_fullNTKCentredSecondMoment_le_sq {σ σ' : ℝ → ℝ}
    (xs : Fin n → EuclideanSpace ℝ (Fin d))
    (ν : Measure (EuclideanSpace ℝ (Fin d) × ℝ)) [IsProbabilityMeasure ν] {R : ℝ}
    (hR : ∀ wb, ‖centredFullNeuronNTKMatrixC σ σ' xs ν wb‖ ≤ R) :
    ‖fullNTKCentredSecondMoment σ σ' xs ν‖ ≤ R ^ 2 := by
  unfold fullNTKCentredSecondMoment
  have h := norm_integral_le_of_norm_le_const (μ := ν) (C := R * R)
    (f := fun wb => centredFullNeuronNTKMatrixC σ σ' xs ν wb *
      centredFullNeuronNTKMatrixC σ σ' xs ν wb)
    (Filter.Eventually.of_forall fun wb => (norm_mul_le _ _).trans
      (mul_le_mul (hR wb) (hR wb) (norm_nonneg _) ((norm_nonneg _).trans (hR wb))))
  simpa [sq] using h

/-- Un-centred second moment `Σ(X) = E_w[A²]` of the per-pair full NTK matrix
(the paper's row-covariance proxy, conditional on the data `xs`). -/
noncomputable def fullNTKSecondMoment (σ σ' : ℝ → ℝ)
    (xs : Fin n → EuclideanSpace ℝ (Fin d)) (ν : Measure (EuclideanSpace ℝ (Fin d) × ℝ)) :
    Matrix (Fin n) (Fin n) ℂ :=
  ∫ wb, fullNeuronNTKMatrixC σ σ' xs wb * fullNeuronNTKMatrixC σ σ' xs wb ∂ν

theorem integral_centredFull_eq_zero {σ σ' : ℝ → ℝ} (hσ_meas : Measurable σ) {M : ℝ}
    (hM : 0 ≤ M) (hσ : ∀ z, |σ z| ≤ M) (hσ'_meas : Measurable σ') {M' G : ℝ} (hM' : 0 ≤ M')
    (hG_nn : 0 ≤ G) (hσ' : ∀ z, |σ' z| ≤ M')
    (xs : Fin n → EuclideanSpace ℝ (Fin d)) (hG : ∀ a b : Fin n, |inner ℝ (xs a) (xs b)| ≤ G)
    (ν : Measure (EuclideanSpace ℝ (Fin d) × ℝ)) [IsProbabilityMeasure ν] :
    ∫ wb, centredFullNeuronNTKMatrixC σ σ' xs ν wb ∂ν = 0 := by
  rw [centredFull_eq_one,
    integral_add (centeredNeuronNTKSummand_integrable hσ_meas hM hσ xs ν Nat.one_pos)
      (centeredGradNeuronNTKSummand_integrable hσ'_meas hM' hG_nn hσ' xs hG ν Nat.one_pos),
    centeredNeuronNTKSummand_integral_eq_zero hσ_meas hM hσ xs ν Nat.one_pos,
    centeredGradNeuronNTKSummand_integral_eq_zero hσ'_meas hM' hG_nn hσ' xs hG ν Nat.one_pos,
    add_zero]

/-- `E[A²] = E[(A - E A)²] + (E A)²`. -/
theorem fullNTKSecondMoment_eq {σ σ' : ℝ → ℝ} (hσ : Continuous σ) {M : ℝ}
    (hM : 0 ≤ M) (hσ_bdd : ∀ z, |σ z| ≤ M) (hσ' : Continuous σ') {M' G : ℝ} (hM' : 0 ≤ M')
    (hG_nn : 0 ≤ G) (hσ'_bdd : ∀ z, |σ' z| ≤ M')
    (xs : Fin n → EuclideanSpace ℝ (Fin d)) (hG : ∀ a b : Fin n, |inner ℝ (xs a) (xs b)| ≤ G)
    (ν : Measure (EuclideanSpace ℝ (Fin d) × ℝ)) [IsProbabilityMeasure ν] :
    fullNTKSecondMoment σ σ' xs ν = fullNTKCentredSecondMoment σ σ' xs ν +
      (populationFullNTK σ σ' xs ν).map (fun r : ℝ => (r : ℂ)) *
        (populationFullNTK σ σ' xs ν).map (fun r : ℝ => (r : ℂ)) := by
  set C := (populationFullNTK σ σ' xs ν).map (fun r : ℝ => (r : ℂ)) with hC
  set D := centredFullNeuronNTKMatrixC σ σ' xs ν with hD
  have hA : ∀ wb, fullNeuronNTKMatrixC σ σ' xs wb = D wb + C := fun wb => by
    simp [hD, centredFullNeuronNTKMatrixC, hC]
  have hR := norm_centredFull_le hM hσ_bdd hM' hG_nn hσ'_bdd xs hG ν
  have hcD := continuous_centredFull hσ hσ' xs ν
  have hDi : Integrable D ν := Integrable.of_bound hcD.aestronglyMeasurable _
    (Filter.Eventually.of_forall hR)
  have hD0 : ∫ wb, D wb ∂ν = 0 := integral_centredFull_eq_zero hσ.measurable hM hσ_bdd
    hσ'.measurable hM' hG_nn hσ'_bdd xs hG ν
  have hDD := integrable_centredFull_mul_self hσ hσ' xs ν hR
  have hexp : ∀ wb, fullNeuronNTKMatrixC σ σ' xs wb * fullNeuronNTKMatrixC σ σ' xs wb =
      (D wb * D wb + D wb * C) + (C * D wb + C * C) := fun wb => by
    rw [hA]; noncomm_ring
  have hDD' : Integrable (fun wb => D wb * D wb) ν := hDD
  have i1 : Integrable (fun wb => D wb * C) ν := hDi.mul_const C
  have i2 : Integrable (fun wb => C * D wb) ν := hDi.const_mul C
  have i3 : Integrable (fun _ : EuclideanSpace ℝ (Fin d) × ℝ => C * C) ν := integrable_const _
  have i12 : Integrable (fun wb => D wb * D wb + D wb * C) ν := hDD'.add i1
  have i23 : Integrable (fun wb => C * D wb + C * C) ν := i2.add i3
  unfold fullNTKSecondMoment
  simp_rw [hexp]
  rw [integral_add i12 i23, integral_add hDD' i1, integral_add i2 i3,
    integral_mul_const_of_integrable hDi, integral_const_mul_of_integrable hDi, hD0,
    integral_const]
  simp [fullNTKCentredSecondMoment, hD]

/-- Operator-norm monotonicity on PSD matrices: `0 ≤ S ≤ T → ‖S‖ ≤ ‖T‖`. -/
theorem norm_le_norm_of_posSemidef_le [Nonempty (Fin n)] {S T : Matrix (Fin n) (Fin n) ℂ}
    (hS : S.PosSemidef) (hT : T.PosSemidef) (hST : S ≤ T) : ‖S‖ ≤ ‖T‖ := by
  have hc : S ≤ (‖T‖ : ℝ) • (1 : Matrix (Fin n) (Fin n) ℂ) :=
    hST.trans hT.le_norm_smul_one_of_isHermitian
  have h1 := hS.isHermitian.supEigenvalues_le_of_le_smul_one hc
  have hneg : -S ≤ (0 : ℝ) • (1 : Matrix (Fin n) (Fin n) ℂ) := by
    rw [Matrix.le_iff]; simpa using hS
  have h2 := hS.isHermitian.neg.supEigenvalues_le_of_le_smul_one hneg
  rcases hS.isHermitian.norm_le_max_lambdaMax_neg (le_refl ‖S‖) with h | h
  · exact h.trans h1
  · exact (h.trans h2).trans (norm_nonneg _)

/-- **The row-covariance proxy is admissible:** `‖E[(A - E A)²]‖ ≤ ‖E[A²]‖`. -/
theorem norm_fullNTKCentredSecondMoment_le_secondMoment [Nonempty (Fin n)] {σ σ' : ℝ → ℝ}
    (hσ : Continuous σ)
    {M : ℝ} (hM : 0 ≤ M) (hσ_bdd : ∀ z, |σ z| ≤ M) (hσ' : Continuous σ') {M' G : ℝ}
    (hM' : 0 ≤ M') (hG_nn : 0 ≤ G) (hσ'_bdd : ∀ z, |σ' z| ≤ M')
    (xs : Fin n → EuclideanSpace ℝ (Fin d)) (hG : ∀ a b : Fin n, |inner ℝ (xs a) (xs b)| ≤ G)
    (ν : Measure (EuclideanSpace ℝ (Fin d) × ℝ)) [IsProbabilityMeasure ν] :
    ‖fullNTKCentredSecondMoment σ σ' xs ν‖ ≤ ‖fullNTKSecondMoment σ σ' xs ν‖ := by
  have hR := norm_centredFull_le hM hσ_bdd hM' hG_nn hσ'_bdd xs hG ν
  have hS := fullNTKCentredSecondMoment_posSemidef hσ hσ' xs ν hR
  have hCh : ((populationFullNTK σ σ' xs ν).map (fun r : ℝ => (r : ℂ))).IsHermitian := by
    refine Matrix.IsHermitian.ext fun i j => ?_
    simp only [Matrix.map_apply, Complex.star_def, Complex.conj_ofReal]
    exact congrArg _ ((populationFullNTK_isHermitian σ σ' xs ν).apply i j)
  have hCC := hCh.mul_self_posSemidef
  rw [fullNTKSecondMoment_eq hσ hM hσ_bdd hσ' hM' hG_nn hσ'_bdd xs hG ν]
  refine norm_le_norm_of_posSemidef_le hS (hS.add hCC) ?_
  rw [Matrix.le_iff]; simpa using hCC

/-- The per-pair full NTK matrix is PSD: it is the Gram matrix of the feature
vectors `φ_a = (σ(z_a), σ'(z_a) x_a)`. -/
theorem fullNeuronNTKMatrixC_posSemidef (σ σ' : ℝ → ℝ) (xs : Fin n → EuclideanSpace ℝ (Fin d))
    (wb : EuclideanSpace ℝ (Fin d) × ℝ) : (fullNeuronNTKMatrixC σ σ' xs wb).PosSemidef := by
  let φ : Fin n → EuclideanSpace ℂ (Option (Fin d)) := fun a =>
    (WithLp.equiv 2 _).symm fun j => Option.elim j ((σ (inner ℝ wb.1 (xs a) + wb.2) : ℝ) : ℂ)
      (fun i => ((σ' (inner ℝ wb.1 (xs a) + wb.2) * xs a i : ℝ) : ℂ))
  have h : fullNeuronNTKMatrixC σ σ' xs wb = gram ℂ φ := by
    ext a b
    simp only [fullNeuronNTKMatrixC, neuronNTKMatrixC, gradNeuronNTKMatrixC, neuronNTK,
      gradNeuronNTK, Matrix.add_apply, gram_apply, φ, PiLp.inner_apply, Fintype.sum_option,
      Option.elim, WithLp.equiv_symm_apply, RCLike.inner_apply]
    simp only [Complex.conj_ofReal, conj_trivial]
    push_cast
    rw [Finset.mul_sum]
    congr 1
    · ring
    · exact Finset.sum_congr rfl fun i _ => by ring
  rw [h]; exact posSemidef_gram ℂ φ

/-- **Tight admissible range** (the paper's `2m` for `tanh`, `‖x‖ ≤ 1`):
since `A` and `E A` are PSD with norm at most `n (M² + M'² G)`,
`‖A - E A‖ ≤ n (M² + M'² G)`. -/
theorem norm_centredFull_le_tight [Nonempty (Fin n)] {σ σ' : ℝ → ℝ} (hσc : Continuous σ)
    (hσ'c : Continuous σ') {M M' G : ℝ}
    (hM : 0 ≤ M) (hσ : ∀ z, |σ z| ≤ M)
    (hM' : 0 ≤ M') (hG_nn : 0 ≤ G) (hσ' : ∀ z, |σ' z| ≤ M')
    (xs : Fin n → EuclideanSpace ℝ (Fin d)) (hG : ∀ a b : Fin n, |inner ℝ (xs a) (xs b)| ≤ G)
    (ν : Measure (EuclideanSpace ℝ (Fin d) × ℝ)) [IsProbabilityMeasure ν]
    (wb : EuclideanSpace ℝ (Fin d) × ℝ) :
    ‖centredFullNeuronNTKMatrixC σ σ' xs ν wb‖ ≤ (n : ℝ) * (M ^ 2 + M' ^ 2 * G) := by
  set c := (n : ℝ) * (M ^ 2 + M' ^ 2 * G) with hc
  set C := (populationFullNTK σ σ' xs ν).map (fun r : ℝ => (r : ℂ)) with hC
  set A := fullNeuronNTKMatrixC σ σ' xs with hA
  have hAn : ∀ w, ‖A w‖ ≤ c := fun w => by
    refine (norm_add_le _ _).trans ?_
    rw [hc, mul_add]
    exact add_le_add (neuronNTKMatrixC_opNorm_le σ hM hσ xs w)
      (gradNeuronNTKMatrixC_opNorm_le σ' hM' hG_nn hσ' xs hG w)
  have hAD : A = fun w => centredFullNeuronNTKMatrixC σ σ' xs ν w + C := by
    funext w; simp [hA, centredFullNeuronNTKMatrixC, hC]
  have hAc : Continuous A := by
    rw [hAD]; exact (continuous_centredFull hσc hσ'c xs ν).add continuous_const
  have hAi : Integrable A ν :=
    Integrable.of_bound hAc.aestronglyMeasurable c (Filter.Eventually.of_forall hAn)
  have hD0 := integral_centredFull_eq_zero hσc.measurable hM hσ hσ'c.measurable hM' hG_nn hσ'
    xs hG ν
  have hCint : ∫ w, A w ∂ν = C := by
    have : centredFullNeuronNTKMatrixC σ σ' xs ν = fun w => A w - C := by
      funext w; simp [hA, centredFullNeuronNTKMatrixC, hC]
    rw [this, integral_sub hAi (integrable_const _), integral_const] at hD0
    simpa [sub_eq_zero] using hD0
  have hApsd : ∀ w, (A w).PosSemidef := fun w => fullNeuronNTKMatrixC_posSemidef σ σ' xs w
  have hCpsd : C.PosSemidef := by
    rw [← hCint]; exact Matrix.posSemidef_of_integral ν A hAi hApsd
  have hCn : ‖C‖ ≤ c := by
    rw [← hCint]
    simpa using norm_integral_le_of_norm_le_const (μ := ν) (Filter.Eventually.of_forall hAn)
  have hDH := centredFull_isHermitian σ σ' xs ν wb
  have hAle : A wb ≤ c • (1 : Matrix (Fin n) (Fin n) ℂ) :=
    (hApsd wb).le_norm_smul_one_of_isHermitian.trans (Matrix.real_smul_one_le_smul_one (hAn wb))
  have hCle : C ≤ c • (1 : Matrix (Fin n) (Fin n) ℂ) :=
    hCpsd.le_norm_smul_one_of_isHermitian.trans (Matrix.real_smul_one_le_smul_one hCn)
  have hD : centredFullNeuronNTKMatrixC σ σ' xs ν wb = A wb - C := by
    simp [hA, centredFullNeuronNTKMatrixC, hC]
  have h1 : centredFullNeuronNTKMatrixC σ σ' xs ν wb ≤ c • (1 : Matrix (Fin n) (Fin n) ℂ) := by
    rw [hD, Matrix.le_iff]
    have : c • (1 : Matrix (Fin n) (Fin n) ℂ) - (A wb - C) =
        (c • (1 : Matrix (Fin n) (Fin n) ℂ) - A wb) + C := by abel
    rw [this]; exact (Matrix.le_iff.mp hAle).add hCpsd
  have h2 : -centredFullNeuronNTKMatrixC σ σ' xs ν wb ≤ c • (1 : Matrix (Fin n) (Fin n) ℂ) := by
    rw [hD, Matrix.le_iff]
    have : c • (1 : Matrix (Fin n) (Fin n) ℂ) - -(A wb - C) =
        (c • (1 : Matrix (Fin n) (Fin n) ℂ) - C) + A wb := by abel
    rw [this]; exact (Matrix.le_iff.mp hCle).add (hApsd wb)
  rcases hDH.norm_le_max_lambdaMax_neg (le_refl _) with h | h
  · exact h.trans (hDH.supEigenvalues_le_of_le_smul_one h1)
  · exact h.trans (hDH.neg.supEigenvalues_le_of_le_smul_one h2)

/-- **Link with `ntk_matrix_bernstein_tightened`.** For the iid summand family
`Xᵢ = (1/k) • (A(ωᵢ) - E A)` (whose sum is `K_emp - K_pop`), the row covariance
`Σ = ∑ᵢ E[Xᵢ Xᵢᴴ]` used by `ntk_matrix_bernstein_tightened` equals
`(1/k) • E[(A - E A)²]`; hence `‖Σ‖ ≤ v / k` iff `‖E[(A - E A)²]‖ ≤ v`. -/
theorem rowCov_centredFull_eq (σ σ' : ℝ → ℝ) (xs : Fin n → EuclideanSpace ℝ (Fin d))
    (ν : Measure (EuclideanSpace ℝ (Fin d) × ℝ)) (k : ℕ) (hk : 0 < k) :
    (∑ _i : Fin k, ∫ wb, ((1 / (k : ℝ)) • centredFullNeuronNTKMatrixC σ σ' xs ν wb) *
        ((1 / (k : ℝ)) • centredFullNeuronNTKMatrixC σ σ' xs ν wb)ᴴ ∂ν) =
      (1 / (k : ℝ)) • fullNTKCentredSecondMoment σ σ' xs ν := by
  have hk' : (0 : ℝ) < k := by exact_mod_cast hk
  have hpt : ∀ wb, ((1 / (k : ℝ)) • centredFullNeuronNTKMatrixC σ σ' xs ν wb) *
      ((1 / (k : ℝ)) • centredFullNeuronNTKMatrixC σ σ' xs ν wb)ᴴ =
      ((1 / (k : ℝ)) * (1 / (k : ℝ))) • (centredFullNeuronNTKMatrixC σ σ' xs ν wb *
        centredFullNeuronNTKMatrixC σ σ' xs ν wb) := fun wb => by
    rw [Matrix.conjTranspose_smul, star_trivial, (centredFull_isHermitian σ σ' xs ν wb).eq,
      smul_mul_smul]
  simp_rw [hpt]
  rw [integral_smul, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
    ← Nat.cast_smul_eq_nsmul ℝ, smul_smul]
  congr 1
  field_simp

end Lemmas

section Bernstein

variable {n : ℕ}

/-- Width (number `k` of iid neuron pairs) at which the two-sided single-block
matrix-Bernstein tail with per-pair variance proxy `v` and per-pair range `R`
at deviation `t` is at most `δ`:
`k* = log (4 n / δ) · (2 v + 2 R t / 3) / t²`. -/
noncomputable def ntkBernsteinWidthProxy (n : ℕ) (v R t δ : ℝ) : ℝ :=
  Real.log (4 * (n : ℝ) / δ) * (2 * v + 2 * R * t / 3) / t ^ 2

/-- **Bernstein inversion for the proxy width.** -/
theorem two_mul_matrix_bernstein_bound_le_proxy {k : ℕ} (hn : 0 < n) (hk : 0 < k)
    {v R t δ : ℝ} (hv : 0 < v) (hR : 0 ≤ R) (ht : 0 < t) (hδ : 0 < δ)
    (hW : ntkBernsteinWidthProxy n v R t δ ≤ k) :
    2 * NTK.matrix_bernstein_bound n t (v / k) (R / k) ≤ δ := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hk' : (0 : ℝ) < k := by exact_mod_cast hk
  set c : ℝ := v + R * t / 3 with hc
  have hc_pos : 0 < c := by rw [hc]; positivity
  set L : ℝ := Real.log (4 * (n : ℝ) / δ) with hL
  have hden : v / (k : ℝ) + R / (k : ℝ) * t / 3 = c / k := by
    rw [hc]; field_simp
  have hWc : L * (2 * c) / t ^ 2 ≤ k := by
    have : 2 * v + 2 * R * t / 3 = 2 * c := by rw [hc]; ring
    unfold ntkBernsteinWidthProxy at hW; rw [this] at hW; exact hW
  have hLle : L ≤ t ^ 2 / 2 / (c / k) := by
    have h1 : t ^ 2 / 2 / (c / k) = k * t ^ 2 / (2 * c) := by field_simp
    rw [h1, le_div_iff₀ (by positivity)]
    rw [div_le_iff₀ (by positivity)] at hWc
    linarith
  have hexp : Real.exp (-(t ^ 2 / 2) / (c / k)) ≤ δ / (4 * n) := by
    have h1 : Real.exp (-L) = δ / (4 * n) := by
      rw [hL, Real.exp_neg, Real.exp_log (by positivity), inv_div]
    rw [← h1, neg_div]
    exact Real.exp_le_exp.mpr (neg_le_neg hLle)
  unfold NTK.matrix_bernstein_bound
  rw [hden]
  calc 2 * (2 * (n : ℝ) * Real.exp (-(t ^ 2 / 2) / (c / k)))
      ≤ 2 * (2 * (n : ℝ) * (δ / (4 * n))) := by gcongr
    _ = δ := by field_simp; ring

set_option maxHeartbeats 800000 in
/-- **Single-block full-NTK matrix Bernstein with a parametric variance proxy.**

`K_emp(ω) = (1/k) ∑ᵢ A(ωᵢ)` with `A = neuronNTK + gradNeuronNTK` the per-pair
full NTK matrix.  If `‖A(w,b) - E A‖ ≤ R` for all `(w,b)` and
`‖E[(A - E A)²]‖ ≤ v` with `v > 0`, then for every `t > 0`

  `P(t ≤ ‖K_emp - K_pop‖) ≤ 2 · matrix_bernstein_bound n t (v/k) (R/k)`. -/
theorem empiricalFullNTK_matrix_bernstein_proxy {k : ℕ} [Nonempty (Fin n)] (hk : 0 < k)
    {σ σ' : ℝ → ℝ}
    (hσ_cont : Continuous σ) {M : ℝ} (hM : 0 ≤ M) (hσ_bdd : ∀ z, |σ z| ≤ M)
    (hσ'_cont : Continuous σ') {M' : ℝ} (hM' : 0 ≤ M') (hσ'_bdd : ∀ z, |σ' z| ≤ M')
    (xs : Fin n → EuclideanSpace ℝ (Fin d))
    {G : ℝ} (hG_nn : 0 ≤ G) (hG : ∀ a b : Fin n, |inner ℝ (xs a) (xs b)| ≤ G)
    {ν : Measure (EuclideanSpace ℝ (Fin d) × ℝ)} [IsProbabilityMeasure ν]
    {R : ℝ} (hR : ∀ wb, ‖centredFullNeuronNTKMatrixC σ σ' xs ν wb‖ ≤ R)
    {v : ℝ} (hv_pos : 0 < v) (hv : ‖fullNTKCentredSecondMoment σ σ' xs ν‖ ≤ v)
    {t : ℝ} (ht : 0 < t) :
    (Measure.pi (fun _ : Fin k => ν)).real
      {ω | t ≤ ‖empiricalFullNTK σ σ' xs ω - populationFullNTK σ σ' xs ν‖}
    ≤ 2 * NTK.matrix_bernstein_bound n t (v / k) (R / k) := by
  classical
  have hk' : (0 : ℝ) < k := by exact_mod_cast hk
  set D := centredFullNeuronNTKMatrixC σ σ' xs ν with hD
  have hcD : Continuous D := continuous_centredFull hσ_cont hσ'_cont xs ν
  set X : Fin k → (EuclideanSpace ℝ (Fin d) × ℝ) → Matrix (Fin n) (Fin n) ℂ :=
    fun _ wb => (1 / (k : ℝ)) • D wb with hX
  have hXeq : ∀ i wb, X i wb =
      centeredNeuronNTKSummand σ xs ν k wb + centeredGradNeuronNTKSummand σ' xs ν k wb :=
    fun _ wb => centredFull_smul_eq σ σ' xs ν k wb
  have hcX : ∀ i, Continuous (X i) := fun _ => continuous_const.smul hcD
  have hX_herm : ∀ i wb, (X i wb).IsHermitian := fun i wb => by
    rw [hXeq i wb]
    exact (centeredNeuronNTKSummand_isHermitian σ xs ν wb).add
      (centeredGradNeuronNTKSummand_isHermitian σ' xs ν wb)
  have hX_meas : ∀ i, AEStronglyMeasurable (X i) ((fun _ : Fin k => ν) i) :=
    fun i => (hcX i).aestronglyMeasurable
  have hR_nn : 0 ≤ R := (norm_nonneg _).trans (hR 0)
  have hRk : 0 ≤ R / k := by positivity
  have hX_bound : ∀ i wb, ‖X i wb‖ ≤ R / k := fun i wb => by
    simp only [hX, norm_smul, Real.norm_eq_abs, abs_div, abs_one,
      Nat.abs_cast]
    rw [div_mul_eq_mul_div, one_mul]
    exact div_le_div_of_nonneg_right (hR wb) hk'.le
  have hX_center : ∀ i, ∫ wb, X i wb ∂((fun _ : Fin k => ν) i) = 0 := fun i => by
    simp only [hXeq]
    rw [integral_add (centeredNeuronNTKSummand_integrable hσ_cont.measurable hM hσ_bdd xs ν hk)
      (centeredGradNeuronNTKSummand_integrable hσ'_cont.measurable hM' hG_nn hσ'_bdd xs hG ν hk),
      centeredNeuronNTKSummand_integral_eq_zero hσ_cont.measurable hM hσ_bdd xs ν hk,
      centeredGradNeuronNTKSummand_integral_eq_zero hσ'_cont.measurable hM' hG_nn hσ'_bdd xs hG
        ν hk, add_zero]
  have hvk : 0 < v / k := by positivity
  -- Variance: `∑ᵢ E[Xᵢ²] = (1/k) E[(A - EA)²] ≤ (v/k) • 1`.
  have hX_var : ∑ i, ∫ wb, X i wb * X i wb ∂((fun _ : Fin k => ν) i) ≤
      (v / k) • (1 : Matrix (Fin n) (Fin n) ℂ) := by
    have hsum : ∑ i, ∫ wb, X i wb * X i wb ∂((fun _ : Fin k => ν) i) =
        (1 / (k : ℝ)) • fullNTKCentredSecondMoment σ σ' xs ν := by
      have : ∀ i : Fin k, ∫ wb, X i wb * X i wb ∂((fun _ : Fin k => ν) i) =
          ((1 / (k : ℝ)) * (1 / (k : ℝ))) • fullNTKCentredSecondMoment σ σ' xs ν := by
        intro i
        simp only [hX, smul_mul_smul]
        rw [integral_smul]
        rfl
      rw [Finset.sum_congr rfl fun i _ => this i, Finset.sum_const, Finset.card_univ,
        Fintype.card_fin, ← Nat.cast_smul_eq_nsmul ℝ, smul_smul]
      congr 1
      field_simp
    rw [hsum]
    have hS := (fullNTKCentredSecondMoment_posSemidef hσ_cont hσ'_cont xs ν hR)
    have h1 : fullNTKCentredSecondMoment σ σ' xs ν ≤ v • (1 : Matrix (Fin n) (Fin n) ℂ) :=
      hS.le_norm_smul_one_of_isHermitian.trans (Matrix.real_smul_one_le_smul_one hv)
    have h2 := smul_le_smul_of_nonneg_left h1 (by positivity : (0 : ℝ) ≤ 1 / (k : ℝ))
    rwa [smul_smul, one_div_mul_eq_div] at h2
  -- Regularity side conditions.
  set S : (Fin k → EuclideanSpace ℝ (Fin d) × ℝ) → Matrix (Fin n) (Fin n) ℂ :=
    fun ω => ∑ i, X i (ω i) with hS_def
  have hcS : Continuous S :=
    continuous_finset_sum _ fun i _ => (hcX i).comp (continuous_apply i)
  have hcSn : Continuous fun ω : Fin k → EuclideanSpace ℝ (Fin d) × ℝ => ∑ i, -(X i (ω i)) :=
    continuous_finset_sum _ fun i _ => ((hcX i).comp (continuous_apply i)).neg
  have hbS : ∀ ω, ‖S ω‖ ≤ Fintype.card (Fin k) * (R / k) :=
    fun ω => norm_sum_le_card_mul fun i => hX_bound i (ω i)
  have hbSn : ∀ ω : Fin k → EuclideanSpace ℝ (Fin d) × ℝ,
      ‖∑ i, -(X i (ω i))‖ ≤ Fintype.card (Fin k) * (R / k) :=
    fun ω => norm_sum_le_card_mul fun i => (norm_neg _).le.trans (hX_bound i (ω i))
  have hHS : ∀ ω : Fin k → EuclideanSpace ℝ (Fin d) × ℝ, (∑ i, X i (ω i)).IsHermitian :=
    fun ω => isHermitian_sum' fun i => hX_herm i (ω i)
  have hbern := Matrix.bernstein_op_norm_full (fun _ : Fin k => ν) X hX_herm hX_meas (R / k)
    hRk hX_bound hX_center (v / k) hvk hX_var t ht hHS
    (continuous_supEigenvalues hcS hHS).measurable.aemeasurable
    (continuous_supEigenvalues hcS.neg fun ω => (hHS ω).neg).measurable.aemeasurable
    (integrable_re_trace_exp_smul hcS hbS _) (integrable_re_trace_exp_smul hcSn hbSn _)
  rw [Fintype.card_fin] at hbern
  -- Identify the event.
  have hsumeq : ∀ ω : Fin k → EuclideanSpace ℝ (Fin d) × ℝ, ∑ i, X i (ω i) =
      (empiricalFullNTK σ σ' xs ω - populationFullNTK σ σ' xs ν).map (fun r : ℝ => (r : ℂ)) := by
    intro ω
    simp only [hXeq]
    rw [Finset.sum_add_distrib, sum_centeredNeuronNTKSummand_eq_deviation σ xs ν hk ω,
      sum_centeredGradNeuronNTKSummand_eq_deviation σ' xs ν hk ω, ← Matrix.map_add _
        (fun a b => by push_cast; ring)]
    congr 1
    simp only [empiricalFullNTK, populationFullNTK]
    abel
  have hset : {ω : Fin k → EuclideanSpace ℝ (Fin d) × ℝ |
      t ≤ ‖empiricalFullNTK σ σ' xs ω - populationFullNTK σ σ' xs ν‖} =
      {ω | t ≤ ‖∑ i, X i (ω i)‖} := by
    ext ω
    rw [Set.mem_setOf_eq, Set.mem_setOf_eq, hsumeq ω, Matrix.l2_opNorm_map_complex_ofReal]
  rw [hset]
  exact hbern

/-- **Initial coercivity with high probability, parametric variance proxy.**

Same as `empiricalFullNTK_coercive_whp`, but the two block-wise Bernstein
width conditions are replaced by the single condition
`ntkBernsteinWidthProxy n v R (lam₀/2) δ ≤ k`, where `R` bounds the centred
per-pair full NTK matrix `‖A(w,b) - E A‖` and `v > 0` bounds the centred
second moment `‖E[(A - E A)²]‖`. -/
theorem empiricalFullNTK_coercive_whp_proxy {k : ℕ} [Nonempty (Fin n)] (hk : 0 < k)
    {σ σ' : ℝ → ℝ}
    (hσ_cont : Continuous σ) {M : ℝ} (hM : 0 < M) (hσ_bdd : ∀ z, |σ z| ≤ M)
    (hσ'_cont : Continuous σ') {M' : ℝ} (hM' : 0 < M') (hσ'_bdd : ∀ z, |σ' z| ≤ M')
    (xs : Fin n → EuclideanSpace ℝ (Fin d)) {X : ℝ} (hX_pos : 0 < X)
    (hX : ∀ i, ‖xs i‖ ≤ X)
    {ν : Measure (EuclideanSpace ℝ (Fin d) × ℝ)} [IsProbabilityMeasure ν]
    {R : ℝ} (hR : ∀ wb, ‖centredFullNeuronNTKMatrixC σ σ' xs ν wb‖ ≤ R)
    {v : ℝ} (hv_pos : 0 < v) (hv : ‖fullNTKCentredSecondMoment σ σ' xs ν‖ ≤ v)
    {lam₀ : ℝ} (hlam : 0 < lam₀)
    (hpop : lam₀ • (1 : Matrix (Fin n) (Fin n) ℝ) ≤ populationFullNTK σ σ' xs ν)
    {δ : ℝ} (hδ : 0 < δ)
    (hW : ntkBernsteinWidthProxy n v R (lam₀ / 2) δ ≤ k) :
    1 - δ ≤ (Measure.pi (fun _ : Fin k => ν)).real
      {ω | (lam₀ / 2) • (1 : Matrix (Fin n) (Fin n) ℝ) ≤ empiricalFullNTK σ σ' xs ω} := by
  classical
  set μ := Measure.pi (fun _ : Fin k => ν)
  have hn : 0 < n := Fin.pos_iff_nonempty.mpr inferInstance
  have hG : ∀ a b : Fin n, |inner ℝ (xs a) (xs b)| ≤ X ^ 2 := by
    intro a b
    refine (abs_real_inner_le_norm _ _).trans ?_
    rw [sq]
    exact mul_le_mul (hX a) (hX b) (norm_nonneg _) hX_pos.le
  have hR_nn : 0 ≤ R := (norm_nonneg _).trans (hR 0)
  set bad := {ω : Fin k → EuclideanSpace ℝ (Fin d) × ℝ |
    lam₀ / 2 ≤ ‖empiricalFullNTK σ σ' xs ω - populationFullNTK σ σ' xs ν‖} with hbad
  have hbern := empiricalFullNTK_matrix_bernstein_proxy hk hσ_cont hM.le hσ_bdd hσ'_cont hM'.le
    hσ'_bdd xs (by positivity) hG hR hv_pos hv (half_pos hlam)
  have h1 := two_mul_matrix_bernstein_bound_le_proxy hn hk hv_pos hR_nn (half_pos hlam) hδ hW
  have hbad_le : μ.real bad ≤ δ := hbern.trans h1
  have hsub : Set.univ ⊆
      {ω | (lam₀ / 2) • (1 : Matrix (Fin n) (Fin n) ℝ) ≤ empiricalFullNTK σ σ' xs ω} ∪ bad := by
    intro ω _
    by_cases hω : ω ∈ bad
    · exact Or.inr hω
    · left
      have hlt : ‖populationFullNTK σ σ' xs ν - empiricalFullNTK σ σ' xs ω‖ ≤ lam₀ / 2 := by
        rw [norm_sub_rev]
        exact (lt_of_not_ge hω).le
      have := NTK.real_le_smul_one_perturb (populationFullNTK_isHermitian σ σ' xs ν)
        (empiricalFullNTK_isHermitian σ σ' xs ω) hpop hlt
      rwa [show lam₀ - lam₀ / 2 = lam₀ / 2 by ring] at this
  have hone : (1 : ℝ) ≤ μ.real
      ({ω | (lam₀ / 2) • (1 : Matrix (Fin n) (Fin n) ℝ) ≤ empiricalFullNTK σ σ' xs ω} ∪ bad) := by
    rw [← probReal_univ (μ := μ)]
    exact measureReal_mono hsub
  have hunion := measureReal_union_le (μ := μ)
    {ω | (lam₀ / 2) • (1 : Matrix (Fin n) (Fin n) ℝ) ≤ empiricalFullNTK σ σ' xs ω} bad
  linarith

/-- **Initial coercivity of the antisymmetric initialisation, parametric
variance proxy.** -/
theorem fullTrainingKernel_antisymInit_coercive_whp_proxy {k : ℕ} [Nonempty (Fin n)]
    (hk : 0 < k) {σ σ' : ℝ → ℝ}
    (hσ_cont : Continuous σ) {M : ℝ} (hM : 0 < M) (hσ_bdd : ∀ z, |σ z| ≤ M)
    (hσ'_cont : Continuous σ') {M' : ℝ} (hM' : 0 < M') (hσ'_bdd : ∀ z, |σ' z| ≤ M')
    (xs : Fin n → EuclideanSpace ℝ (Fin d)) {X : ℝ} (hX_pos : 0 < X)
    (hX : ∀ i, ‖xs i‖ ≤ X)
    {ν : Measure (EuclideanSpace ℝ (Fin d) × ℝ)} [IsProbabilityMeasure ν]
    {R : ℝ} (hR : ∀ wb, ‖centredFullNeuronNTKMatrixC σ σ' xs ν wb‖ ≤ R)
    {v : ℝ} (hv_pos : 0 < v) (hv : ‖fullNTKCentredSecondMoment σ σ' xs ν‖ ≤ v)
    {lam₀ : ℝ} (hlam : 0 < lam₀)
    (hpop : lam₀ • (1 : Matrix (Fin n) (Fin n) ℝ) ≤ populationFullNTK σ σ' xs ν)
    {δ : ℝ} (hδ : 0 < δ)
    (hW : ntkBernsteinWidthProxy n v R (lam₀ / 2) δ ≤ k) :
    1 - δ ≤ (Measure.pi (fun _ : Fin k => ν)).real
      {ω | (lam₀ / 2) • (1 : Matrix (Fin n) (Fin n) ℝ) ≤
        fullTrainingKernel σ σ' (antisymInitBias ω) (antisymInitParam ω) xs} := by
  simp_rw [fullTrainingKernel_antisymInit]
  exact empiricalFullNTK_coercive_whp_proxy hk hσ_cont hM hσ_bdd hσ'_cont hM' hσ'_bdd xs
    hX_pos hX hR hv_pos hv hlam hpop hδ hW

/-- **The old block-wise width conditions imply the proxy width condition**
with the standard proxy: range `R = n (a + b)` and variance `v = R²`, where
`a = M²`, `b = M'² X²` are the two block envelopes. -/
theorem ntkBernsteinWidthProxy_le_of_ntkBernsteinWidth {k : ℕ} (hn : 0 < n) {a b lam₀ δ : ℝ}
    (ha : 0 < a) (hb : 0 < b) (hlam : 0 < lam₀) (hδ : 0 < δ)
    (hWa : ntkBernsteinWidth n a (lam₀ / 4) δ ≤ k)
    (hWb : ntkBernsteinWidth n b (lam₀ / 4) δ ≤ k) :
    ntkBernsteinWidthProxy n (((n : ℝ) * (a + b)) ^ 2) ((n : ℝ) * (a + b)) (lam₀ / 2) δ ≤ k := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  set m := max a b with hm
  have hWm : ntkBernsteinWidth n m (lam₀ / 4) δ ≤ k := by
    rcases max_choice a b with h | h <;> rw [hm, h] <;> assumption
  have ham : a ≤ m := le_max_left _ _
  have hbm : b ≤ m := le_max_right _ _
  have hm0 : 0 < m := lt_of_lt_of_le ha ham
  set L4 := Real.log (4 * (n : ℝ) / δ) with hL4
  set L8 := Real.log (8 * (n : ℝ) / δ) with hL8
  have hP : 0 ≤ (2 * ((n : ℝ) * (a + b)) ^ 2 + 2 * ((n : ℝ) * (a + b)) * (lam₀ / 2) / 3) /
      (lam₀ / 2) ^ 2 := by positivity
  unfold ntkBernsteinWidthProxy
  rw [← hL4, mul_div_assoc]
  rcases le_or_gt L4 0 with hL | hL
  · exact (mul_nonpos_of_nonpos_of_nonneg hL hP).trans (Nat.cast_nonneg k)
  · refine le_trans ?_ hWm
    unfold ntkBernsteinWidth
    rw [← hL8]
    have hL48 : L4 ≤ L8 := Real.log_le_log (by positivity)
      (div_le_div_of_nonneg_right (by linarith) hδ.le)
    have hPQ : (2 * ((n : ℝ) * (a + b)) ^ 2 + 2 * ((n : ℝ) * (a + b)) * (lam₀ / 2) / 3) /
        (lam₀ / 2) ^ 2 ≤ 2 * (4 * (n : ℝ) ^ 2 * m ^ 2 + 2 * (n : ℝ) * m * (lam₀ / 4) / 3) /
          (lam₀ / 4) ^ 2 := by
      rw [div_le_div_iff₀ (by positivity) (by positivity)]
      have hab : a + b ≤ 2 * m := by linarith
      have hab0 : 0 < a + b := by linarith
      have h1 : (a + b) ^ 2 ≤ (2 * m) ^ 2 := pow_le_pow_left₀ hab0.le hab 2
      have hl2 : 0 < lam₀ ^ 2 := by positivity
      have hn2 : 0 < (n : ℝ) ^ 2 := by positivity
      have e1 := mul_le_mul_of_nonneg_left h1 (mul_pos hn2 hl2).le
      have e2 := mul_le_mul_of_nonneg_left hab (mul_pos hn' (pow_pos hlam 3)).le
      have e3 : 0 ≤ (n : ℝ) ^ 2 * lam₀ ^ 2 * m ^ 2 := by positivity
      have e4 : 0 ≤ (n : ℝ) * lam₀ ^ 3 * m := by positivity
      nlinarith [e1, e2, e3, e4]
    calc L4 * ((2 * ((n : ℝ) * (a + b)) ^ 2 + 2 * ((n : ℝ) * (a + b)) * (lam₀ / 2) / 3) /
          (lam₀ / 2) ^ 2)
        ≤ L8 * (2 * (4 * (n : ℝ) ^ 2 * m ^ 2 + 2 * (n : ℝ) * m * (lam₀ / 4) / 3) /
          (lam₀ / 4) ^ 2) := mul_le_mul hL48 hPQ hP (hL.le.trans hL48)
      _ = _ := by ring

end Bernstein

section Main

/-- **End-to-end lazy training, uniform in time, with the row-covariance
(parametric variance-proxy) width condition.**

Identical to `fullNet_gradient_flow_lazy_training_whp_exists_uniform` except
that the two block-wise Bernstein width hypotheses `hWσ`, `hWσ'` are replaced
by: a range `R ≥ ‖A(w,b) - E A‖` for the per-pair full NTK matrix
`A = neuronNTK σ + gradNeuronNTK σ'`, a variance proxy
`v ≥ ‖E[(A - E A)²]‖` (`v > 0`), and the single width condition
`k ≥ log (4 n / δ) (2 v + 2 R (lam₀/2) / 3) / (lam₀/2)²`. -/
theorem fullNet_gradient_flow_lazy_training_whp_exists_uniform_rowcov
    {n k : ℕ} [Nonempty (Fin n)] (hk : 0 < k)
    (σ : ℝ → ℝ) (hσ : Differentiable ℝ σ)
    {M M' : ℝ} (hM : 0 < M) (hM' : 0 < M')
    (hσ_bdd : ∀ z, |σ z| ≤ M) (hσ'_bdd : ∀ z, |deriv σ z| ≤ M')
    {Lσ' : NNReal} (hσ'_lip : LipschitzWith Lσ' (deriv σ))
    (y : Fin n → ℝ) (xs : Fin n → EuclideanSpace ℝ (Fin d))
    {X : ℝ} (hX_pos : 0 < X) (hX : ∀ i, ‖xs i‖ ≤ X)
    {ν : Measure (EuclideanSpace ℝ (Fin d) × ℝ)} [IsProbabilityMeasure ν]
    {lam₀ : ℝ} (hlam : 0 < lam₀)
    (hpop : lam₀ • (1 : Matrix (Fin n) (Fin n) ℝ) ≤ populationFullNTK σ (deriv σ) xs ν)
    {δ : ℝ} (hδ : 0 < δ)
    {R : ℝ} (hR : ∀ wb, ‖centredFullNeuronNTKMatrixC σ (deriv σ) xs ν wb‖ ≤ R)
    {v : ℝ} (hv_pos : 0 < v) (hv : ‖fullNTKCentredSecondMoment σ (deriv σ) xs ν‖ ≤ v)
    (hW : ntkBernsteinWidthProxy n v R (lam₀ / 2) δ ≤ k)
    (hW₁ : gfMovementBound n (k + k) (lam₀ / 2) M M' X
      ‖(EuclideanSpace.equiv (Fin n) ℝ).symm y‖ < 1)
    (hW₂ : (n : ℝ) * gfDriftConst M M' Lσ' X *
      gfMovementBound n (k + k) (lam₀ / 2) M M' X
        ‖(EuclideanSpace.equiv (Fin n) ℝ).symm y‖ < lam₀ / 4) :
    ∃ G : Set (Fin k → EuclideanSpace ℝ (Fin d) × ℝ), MeasurableSet G ∧
      1 - δ ≤ (Measure.pi (fun _ : Fin k => ν)).real G ∧
      ∀ ω ∈ G, ∀ T : ℝ,
        (∃ θ : ℝ → Param d (k + k), θ 0 = antisymInitParam ω ∧ ContinuousOn θ (Icc 0 T) ∧
          ∀ t ∈ Ico 0 T, HasDerivWithinAt θ
            (gfFieldFullNet σ (antisymInitBias ω) y xs (θ t)) (Ici t) t) ∧
        (∀ θ θ' : ℝ → Param d (k + k), θ 0 = antisymInitParam ω →
          θ' 0 = antisymInitParam ω → ContinuousOn θ (Icc 0 T) →
          ContinuousOn θ' (Icc 0 T) →
          (∀ t ∈ Ico 0 T, HasDerivWithinAt θ
            (gfFieldFullNet σ (antisymInitBias ω) y xs (θ t)) (Ici t) t) →
          (∀ t ∈ Ico 0 T, HasDerivWithinAt θ'
            (gfFieldFullNet σ (antisymInitBias ω) y xs (θ' t)) (Ici t) t) →
          EqOn θ θ' (Icc 0 T)) ∧
        (∀ θ : ℝ → Param d (k + k), θ 0 = antisymInitParam ω → ContinuousOn θ (Icc 0 T) →
          (∀ t ∈ Ico 0 T, HasDerivWithinAt θ
            (gfFieldFullNet σ (antisymInitBias ω) y xs (θ t)) (Ici t) t) →
          ∀ t ∈ Icc 0 T,
            ‖residualFullNet σ (antisymInitBias ω) y xs (θ t)‖ ^ 2 ≤
              ‖(EuclideanSpace.equiv (Fin n) ℝ).symm y‖ ^ 2 *
                Real.exp (-(lam₀ / 2 * t))) := by
  refine ⟨_, measurableSet_setOf_antisymInit_coercive hσ.continuous
    hσ'_lip.continuous xs (lam₀ / 2), ?_, fun ω hω T => ?_⟩
  · exact fullTrainingKernel_antisymInit_coercive_whp_proxy hk hσ.continuous hM hσ_bdd
      hσ'_lip.continuous hM' hσ'_bdd xs hX_pos hX hR hv_pos hv hlam hpop hδ hW
  · exact fullNet_gradient_flow_on_antisymInit_coercive hk σ hσ hσ_bdd hσ'_bdd hσ'_lip y xs
      hX hlam hW₁ hW₂ T ω hω

/-- **`tanh` instance** of `fullNet_gradient_flow_lazy_training_whp_exists_uniform_rowcov`
(`M = M' = 1`, `Lip(σ') ≤ 1`). -/
theorem fullNet_gradient_flow_lazy_training_whp_exists_uniform_rowcov_tanh
    {n k : ℕ} [Nonempty (Fin n)] (hk : 0 < k)
    (y : Fin n → ℝ) (xs : Fin n → EuclideanSpace ℝ (Fin d))
    {X : ℝ} (hX_pos : 0 < X) (hX : ∀ i, ‖xs i‖ ≤ X)
    {ν : Measure (EuclideanSpace ℝ (Fin d) × ℝ)} [IsProbabilityMeasure ν]
    {lam₀ : ℝ} (hlam : 0 < lam₀)
    (hpop : lam₀ • (1 : Matrix (Fin n) (Fin n) ℝ) ≤
      populationFullNTK Real.tanh (deriv Real.tanh) xs ν)
    {δ : ℝ} (hδ : 0 < δ)
    {R : ℝ} (hR : ∀ wb, ‖centredFullNeuronNTKMatrixC Real.tanh (deriv Real.tanh) xs ν wb‖ ≤ R)
    {v : ℝ} (hv_pos : 0 < v)
    (hv : ‖fullNTKCentredSecondMoment Real.tanh (deriv Real.tanh) xs ν‖ ≤ v)
    (hW : ntkBernsteinWidthProxy n v R (lam₀ / 2) δ ≤ k)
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
  fullNet_gradient_flow_lazy_training_whp_exists_uniform_rowcov hk Real.tanh
    NTK.Tanh.differentiable_tanh one_pos one_pos NTK.Tanh.abs_tanh_le_one
    NTK.Tanh.abs_deriv_tanh_le_one NTK.Tanh.lipschitzWith_deriv_tanh y xs hX_pos hX hlam hpop
    hδ hR hv_pos hv hW hW₁ hW₂

/-- **The row-covariance theorem generalises the original one.** Under exactly
the hypotheses of `fullNet_gradient_flow_lazy_training_whp_exists_uniform`
(the two block-wise Bernstein width conditions), the hypotheses of
`fullNet_gradient_flow_lazy_training_whp_exists_uniform_rowcov` hold with the
standard proxy `R = n (M² + M'² X²)`, `v = R²`; this re-derives the original
conclusion through the new theorem. -/
theorem fullNet_gradient_flow_lazy_training_whp_exists_uniform_of_rowcov
    {n k : ℕ} [Nonempty (Fin n)] (hk : 0 < k)
    (σ : ℝ → ℝ) (hσ : Differentiable ℝ σ)
    {M M' : ℝ} (hM : 0 < M) (hM' : 0 < M')
    (hσ_bdd : ∀ z, |σ z| ≤ M) (hσ'_bdd : ∀ z, |deriv σ z| ≤ M')
    {Lσ' : NNReal} (hσ'_lip : LipschitzWith Lσ' (deriv σ))
    (y : Fin n → ℝ) (xs : Fin n → EuclideanSpace ℝ (Fin d))
    {X : ℝ} (hX_pos : 0 < X) (hX : ∀ i, ‖xs i‖ ≤ X)
    {ν : Measure (EuclideanSpace ℝ (Fin d) × ℝ)} [IsProbabilityMeasure ν]
    {lam₀ : ℝ} (hlam : 0 < lam₀)
    (hpop : lam₀ • (1 : Matrix (Fin n) (Fin n) ℝ) ≤ populationFullNTK σ (deriv σ) xs ν)
    {δ : ℝ} (hδ : 0 < δ)
    (hWσ : ntkBernsteinWidth n (M ^ 2) (lam₀ / 4) δ ≤ k)
    (hWσ' : ntkBernsteinWidth n (M' ^ 2 * X ^ 2) (lam₀ / 4) δ ≤ k)
    (hW₁ : gfMovementBound n (k + k) (lam₀ / 2) M M' X
      ‖(EuclideanSpace.equiv (Fin n) ℝ).symm y‖ < 1)
    (hW₂ : (n : ℝ) * gfDriftConst M M' Lσ' X *
      gfMovementBound n (k + k) (lam₀ / 2) M M' X
        ‖(EuclideanSpace.equiv (Fin n) ℝ).symm y‖ < lam₀ / 4) :
    ∃ G : Set (Fin k → EuclideanSpace ℝ (Fin d) × ℝ), MeasurableSet G ∧
      1 - δ ≤ (Measure.pi (fun _ : Fin k => ν)).real G ∧
      ∀ ω ∈ G, ∀ T : ℝ,
        (∃ θ : ℝ → Param d (k + k), θ 0 = antisymInitParam ω ∧ ContinuousOn θ (Icc 0 T) ∧
          ∀ t ∈ Ico 0 T, HasDerivWithinAt θ
            (gfFieldFullNet σ (antisymInitBias ω) y xs (θ t)) (Ici t) t) ∧
        (∀ θ θ' : ℝ → Param d (k + k), θ 0 = antisymInitParam ω →
          θ' 0 = antisymInitParam ω → ContinuousOn θ (Icc 0 T) →
          ContinuousOn θ' (Icc 0 T) →
          (∀ t ∈ Ico 0 T, HasDerivWithinAt θ
            (gfFieldFullNet σ (antisymInitBias ω) y xs (θ t)) (Ici t) t) →
          (∀ t ∈ Ico 0 T, HasDerivWithinAt θ'
            (gfFieldFullNet σ (antisymInitBias ω) y xs (θ' t)) (Ici t) t) →
          EqOn θ θ' (Icc 0 T)) ∧
        (∀ θ : ℝ → Param d (k + k), θ 0 = antisymInitParam ω → ContinuousOn θ (Icc 0 T) →
          (∀ t ∈ Ico 0 T, HasDerivWithinAt θ
            (gfFieldFullNet σ (antisymInitBias ω) y xs (θ t)) (Ici t) t) →
          ∀ t ∈ Icc 0 T,
            ‖residualFullNet σ (antisymInitBias ω) y xs (θ t)‖ ^ 2 ≤
              ‖(EuclideanSpace.equiv (Fin n) ℝ).symm y‖ ^ 2 *
                Real.exp (-(lam₀ / 2 * t)))  := by
  have hn : 0 < n := Fin.pos_iff_nonempty.mpr inferInstance
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hG : ∀ a b : Fin n, |inner ℝ (xs a) (xs b)| ≤ X ^ 2 := by
    intro a b
    refine (abs_real_inner_le_norm _ _).trans ?_
    rw [sq]
    exact mul_le_mul (hX a) (hX b) (norm_nonneg _) hX_pos.le
  have hR := norm_centredFull_le_tight hσ.continuous hσ'_lip.continuous hM.le hσ_bdd hM'.le
    (sq_nonneg X) hσ'_bdd xs hG ν
  have hR' : ∀ wb, ‖centredFullNeuronNTKMatrixC σ (deriv σ) xs ν wb‖ ≤
      (n : ℝ) * (M ^ 2 + M' ^ 2 * X ^ 2) := fun wb => by
    simpa [mul_assoc] using hR wb
  have hv := norm_fullNTKCentredSecondMoment_le_sq xs ν hR'
  have hW := ntkBernsteinWidthProxy_le_of_ntkBernsteinWidth hn (by positivity : 0 < M ^ 2)
    (by positivity : 0 < M' ^ 2 * X ^ 2) hlam hδ hWσ hWσ'
  exact fullNet_gradient_flow_lazy_training_whp_exists_uniform_rowcov hk σ hσ hM hM' hσ_bdd
    hσ'_bdd hσ'_lip y xs hX_pos hX hlam hpop hδ hR' (by positivity) hv hW hW₁ hW₂

end Main

end ProbabilityTheory
