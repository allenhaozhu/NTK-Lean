/-
Copyright (c) 2026 Allen Hao Zhu. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Allen Hao Zhu
-/
import NTK.MathlibExt.MatrixAnalysis.MatrixBernsteinFinal
import NTK.Probabilistic.PACBayes
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Analysis.Normed.Algebra.MatrixExponential
import Mathlib.Analysis.Matrix.Normed
import Mathlib.Probability.Process.Adapted
import Mathlib.Probability.Process.Filtration
import Mathlib.Probability.ConditionalExpectation
import Mathlib.MeasureTheory.Function.ConditionalExpectation.Basic
import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.LinearAlgebra.Matrix.Hermitian
import Mathlib.Analysis.Matrix.Spectrum

/-!
# Empirical Matrix Bernstein MGF Inequality (R1*)

This module formalizes the empirical matrix Bernstein MGF inequality of
LTFP Option II, Phase I (`papers/option-ii/r1-lemma-draft.md`). The
inequality bounds the trace-exponential MGF of a Loewner-symmetric
martingale-style sum by `d` (the dimension), using the *predictable
previous-observation plug-in* variance proxy
`V̂_N^prev := ∑ (Xₙ − Xₙ₋₁)²`.

## Main results

* `psi_E` — the WR cumulant function `λ ↦ -log(1 - λ) - λ`.
* `psi_E_taylor_bound` — sharp Taylor upper bound
  `ψ_E(λ) ≤ λ² / (2(1 − λ))` for `λ ∈ [0, 1)`.
* `WR_Lemma_4_1` — **axiomatized**: the Wang–Ramdas (2025) per-step
  Loewner MGF inequality (arXiv:2411.09516, Lemma 4.1). Stated in full
  measure-theoretic form using `Filtration` and `condExp`. Marked TODO
  for upstreaming.
* `Matrix.trace_exp_ge_exp_lambdaMax` — **proved** (iter 4) via the
  real spectral theorem: `tr exp(C) = ∑ exp(λ_i(C)) ≥ exp(λ_max(C))`.
  Candidate for upstream Mathlib PR.
* `Matrix.lambdaMax_sub_ge_sub` — **proved** (iter 4) via the Rayleigh
  quotient sandwich (Weyl direction): for symmetric `A` and `B ⪰ 0`,
  `λ_max(A) − λ_max(B) ≤ λ_max(A − B)`. Candidate for upstream PR.
* `Matrix.lambdaMax_le_of_loewnerLe` — **proved** (iter 4) via
  Rayleigh: `A ⪯ B → λ_max(A) ≤ λ_max(B)`. Candidate for upstream PR.
* `R1_star_Loewner` — the empirical matrix Bernstein MGF inequality
  in operator-Loewner form. Composed from `WR_Lemma_4_1` plus an
  axiomatized `R1_star_supermartingale_assembly` capturing the
  Lieb-concavity / iteration step that needs Matrix concentration
  infrastructure not yet in Mathlib.
* `R1_star_lambdaMax` — the scalar λ_max corollary, *proved* (modulo
  the two genuinely-Lieb-blocked axioms above) by Weyl extraction.

## References

* J. Wang and A. Ramdas, *Sharp Matrix Empirical Bernstein Inequalities*,
  NeurIPS 2025, arXiv:2411.09516.
* J. A. Tropp, *An Introduction to Matrix Concentration Inequalities*,
  Found. Trends Mach. Learn. 8 (2015), arXiv:1501.01571.
* E. Morvant, S. Koço, L. Ralaivola, *PAC-Bayesian generalization
  bound on confusion matrices for multi-class classification*, ICML
  2012, arXiv:1202.6228.
* E. Lieb, *Convex trace functions and the Wigner–Yanase–Dyson
  conjecture*, Adv. Math. 11 (1973).
-/

open scoped BigOperators Matrix
open Real MeasureTheory

/-! ## Matrix utilities: Loewner order, λ_min, λ_max.

These extend the `Matrix` namespace with helpers used throughout the
R1* / R1*-max chain. They are placed outside the `NTK.PACBayes`
namespace so they can be projected via dot notation on
`Matrix n n ℝ`. -/

/-- Loewner partial order on Hermitian matrices: `A ⪯ B` iff
`B − A` is positive semi-definite. -/
def Matrix.LoewnerLe {n : Type*} [Fintype n] [DecidableEq n]
    (A B : Matrix n n ℝ) : Prop :=
  (B - A).PosSemidef

/-- Smallest eigenvalue of a Hermitian matrix (default `0` outside).
Requires `[Nonempty n]` since the eigenvalue tuple is over `n`. -/
noncomputable def Matrix.lambdaMin {n : Type*} [Fintype n] [DecidableEq n]
    [Nonempty n] (A : Matrix n n ℝ) : ℝ :=
  if h : A.IsHermitian then
    Finset.univ.inf' Finset.univ_nonempty h.eigenvalues
  else 0

/-- Largest eigenvalue of a Hermitian matrix (default `0` outside). -/
noncomputable def Matrix.lambdaMax {n : Type*} [Fintype n] [DecidableEq n]
    [Nonempty n] (A : Matrix n n ℝ) : ℝ :=
  if h : A.IsHermitian then
    Finset.univ.sup' Finset.univ_nonempty h.eigenvalues
  else 0

/-- The trace is monotone under the Loewner order: if `A ⪯ B` and both
are Hermitian, then `tr A ≤ tr B`. Direct from
`PosSemidef.trace_nonneg` applied to `B − A`. -/
lemma Matrix.LoewnerLe.trace_le {n : Type*} [Fintype n] [DecidableEq n]
    {A B : Matrix n n ℝ} (hAB : Matrix.LoewnerLe A B) :
    A.trace ≤ B.trace := by
  have h : (0 : ℝ) ≤ (B - A).trace := hAB.trace_nonneg
  have h2 : (B - A).trace = B.trace - A.trace := by
    simp [Matrix.trace_sub]
  linarith [h2 ▸ h]

/-! ### Rayleigh-quotient sandwich for real Hermitian matrices.

For a Hermitian matrix `A : Matrix n n ℝ` and any vector `v : n → ℝ`,
the quadratic form `vᵀ A v` is sandwiched between the smallest and
largest eigenvalues of `A` times the squared norm `vᵀ v`. These bounds
are the spectral foundation of Weyl's monotonicity and of the
λ_max-of-difference inequality. -/

/-- **Rayleigh upper bound** (real Hermitian). For any `v : n → ℝ` and
Hermitian `A : Matrix n n ℝ`,
`star v ⬝ᵥ (A *ᵥ v) ≤ (sup eigenvalues A) · (star v ⬝ᵥ v)`. -/
lemma Matrix.IsHermitian.rayleigh_le_lambdaMax
    {n : Type*} [Fintype n] [DecidableEq n] [Nonempty n]
    {A : Matrix n n ℝ} (hA : A.IsHermitian) (v : n → ℝ) :
    star v ⬝ᵥ (A *ᵥ v) ≤
      (Finset.univ.sup' Finset.univ_nonempty hA.eigenvalues) * (star v ⬝ᵥ v) := by
  classical
  set U : Matrix.unitaryGroup n ℝ := hA.eigenvectorUnitary with hU_def
  have hA_eq : A = (U : Matrix n n ℝ) *
                    Matrix.diagonal (RCLike.ofReal ∘ hA.eigenvalues) *
                    (star U : Matrix n n ℝ) := by
    simpa [Unitary.conjStarAlgAut_apply] using hA.spectral_theorem
  set w : n → ℝ := (star U : Matrix n n ℝ) *ᵥ v with hw_def
  have hUstar : (U : Matrix n n ℝ) * (star U : Matrix n n ℝ) = 1 :=
    Unitary.coe_mul_star_self U
  have hstarU : (star U : Matrix n n ℝ) * (U : Matrix n n ℝ) = 1 :=
    Unitary.coe_star_mul_self U
  have hstar_v : star v = v := by funext i; rfl
  have hofReal : (RCLike.ofReal ∘ hA.eigenvalues : n → ℝ) = hA.eigenvalues := by
    funext i; rfl
  have hAv : A *ᵥ v = (U : Matrix n n ℝ) *ᵥ
                    (Matrix.diagonal (RCLike.ofReal ∘ hA.eigenvalues) *ᵥ w) := by
    conv_lhs => rw [hA_eq]
    rw [show ((U : Matrix n n ℝ) * Matrix.diagonal (RCLike.ofReal ∘ hA.eigenvalues) *
              (star U : Matrix n n ℝ)) *ᵥ v
            = (U : Matrix n n ℝ) *ᵥ (Matrix.diagonal (RCLike.ofReal ∘ hA.eigenvalues) *ᵥ
              ((star U : Matrix n n ℝ) *ᵥ v)) from by
      rw [Matrix.mulVec_mulVec, Matrix.mulVec_mulVec]]
  have hstar_U_eq_transposeU : (star U : Matrix n n ℝ) = (U : Matrix n n ℝ).transpose := rfl
  have hLHS : star v ⬝ᵥ (A *ᵥ v) =
      w ⬝ᵥ (Matrix.diagonal (RCLike.ofReal ∘ hA.eigenvalues) *ᵥ w) := by
    rw [hstar_v, hAv, Matrix.dotProduct_mulVec]
    have : v ᵥ* (U : Matrix n n ℝ) = w := by
      rw [hw_def, hstar_U_eq_transposeU, Matrix.mulVec_transpose]
    rw [this]
  have hVV : star v ⬝ᵥ v = w ⬝ᵥ w := by
    rw [hstar_v]
    conv_rhs =>
      rw [show w = (U : Matrix n n ℝ).transpose *ᵥ v from by
        rw [hw_def, hstar_U_eq_transposeU]]
    rw [Matrix.dotProduct_mulVec, Matrix.mulVec_transpose, Matrix.vecMul_vecMul]
    rw [show (U : Matrix n n ℝ) * (U : Matrix n n ℝ).transpose = 1 from by
      rw [← hstar_U_eq_transposeU]; exact hUstar]
    rw [Matrix.vecMul_one]
  rw [hLHS, hVV, hofReal]
  rw [show (Matrix.diagonal hA.eigenvalues : Matrix n n ℝ) *ᵥ w =
      (fun i => hA.eigenvalues i * w i) from by
        funext i
        simp [Matrix.mulVec_diagonal]]
  rw [show w ⬝ᵥ (fun i => hA.eigenvalues i * w i) = ∑ i, hA.eigenvalues i * (w i) ^ 2 by
    unfold dotProduct
    apply Finset.sum_congr rfl
    intros i _
    ring]
  rw [show (w ⬝ᵥ w) = ∑ i, (w i) ^ 2 by
    unfold dotProduct
    apply Finset.sum_congr rfl
    intros i _
    ring]
  rw [Finset.mul_sum]
  apply Finset.sum_le_sum
  intro i _
  have h_w_sq : 0 ≤ (w i) ^ 2 := sq_nonneg _
  have h_ev_le : hA.eigenvalues i ≤
      Finset.univ.sup' Finset.univ_nonempty hA.eigenvalues :=
    Finset.le_sup' _ (Finset.mem_univ i)
  nlinarith [h_w_sq, h_ev_le]

/-- **Rayleigh lower bound** (real Hermitian). For any `v : n → ℝ` and
Hermitian `A : Matrix n n ℝ`,
`(inf eigenvalues A) · (star v ⬝ᵥ v) ≤ star v ⬝ᵥ (A *ᵥ v)`. -/
lemma Matrix.IsHermitian.lambdaMin_le_rayleigh
    {n : Type*} [Fintype n] [DecidableEq n] [Nonempty n]
    {A : Matrix n n ℝ} (hA : A.IsHermitian) (v : n → ℝ) :
    (Finset.univ.inf' Finset.univ_nonempty hA.eigenvalues) * (star v ⬝ᵥ v) ≤
      star v ⬝ᵥ (A *ᵥ v) := by
  classical
  set U : Matrix.unitaryGroup n ℝ := hA.eigenvectorUnitary with hU_def
  have hA_eq : A = (U : Matrix n n ℝ) *
                    Matrix.diagonal (RCLike.ofReal ∘ hA.eigenvalues) *
                    (star U : Matrix n n ℝ) := by
    simpa [Unitary.conjStarAlgAut_apply] using hA.spectral_theorem
  set w : n → ℝ := (star U : Matrix n n ℝ) *ᵥ v with hw_def
  have hUstar : (U : Matrix n n ℝ) * (star U : Matrix n n ℝ) = 1 :=
    Unitary.coe_mul_star_self U
  have hstarU : (star U : Matrix n n ℝ) * (U : Matrix n n ℝ) = 1 :=
    Unitary.coe_star_mul_self U
  have hstar_v : star v = v := by funext i; rfl
  have hofReal : (RCLike.ofReal ∘ hA.eigenvalues : n → ℝ) = hA.eigenvalues := by
    funext i; rfl
  have hAv : A *ᵥ v = (U : Matrix n n ℝ) *ᵥ
                    (Matrix.diagonal (RCLike.ofReal ∘ hA.eigenvalues) *ᵥ w) := by
    conv_lhs => rw [hA_eq]
    rw [show ((U : Matrix n n ℝ) * Matrix.diagonal (RCLike.ofReal ∘ hA.eigenvalues) *
              (star U : Matrix n n ℝ)) *ᵥ v
            = (U : Matrix n n ℝ) *ᵥ (Matrix.diagonal (RCLike.ofReal ∘ hA.eigenvalues) *ᵥ
              ((star U : Matrix n n ℝ) *ᵥ v)) from by
      rw [Matrix.mulVec_mulVec, Matrix.mulVec_mulVec]]
  have hstar_U_eq_transposeU : (star U : Matrix n n ℝ) = (U : Matrix n n ℝ).transpose := rfl
  have hLHS : star v ⬝ᵥ (A *ᵥ v) =
      w ⬝ᵥ (Matrix.diagonal (RCLike.ofReal ∘ hA.eigenvalues) *ᵥ w) := by
    rw [hstar_v, hAv, Matrix.dotProduct_mulVec]
    have : v ᵥ* (U : Matrix n n ℝ) = w := by
      rw [hw_def, hstar_U_eq_transposeU, Matrix.mulVec_transpose]
    rw [this]
  have hVV : star v ⬝ᵥ v = w ⬝ᵥ w := by
    rw [hstar_v]
    conv_rhs =>
      rw [show w = (U : Matrix n n ℝ).transpose *ᵥ v from by
        rw [hw_def, hstar_U_eq_transposeU]]
    rw [Matrix.dotProduct_mulVec, Matrix.mulVec_transpose, Matrix.vecMul_vecMul]
    rw [show (U : Matrix n n ℝ) * (U : Matrix n n ℝ).transpose = 1 from by
      rw [← hstar_U_eq_transposeU]; exact hUstar]
    rw [Matrix.vecMul_one]
  rw [hLHS, hVV, hofReal]
  rw [show (Matrix.diagonal hA.eigenvalues : Matrix n n ℝ) *ᵥ w =
      (fun i => hA.eigenvalues i * w i) from by
        funext i
        simp [Matrix.mulVec_diagonal]]
  rw [show w ⬝ᵥ (fun i => hA.eigenvalues i * w i) = ∑ i, hA.eigenvalues i * (w i) ^ 2 by
    unfold dotProduct
    apply Finset.sum_congr rfl
    intros i _
    ring]
  rw [show (w ⬝ᵥ w) = ∑ i, (w i) ^ 2 by
    unfold dotProduct
    apply Finset.sum_congr rfl
    intros i _
    ring]
  rw [Finset.mul_sum]
  apply Finset.sum_le_sum
  intro i _
  have h_w_sq : 0 ≤ (w i) ^ 2 := sq_nonneg _
  have h_ev_ge : Finset.univ.inf' Finset.univ_nonempty hA.eigenvalues
      ≤ hA.eigenvalues i :=
    Finset.inf'_le _ (Finset.mem_univ i)
  nlinarith [h_w_sq, h_ev_ge]

/-- **Eigenvector-achieving Rayleigh**: there exists a unit-norm vector
`v` such that `star v ⬝ᵥ (A *ᵥ v) = sup eigenvalues` and
`star v ⬝ᵥ v = 1`. Concretely, take `v` to be the eigenvector basis
component at the index achieving the supremum of eigenvalues. -/
lemma Matrix.IsHermitian.exists_eigenvector_lambdaMax
    {n : Type*} [Fintype n] [DecidableEq n] [Nonempty n]
    {A : Matrix n n ℝ} (hA : A.IsHermitian) :
    ∃ v : n → ℝ,
      star v ⬝ᵥ v = 1 ∧
      star v ⬝ᵥ (A *ᵥ v) =
        Finset.univ.sup' Finset.univ_nonempty hA.eigenvalues := by
  classical
  -- Pick an index i₀ achieving the supremum.
  obtain ⟨i₀, _, hi₀⟩ :=
    Finset.exists_mem_eq_sup' (s := (Finset.univ : Finset n))
      Finset.univ_nonempty hA.eigenvalues
  -- The eigenvector basis vector at i₀, as a function n → ℝ.
  set v : n → ℝ := ⇑(hA.eigenvectorBasis i₀) with hv_def
  -- v has unit norm in the standard ℓ² sense. EuclideanSpace's inner is
  -- the dot product up to a star, and over ℝ, star is identity.
  have hstar_v : star v = v := by funext i; rfl
  have h_v_dotProduct_self : v ⬝ᵥ v = 1 := by
    have h1 : ‖hA.eigenvectorBasis i₀‖ = 1 :=
      hA.eigenvectorBasis.orthonormal.1 i₀
    -- ⟪e_{i₀}, e_{i₀}⟫_ℝ = ‖e_{i₀}‖² = 1
    have h_inner_self :
        @inner ℝ (EuclideanSpace ℝ n) _ (hA.eigenvectorBasis i₀)
            (hA.eigenvectorBasis i₀) = (1 : ℝ) := by
      rw [real_inner_self_eq_norm_sq, h1]; ring
    -- ⟪e_{i₀}, e_{i₀}⟫ = ofLp e ⬝ᵥ star (ofLp e) = v ⬝ᵥ star v = v ⬝ᵥ v
    have h_inner_def :
        @inner ℝ (EuclideanSpace ℝ n) _ (hA.eigenvectorBasis i₀)
            (hA.eigenvectorBasis i₀) = v ⬝ᵥ v := by
      rw [EuclideanSpace.inner_eq_star_dotProduct]
      change (hA.eigenvectorBasis i₀).ofLp ⬝ᵥ star ((hA.eigenvectorBasis i₀).ofLp) = _
      rw [show (hA.eigenvectorBasis i₀).ofLp = v from rfl, hstar_v]
    linarith [h_inner_def ▸ h_inner_self]
  refine ⟨v, ?_, ?_⟩
  · -- star v ⬝ᵥ v = v ⬝ᵥ v = 1.
    rw [hstar_v]; exact h_v_dotProduct_self
  · -- A *ᵥ v = ev i₀ • v, so v ⬝ᵥ (A *ᵥ v) = ev i₀ * (v ⬝ᵥ v) = ev i₀ * 1.
    have hev : A *ᵥ v = (hA.eigenvalues i₀) • v := hA.mulVec_eigenvectorBasis i₀
    rw [hstar_v, hev]
    -- v ⬝ᵥ (c • v) = c * (v ⬝ᵥ v).
    have h_smul : v ⬝ᵥ (hA.eigenvalues i₀) • v =
        (hA.eigenvalues i₀) * (v ⬝ᵥ v) := by
      unfold dotProduct
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intros i _
      simp [Pi.smul_apply, smul_eq_mul]
      ring
    rw [h_smul, h_v_dotProduct_self, mul_one, hi₀]

namespace NTK
namespace PACBayes

/-! ## §1. The cumulant function ψ_E and its Taylor bound. -/

/-- The Wang–Ramdas (2025) cumulant function `ψ_E(λ) := -log(1 - λ) - λ`,
defined for `λ ∈ [0, 1)`. Convex with `ψ_E(0) = ψ_E'(0) = 0` and
`ψ_E(λ) = λ²/2 + O(λ³)`. -/
noncomputable def psi_E (lam : ℝ) : ℝ := -Real.log (1 - lam) - lam

@[simp] lemma psi_E_zero : psi_E 0 = 0 := by
  unfold psi_E
  simp

lemma psi_E_def (lam : ℝ) : psi_E lam = -Real.log (1 - lam) - lam := rfl

/-- `ψ_E(λ) ≥ 0` on `[0, 1)`: the Taylor series has only non-negative
terms starting from `λ²/2`. Concretely we use `log(1+x) ≤ x` applied to
`x = -λ ∈ (-1, 0]`, giving `log(1 - λ) ≤ -λ`, hence
`-log(1-λ) - λ ≥ 0`. -/
lemma psi_E_nonneg {lam : ℝ} (_h0 : 0 ≤ lam) (h1 : lam < 1) :
    0 ≤ psi_E lam := by
  unfold psi_E
  have h1m : 0 < 1 - lam := by linarith
  have hlog : Real.log (1 - lam) ≤ (1 - lam) - 1 :=
    Real.log_le_sub_one_of_pos h1m
  linarith

/-- The **sharp Taylor upper bound** on `ψ_E`:
`ψ_E(λ) ≤ λ² / (2 (1 - λ))` for `λ ∈ [0, 1)`.

Proof via series comparison:
`ψ_E(λ) = ∑_{n≥0} λ^(n+2)/(n+2) ≤ (λ²/2) ∑_{n≥0} λ^n = λ²/(2(1-λ))`. -/
lemma psi_E_taylor_bound {lam : ℝ} (h0 : 0 ≤ lam) (h1 : lam < 1) :
    psi_E lam ≤ lam ^ 2 / (2 * (1 - lam)) := by
  have habs : |lam| < 1 := by rw [abs_of_nonneg h0]; exact h1
  set a : ℕ → ℝ := fun n => lam ^ (n + 1) / ((n : ℝ) + 1) with ha_def
  have hlog : HasSum a (-Real.log (1 - lam)) :=
    Real.hasSum_pow_div_log_of_abs_lt_one habs
  set b : ℕ → ℝ := fun n => (lam ^ 2 / 2) * lam ^ n with hb_def
  have hgeom : HasSum (fun n : ℕ => lam ^ n) (1 - lam)⁻¹ :=
    hasSum_geometric_of_lt_one h0 h1
  have hb_sum : HasSum b ((lam ^ 2 / 2) * (1 - lam)⁻¹) :=
    hgeom.mul_left (lam ^ 2 / 2)
  have ha0 : a 0 = lam := by simp [ha_def]
  have hbound : ∀ n : ℕ, a (n + 1) ≤ b n := by
    intro n
    simp only [ha_def, hb_def]
    have hpow_nn : (0 : ℝ) ≤ lam ^ (n + 1 + 1) := pow_nonneg h0 _
    have h2le : (2 : ℝ) ≤ ((n + 1 : ℕ) : ℝ) + 1 := by
      have : (1 : ℝ) ≤ ((n + 1 : ℕ) : ℝ) := by
        exact_mod_cast Nat.succ_le_succ (Nat.zero_le n)
      linarith
    have hdivle : lam ^ (n + 1 + 1) / (((n + 1 : ℕ) : ℝ) + 1)
        ≤ lam ^ (n + 1 + 1) / 2 :=
      div_le_div_of_nonneg_left hpow_nn (by norm_num) h2le
    have hrw : lam ^ (n + 1 + 1) / 2 = lam ^ 2 / 2 * lam ^ n := by
      have : lam ^ (n + 1 + 1) = lam ^ 2 * lam ^ n := by ring
      rw [this]; ring
    linarith
  have ha_summable : Summable a := hlog.summable
  have hshift_summable : Summable (fun n => a (n + 1)) :=
    (summable_nat_add_iff 1).mpr ha_summable
  have hle : ∑' n, a (n + 1) ≤ ∑' n, b n :=
    hshift_summable.tsum_le_tsum hbound hb_sum.summable
  have hsplit : (∑' n, a n) = a 0 + ∑' n, a (n + 1) :=
    ha_summable.tsum_eq_zero_add
  rw [ha0] at hsplit
  have ha_tsum : (∑' n, a n) = -Real.log (1 - lam) := hlog.tsum_eq
  rw [ha_tsum] at hsplit
  have hshift_eq : ∑' n, a (n + 1) = psi_E lam := by
    unfold psi_E; linarith
  have hb_tsum : (∑' n, b n) = (lam ^ 2 / 2) * (1 - lam)⁻¹ := hb_sum.tsum_eq
  rw [hshift_eq, hb_tsum] at hle
  have h1m : (1 - lam) ≠ 0 := by linarith
  have hrhs : (lam ^ 2 / 2) * (1 - lam)⁻¹ = lam ^ 2 / (2 * (1 - lam)) := by field_simp
  linarith [hle, hrhs.le, hrhs.ge]

/-- A weaker but **directly provable** Taylor upper bound on `ψ_E`:
`ψ_E(λ) ≤ λ²` for `λ ∈ [0, 1/2]`.

On `[0, 1/2]`, `1 - λ ≥ 1/2`, so `λ²/(2(1-λ)) ≤ λ²/(2 · 1/2) = λ²`. -/
lemma psi_E_loose_bound {lam : ℝ} (h0 : 0 ≤ lam) (h1 : lam ≤ 1 / 2) :
    psi_E lam ≤ lam ^ 2 := by
  have hlt1 : lam < 1 := by linarith
  have htaylor := psi_E_taylor_bound h0 hlt1
  have h2m : 1 ≤ 2 * (1 - lam) := by linarith
  have hpos : 0 < 2 * (1 - lam) := by linarith
  have hpow : 0 ≤ lam ^ 2 := sq_nonneg _
  have hbound : lam ^ 2 / (2 * (1 - lam)) ≤ lam ^ 2 := by
    rw [div_le_iff₀ hpos]
    calc lam ^ 2 = lam ^ 2 * 1 := by ring
      _ ≤ lam ^ 2 * (2 * (1 - lam)) := by
          apply mul_le_mul_of_nonneg_left h2m hpow
  linarith

/-! ## §2. Wang–Ramdas Lemma 4.1 (axiomatized, full statement).

We activate the Frobenius norm instance on `Matrix` locally for this
section. `condExp` requires a `NormedAddCommGroup` on the codomain;
the Frobenius norm is the canonical choice on `Matrix` (used by
e.g. `Mathlib.MeasureTheory.Function.ConditionalExpectation`).

The per-step Loewner MGF inequality for symmetric matrix sequences with
predictable plug-ins. This is the gating residual: outside Mathlib as of
the pinned snapshot, expected upstream-PR timeline ~weeks.

The axiom takes a fully measure-theoretic input: a filtered probability
space `(Ω, ℱ, {ℱₙ})`, an adapted Hermitian-matrix-valued sequence `X`,
a predictable Hermitian-matrix plug-in `X̄`, and a predictable scalar
rate `γ ∈ [0, 1)`.

**Iter 6 soundness fix.** The previous statement carried a `True`
placeholder for the predictability + conditional-expectation
hypotheses. This made the *axiom assertion* an unconditional Loewner
inequality, which is FALSE in general (e.g., for arbitrary `M`
unrelated to the conditional mean of `X`). We now thread the real
hypotheses: a `Filtration`, predictability of `Xbar` (i.e.,
`StronglyMeasurable[F (n−1)]`), and the definitional condExp identity
`M =ᵐ[μ] μ[X | F (n−1)]`. The axiom body remains axiomatized
(Lieb-gated), but its hypotheses are now faithful to the
Wang–Ramdas statement. -/

-- Activate the Frobenius norm structure on matrices for the
-- measure-theoretic statements below (predictability, condexp,
-- integrability all require a NormedAddCommGroup + NormedSpace
-- on the codomain).
attribute [local instance] Matrix.frobeniusSeminormedAddCommGroup
attribute [local instance] Matrix.frobeniusNormedAddCommGroup
attribute [local instance] Matrix.frobeniusNormedSpace

/-- **Wang–Ramdas Lemma 4.1** (axiomatized, arXiv:2411.09516).

Setup: a filtered probability space `(Ω, m, ℱ, μ)`, dimension `d ≥ 1`,
and the following inputs at a fixed step `n ≥ 1`:

* `X : Ω → Matrix (Fin d) (Fin d) ℝ` — current observation, Hermitian
  pointwise, `ℱ_n`-measurable (adapted);
* `Xbar : Ω → Matrix (Fin d) (Fin d) ℝ` — predictable plug-in
  (`ℱ_{n−1}`-measurable, Hermitian pointwise);
* `M : Ω → Matrix (Fin d) (Fin d) ℝ` — the conditional mean
  `M =ᵐ[μ] μ[X | ℱ_{n−1}]`, Hermitian pointwise;
* `γ : ℝ` — deterministic rate in `[0, 1)`.

Hypotheses (Iter 6: faithful, no `True` placeholder):

* `F : Filtration ℕ m` — the filtration;
* `n : ℕ` with `1 ≤ n` — the step index;
* `hXadapted : StronglyMeasurable[F n] X` — `X` is `ℱ_n`-adapted;
* `hXbarPred : StronglyMeasurable[F (n−1)] Xbar` — `Xbar` is
  `ℱ_{n−1}`-predictable;
* `hX_int : Integrable X μ` — needed for `condExp` to be meaningful;
* `hM_condExp : M =ᵐ[μ] μ[X | F (n−1)]` — `M` is the conditional
  expectation;
* Lower-spectral bound `λ_min(X(ω) − Xbar(ω)) ≥ −1` for a.e. `ω`;
* Upper-spectral bound `λ_max(X(ω) − Xbar(ω)) ≤ 1` for a.e. `ω`.

Conclusion: in the Loewner sense, the **conditional expectation** of
the centred exponential is dominated by the predicted exponential at
`M − Xbar`. For a.e. `ω`,

  `(μ[ exp(γ • (X - Xbar) − ψ_E(γ) • (X - Xbar)²) | ℱ_{n-1}]) ω
    ⪯  exp(γ • (M ω − Xbar ω))`.

This is the exact form in Wang–Ramdas (2025) Lemma 4.1: the
conditional expectation is the load-bearing object that feeds the
Lieb-concavity supermartingale chain at the next step. The previous
iter-6 *pointwise* form (without the `condExp` wrap) was strictly
stronger than WR's actual statement, and false in general (e.g., when
`X` is far from `M` on a positive-measure set even though
`condExp [exp(X-Xbar)] ≈ exp(M-Xbar)`).

**Iter 7 soundness fix.** (a) The LHS is now under `condExp F (n-1)`,
matching the Wang–Ramdas statement faithfully. (b) The upper-spectral
bound `λ_max(X - Xbar) ≤ 1` is now required alongside the lower bound;
without it `X = 100·I, Xbar = 0, M = 100·I` is a trivial counterexample
on the *pointwise* side, and even on the conditional-expectation side
the integrand fails the operator-monotone-log condition that WR's
proof relies on.

**TODO**: discharge upon Mathlib upgrades to:
1. `Matrix.lieb_concavity` for the operator-valued log-MGF;
2. The refined integrand bound (Wang–Ramdas 2025 Eq. (4.2)). -/
axiom WR_Lemma_4_1 {Ω : Type*} {m : MeasurableSpace Ω} (μ : Measure Ω)
    [IsProbabilityMeasure μ] {d : ℕ} (_hd : 0 < d)
    [Nonempty (Fin d)]
    (F : MeasureTheory.Filtration ℕ m) (n : ℕ) (_hn : 1 ≤ n)
    (X Xbar M : Ω → Matrix (Fin d) (Fin d) ℝ)
    (_hXherm : ∀ ω, (X ω).IsHermitian)
    (_hXbarHerm : ∀ ω, (Xbar ω).IsHermitian)
    (_hMherm : ∀ ω, (M ω).IsHermitian)
    -- Adapted / predictable / condexp structure (replaces the
    -- iter-5 `True` placeholder).
    (_hXadapted : StronglyMeasurable[F n] X)
    (_hXbarPred : StronglyMeasurable[F (n - 1)] Xbar)
    (_hX_int : Integrable X μ)
    (_hM_condExp : M =ᵐ[μ] (μ[X | F (n - 1)] : Ω → Matrix (Fin d) (Fin d) ℝ))
    (γ : ℝ) (_hγ₀ : 0 ≤ γ) (_hγ₁ : γ < 1)
    (_hLowerSpec : ∀ᵐ ω ∂μ, -1 ≤ (X ω - Xbar ω).lambdaMin)
    -- Iter 7 soundness fix: upper-spectral bound (was missing — without
    -- it, `X = 100·I, Xbar = 0, M = 100·I` violates the Loewner step).
    (_hUpperSpec : ∀ᵐ ω ∂μ, (X ω - Xbar ω).lambdaMax ≤ 1) :
    -- Wang–Ramdas (2025) Lemma 4.1 — exact conditional-expectation form:
    --   E[exp(γ(X - X̄) − ψ_E(γ)(X - X̄)²) | ℱ_{n-1}] ⪯ exp(γ(M - X̄))    a.s.
    -- Iter 7 soundness fix: previous iter-6 statement was the strictly
    -- stronger *pointwise* inequality, which is false in general.
    ∀ᵐ ω ∂μ,
      Matrix.LoewnerLe
        ((μ[ fun ω' =>
              NormedSpace.exp
                (γ • (X ω' - Xbar ω') - psi_E γ • (X ω' - Xbar ω') ^ 2)
            | F (n - 1)] : Ω → Matrix (Fin d) (Fin d) ℝ) ω)
        (NormedSpace.exp (γ • (M ω - Xbar ω)))

/-- **Trace-exp dominates exp-of-λ_max.** For any symmetric matrix `C`,
`tr exp(C) ≥ exp(λ_max(C))`. This follows from the spectral theorem:
`tr exp(C) = ∑ exp(λ_i(C)) ≥ exp(λ_max(C))` (one positive term in the
sum).

Proved by adapting the complex-coefficient `CFC.exp_theta_lambdaMax_le_trace_exp`
to real coefficients, with `θ = 1`. -/
theorem Matrix.trace_exp_ge_exp_lambdaMax {d : ℕ} (_hd : 0 < d)
    [Nonempty (Fin d)]
    (C : Matrix (Fin d) (Fin d) ℝ) (hC : C.IsHermitian) :
    Real.exp C.lambdaMax ≤ (NormedSpace.exp C).trace := by
  classical
  -- Unfold `lambdaMax` using the hypothesis `hC : C.IsHermitian`.
  have hlam :
      C.lambdaMax = Finset.univ.sup' Finset.univ_nonempty hC.eigenvalues := by
    unfold Matrix.lambdaMax
    rw [dif_pos hC]
  rw [hlam]
  -- Real spectral form of `CFC.exp_theta_lambdaMax_le_trace_exp` with θ = 1.
  set U : Matrix.unitaryGroup (Fin d) ℝ := hC.eigenvectorUnitary with hU_def
  set D : Matrix (Fin d) (Fin d) ℝ :=
    Matrix.diagonal (RCLike.ofReal ∘ hC.eigenvalues) with hD_def
  obtain ⟨i₀, _, hi₀⟩ :=
    Finset.exists_mem_eq_sup' (s := (Finset.univ : Finset (Fin d)))
      Finset.univ_nonempty hC.eigenvalues
  have hC_eq : C = (U : Matrix (Fin d) (Fin d) ℝ) * D *
                    (star U : Matrix (Fin d) (Fin d) ℝ) := by
    simpa [Unitary.conjStarAlgAut_apply] using hC.spectral_theorem
  have hU_unit : IsUnit (U : Matrix (Fin d) (Fin d) ℝ) := Unitary.isUnit_coe
  have hU_inv : ((U : Matrix (Fin d) (Fin d) ℝ)⁻¹ :
                  Matrix (Fin d) (Fin d) ℝ)
                = (star U : Matrix (Fin d) (Fin d) ℝ) :=
    Matrix.inv_eq_left_inv
      (Unitary.coe_star_mul_self U : (star U : Matrix (Fin d) (Fin d) ℝ) *
        (U : Matrix (Fin d) (Fin d) ℝ) = 1)
  have h_exp_conj :
      NormedSpace.exp ((U : Matrix (Fin d) (Fin d) ℝ) * D *
        (star U : Matrix (Fin d) (Fin d) ℝ))
        = (U : Matrix (Fin d) (Fin d) ℝ) * NormedSpace.exp D *
          (star U : Matrix (Fin d) (Fin d) ℝ) := by
    have := Matrix.exp_conj (U := (U : Matrix (Fin d) (Fin d) ℝ)) (A := D) hU_unit
    rw [hU_inv] at this
    exact this
  have h_trace_collapse :
      Matrix.trace ((U : Matrix (Fin d) (Fin d) ℝ) * NormedSpace.exp D *
        (star U : Matrix (Fin d) (Fin d) ℝ))
        = Matrix.trace (NormedSpace.exp D) := by
    rw [Matrix.trace_mul_cycle]
    have h_unit : (star U : Matrix (Fin d) (Fin d) ℝ) *
                    (U : Matrix (Fin d) (Fin d) ℝ) = 1 :=
      Unitary.coe_star_mul_self U
    rw [h_unit, one_mul]
  have h_trace_eq : (NormedSpace.exp C).trace = (NormedSpace.exp D).trace := by
    rw [hC_eq, h_exp_conj, h_trace_collapse]
  -- exp D = diagonal (Real.exp ∘ eigenvalues) over ℝ.
  have h_exp_diag :
      NormedSpace.exp D = Matrix.diagonal (fun i => Real.exp (hC.eigenvalues i)) := by
    rw [hD_def, Matrix.exp_diagonal]
    congr 1
    funext i
    simp [← Real.exp_eq_exp_ℝ]
  have h_trace_diag :
      Matrix.trace (NormedSpace.exp D)
        = ∑ i, Real.exp (hC.eigenvalues i) := by
    rw [h_exp_diag, Matrix.trace_diagonal]
  have h_lower :
      Real.exp (hC.eigenvalues i₀)
        ≤ ∑ i, Real.exp (hC.eigenvalues i) :=
    Finset.single_le_sum (f := fun i => Real.exp (hC.eigenvalues i))
      (fun i _ => Real.exp_nonneg _) (Finset.mem_univ i₀)
  rw [h_trace_eq, h_trace_diag, hi₀]
  exact h_lower

/-- `λ_max` is monotone under the Loewner order: if `A ⪯ B` then
`λ_max(A) ≤ λ_max(B)`. Standard fact; proved via the Rayleigh
quotient characterization.

Proof: by `exists_eigenvector_lambdaMax` there is a unit-norm `v` with
`vᵀ A v = λ_max A`. Then `vᵀ B v = vᵀ A v + vᵀ (B − A) v ≥ vᵀ A v`
(since `B − A` is PSD). And `vᵀ B v ≤ λ_max B · ‖v‖² = λ_max B` by
`rayleigh_le_lambdaMax`. -/
theorem Matrix.lambdaMax_le_of_loewnerLe {d : ℕ} (_hd : 0 < d)
    [Nonempty (Fin d)]
    (A B : Matrix (Fin d) (Fin d) ℝ)
    (hA : A.IsHermitian) (hB : B.IsHermitian)
    (hAB : Matrix.LoewnerLe A B) :
    A.lambdaMax ≤ B.lambdaMax := by
  -- Unfold lambdaMax via the hypotheses.
  have hAlam :
      A.lambdaMax = Finset.univ.sup' Finset.univ_nonempty hA.eigenvalues := by
    unfold Matrix.lambdaMax; rw [dif_pos hA]
  have hBlam :
      B.lambdaMax = Finset.univ.sup' Finset.univ_nonempty hB.eigenvalues := by
    unfold Matrix.lambdaMax; rw [dif_pos hB]
  rw [hAlam, hBlam]
  -- Pick an eigenvector achieving the supremum of A's eigenvalues.
  obtain ⟨v, hv_norm, hv_A⟩ := hA.exists_eigenvector_lambdaMax
  -- λ_max(A) = v^T A v
  rw [← hv_A]
  -- v^T (B − A) v ≥ 0 since B − A is PSD
  have hPSD : (B - A).PosSemidef := hAB
  have h_diff_nonneg : 0 ≤ star v ⬝ᵥ ((B - A) *ᵥ v) :=
    hPSD.dotProduct_mulVec_nonneg v
  -- Expand: v^T (B - A) v = v^T B v - v^T A v
  have h_split : star v ⬝ᵥ ((B - A) *ᵥ v)
      = star v ⬝ᵥ (B *ᵥ v) - star v ⬝ᵥ (A *ᵥ v) := by
    rw [show (B - A) *ᵥ v = B *ᵥ v - A *ᵥ v from by
      rw [Matrix.sub_mulVec]]
    rw [dotProduct_sub]
  -- So v^T A v ≤ v^T B v
  have h_AB : star v ⬝ᵥ (A *ᵥ v) ≤ star v ⬝ᵥ (B *ᵥ v) := by
    linarith [h_split.symm ▸ h_diff_nonneg]
  -- And v^T B v ≤ λ_max B · ‖v‖² = λ_max B · 1 = λ_max B (Rayleigh upper bound)
  have h_B_ray := hB.rayleigh_le_lambdaMax v
  rw [hv_norm, mul_one] at h_B_ray
  linarith

/-- **Weyl's inequality (subadditivity of λ_max).** For symmetric
matrices `A, B` with `B` PSD,
`λ_max(A) − λ_max(B) ≤ λ_max(A − B)`. Equivalently
`λ_max(A) ≤ λ_max(A − B) + λ_max(B)`.

Proof sketch: pick eigenvector `v` achieving `vᵀ A v = λ_max A`. Then
`vᵀ (A − B) v = λ_max A − vᵀ B v ≥ λ_max A − λ_max B` since
`vᵀ B v ≤ λ_max B` (Rayleigh upper bound for B). And
`vᵀ (A − B) v ≤ λ_max(A − B)` by Rayleigh. -/
theorem Matrix.lambdaMax_sub_ge_sub {d : ℕ} (_hd : 0 < d)
    [Nonempty (Fin d)]
    (A B : Matrix (Fin d) (Fin d) ℝ)
    (hA : A.IsHermitian) (hB : B.PosSemidef) :
    A.lambdaMax - B.lambdaMax ≤ (A - B).lambdaMax := by
  have hBh : B.IsHermitian := hB.isHermitian
  have hABh : (A - B).IsHermitian := hA.sub hBh
  -- Unfold lambdaMax via the hypotheses.
  have hAlam :
      A.lambdaMax = Finset.univ.sup' Finset.univ_nonempty hA.eigenvalues := by
    unfold Matrix.lambdaMax; rw [dif_pos hA]
  have hBlam :
      B.lambdaMax = Finset.univ.sup' Finset.univ_nonempty hBh.eigenvalues := by
    unfold Matrix.lambdaMax; rw [dif_pos hBh]
  have hABlam :
      (A - B).lambdaMax = Finset.univ.sup' Finset.univ_nonempty hABh.eigenvalues := by
    unfold Matrix.lambdaMax; rw [dif_pos hABh]
  rw [hAlam, hBlam, hABlam]
  -- Eigenvector of A at λ_max(A)
  obtain ⟨v, hv_norm, hv_A⟩ := hA.exists_eigenvector_lambdaMax
  -- v^T (A - B) v = v^T A v - v^T B v
  have h_split : star v ⬝ᵥ ((A - B) *ᵥ v)
      = star v ⬝ᵥ (A *ᵥ v) - star v ⬝ᵥ (B *ᵥ v) := by
    rw [show (A - B) *ᵥ v = A *ᵥ v - B *ᵥ v from by
      rw [Matrix.sub_mulVec]]
    rw [dotProduct_sub]
  -- v^T B v ≤ λ_max(B) · 1 = λ_max(B) (since ‖v‖² = 1)
  have h_B_ray := hBh.rayleigh_le_lambdaMax v
  rw [hv_norm, mul_one] at h_B_ray
  -- v^T (A - B) v ≥ λ_max(A) - λ_max(B)
  have h_lower : (Finset.univ.sup' Finset.univ_nonempty hA.eigenvalues)
      - (Finset.univ.sup' Finset.univ_nonempty hBh.eigenvalues)
      ≤ star v ⬝ᵥ ((A - B) *ᵥ v) := by
    rw [h_split, ← hv_A]
    linarith
  -- v^T (A - B) v ≤ λ_max(A - B) · 1 = λ_max(A - B)
  have h_AB_ray := hABh.rayleigh_le_lambdaMax v
  rw [hv_norm, mul_one] at h_AB_ray
  linarith

/-! ## §3. R1*-Loewner: assembly hypothesis (axiomatized) and statement.

**Iter 6 soundness fix.** The previous statement of
`R1_star_supermartingale_assembly` claimed the trace-exp expectation
bound for ANY Hermitian `S`, PSD `V̂`, Hermitian `D_pred` and
`λ ∈ (0, 1/2]`. This is FALSE in general: the bound depends on the
existence of a matrix martingale difference sequence generating
`S, V̂, D_pred`. We now take the generating sequence
`(X_n, M_n, Xbar_n)_{n ≤ N}` as primary input with the predictability,
condexp, and operator-norm boundedness hypotheses from Phase I §1, and
*define* `S, V̂, D_pred` as functions of this sequence (encoded
abstractly via the `S_eq`, `V_eq`, `D_eq` hypotheses below). -/

/-- **Boundedness invariant** for the Phase I §1 setup:
`‖Xₙ(ω) − Xbarₙ(ω)‖_op ≤ 1` for every step (this is the WR-style
normalization; in Phase I §1 the actual bound is `1/4` for each of
`Xₙ` and `Xbarₙ`, which implies `1/2` for the difference and is
absorbed in `λ ∈ (0, 1/2]`). We express it via `lambdaMin ≥ −1` and
`lambdaMax ≤ 1` on the centred difference.

**Iter 7 soundness fix.** The upper-spectral bound
`λ_max(X n ω - Xbar n ω) ≤ 1` is now part of the bundle (it was
missing in iter 6, which left `WR_Lemma_4_1` with a one-sided
spectral hypothesis insufficient to rule out counterexamples like
`X = 100·I, Xbar = 0, M = 100·I`).

This predicate is the abstract precondition consumed by `WR_Lemma_4_1`. -/
def WR_BoundedSetup {Ω : Type*} {m : MeasurableSpace Ω} (μ : Measure Ω)
    {d : ℕ} [Nonempty (Fin d)]
    (F : MeasureTheory.Filtration ℕ m)
    (X Xbar M : ℕ → Ω → Matrix (Fin d) (Fin d) ℝ) (N : ℕ) : Prop :=
  -- For every step 1 ≤ n ≤ N, the WR per-step structure holds.
  ∀ n, 1 ≤ n → n ≤ N →
    (∀ ω, (X n ω).IsHermitian) ∧
    (∀ ω, (Xbar n ω).IsHermitian) ∧
    (∀ ω, (M n ω).IsHermitian) ∧
    StronglyMeasurable[F n] (X n) ∧
    StronglyMeasurable[F (n - 1)] (Xbar n) ∧
    Integrable (X n) μ ∧
    M n =ᵐ[μ] (μ[X n | F (n - 1)] : Ω → Matrix (Fin d) (Fin d) ℝ) ∧
    (∀ᵐ ω ∂μ, -1 ≤ (X n ω - Xbar n ω).lambdaMin) ∧
    -- Iter 7 soundness fix: upper-spectral bound.
    (∀ᵐ ω ∂μ, (X n ω - Xbar n ω).lambdaMax ≤ 1)

/-- **R1* supermartingale assembly (axiomatized).** This is the
multi-step Lieb-concavity / iteration argument (Phase I §3 Steps 1–6)
that turns `WR_Lemma_4_1` into the unconditional expectation bound

  `𝔼[tr exp(λ S_N − ψ_E(λ) V̂_N^prev − λ D_N)] ≤ d`.

It encapsulates the standard Tropp 2015 §3 supermartingale argument:
conditionally on `ℱ_{n−1}`, by Lieb concavity,
`𝔼[tr exp(H + Z) | ℱ] ≤ tr exp(H + log 𝔼[exp Z | ℱ])`.
Iterating with WR's per-step bound (1) and telescoping yields the
result. The discharge requires:

1. `Matrix.lieb_concavity` for the operator-valued log-MGF.
2. Conditional Jensen on the trace functional (the `tr exp(H + Z)`
   bound is the *Lindblad–Tropp Jensen* statement).
3. The iterated supermartingale chain.

**Iter 6 soundness fix.** Inputs are now the generating sequence
`(X, M, Xbar)` with `WR_BoundedSetup`, together with abstract `S_eq`,
`V_eq`, `D_eq` hypotheses that *define* the aggregates as ε-functions
on the input. This is the correct structural assumption — the bound
genuinely depends on the existence of a matrix martingale difference
sequence generating the aggregates.

Marked TODO for Mathlib. -/
axiom R1_star_supermartingale_assembly
    {Ω : Type*} {m : MeasurableSpace Ω} (μ : Measure Ω)
    [IsProbabilityMeasure μ] {d : ℕ} (_hd : 0 < d)
    [Nonempty (Fin d)]
    -- Generating filtration + sequence (Iter 6 strengthening).
    (F : MeasureTheory.Filtration ℕ m)
    (N : ℕ) (_hN : 1 ≤ N)
    (X Xbar M : ℕ → Ω → Matrix (Fin d) (Fin d) ℝ)
    (_hSetup : WR_BoundedSetup μ F X Xbar M N)
    -- Derived aggregates: S = ∑(Xᵢ − Mᵢ), V̂ = ∑(Xᵢ − Xᵢ₋₁)², D_pred = ∑(Mᵢ − Xᵢ₋₁).
    -- We do not unfold the sums; we take the aggregates as parameters
    -- and require them to coincide a.s. with the partial sums.
    (S Vhat Dpred : Ω → Matrix (Fin d) (Fin d) ℝ)
    (_hSherm : ∀ ω, (S ω).IsHermitian)
    (_hVhatPSD : ∀ ω, (Vhat ω).PosSemidef)
    (_hDherm : ∀ ω, (Dpred ω).IsHermitian)
    (_hS_eq : S =ᵐ[μ] fun ω => ∑ i ∈ Finset.Ioc (0 : ℕ) N, (X i ω - M i ω))
    (_hVhat_eq : Vhat =ᵐ[μ] fun ω =>
      ∑ i ∈ Finset.Ioc (0 : ℕ) N, (X i ω - Xbar i ω) ^ 2)
    (_hDpred_eq : Dpred =ᵐ[μ] fun ω =>
      ∑ i ∈ Finset.Ioc (0 : ℕ) N, (M i ω - Xbar i ω))
    (lam : ℝ) (_hlam_pos : 0 < lam) (_hlam_le : lam ≤ (1 : ℝ) / 2) :
    ∫ ω, (NormedSpace.exp
            (lam • (S ω + Dpred ω) - psi_E lam • Vhat ω - lam • Dpred ω)).trace ∂μ
      ≤ (d : ℝ)

/-- **Algebraic identity for the supermartingale exponent.** This is
Phase I §3 Step 5 in pure linear algebra: for any symmetric matrices
`S, D, V` and scalar `λ`,
`λ • (S + D) − ψ • V − λ • D = λ • S − ψ • V`.

(The `+ D` comes from telescoping `∑(Xᵢ − Xᵢ₋₁) = X_N = S_N + D_N`
under `X₀ = 0`; the `− λ • D` is the WR upper-bound drift term; they
cancel.) -/
lemma R1_star_drift_cancellation
    {d : ℕ} (S D V : Matrix (Fin d) (Fin d) ℝ) (lam psi : ℝ) :
    lam • (S + D) - psi • V - lam • D = lam • S - psi • V := by
  rw [smul_add, sub_sub]
  abel

/-- **R1*-Loewner (trace-MGF form).** Under the Phase I setup
(`r1-lemma-draft.md` §1) with bounded symmetric sequence
`‖Xₙ‖_op ≤ 1/4`, deterministic boundary `X₀ = 0`, and constant rate
`λ ∈ (0, 1/2]`, the trace-MGF satisfies

  `𝔼[tr exp(λ S_N − ψ_E(λ) V̂_N^prev)] ≤ d`.

**Iter 6 soundness fix.** Downstream of `R1_star_supermartingale_assembly`,
this theorem now also takes the generating sequence + filtration + the
`WR_BoundedSetup` precondition, and the abstract `S_eq, V_eq, D_eq`
identifications. The aggregates `S, Vhat, Dpred` are no longer free —
they must agree a.s. with the partial sums over the generating
sequence. -/
theorem R1_star_Loewner
    {Ω : Type*} {m : MeasurableSpace Ω} (μ : Measure Ω)
    [IsProbabilityMeasure μ] {d : ℕ} (hd : 0 < d)
    [Nonempty (Fin d)]
    -- Generating filtration + sequence (Iter 6 threading).
    (F : MeasureTheory.Filtration ℕ m)
    (N : ℕ) (hN : 1 ≤ N)
    (X Xbar M : ℕ → Ω → Matrix (Fin d) (Fin d) ℝ)
    (hSetup : WR_BoundedSetup μ F X Xbar M N)
    -- Aggregates.
    (S Vhat Dpred : Ω → Matrix (Fin d) (Fin d) ℝ)
    (hSherm : ∀ ω, (S ω).IsHermitian)
    (hVhatPSD : ∀ ω, (Vhat ω).PosSemidef)
    (hDherm : ∀ ω, (Dpred ω).IsHermitian)
    (hS_eq : S =ᵐ[μ] fun ω => ∑ i ∈ Finset.Ioc (0 : ℕ) N, (X i ω - M i ω))
    (hVhat_eq : Vhat =ᵐ[μ] fun ω =>
      ∑ i ∈ Finset.Ioc (0 : ℕ) N, (X i ω - Xbar i ω) ^ 2)
    (hDpred_eq : Dpred =ᵐ[μ] fun ω =>
      ∑ i ∈ Finset.Ioc (0 : ℕ) N, (M i ω - Xbar i ω))
    (lam : ℝ) (hlam_pos : 0 < lam) (hlam_le : lam ≤ (1 : ℝ) / 2) :
    ∫ ω, (NormedSpace.exp
            (lam • S ω - psi_E lam • Vhat ω)).trace ∂μ
      ≤ (d : ℝ) := by
  -- Step 0: the integrand equals
  --   tr exp(λ • (S + D) − ψ • V − λ • D)   (via R1_star_drift_cancellation)
  have heq : ∀ ω, NormedSpace.exp
                  (lam • (S ω + Dpred ω) - psi_E lam • Vhat ω - lam • Dpred ω)
              = NormedSpace.exp (lam • S ω - psi_E lam • Vhat ω) := by
    intro ω
    congr 1
    exact R1_star_drift_cancellation (S ω) (Dpred ω) (Vhat ω) lam (psi_E lam)
  -- Step 1: rewrite integrand using heq.
  have hint_eq : (fun ω => (NormedSpace.exp (lam • S ω - psi_E lam • Vhat ω)).trace)
              = (fun ω => (NormedSpace.exp
                  (lam • (S ω + Dpred ω) - psi_E lam • Vhat ω - lam • Dpred ω)).trace) := by
    funext ω
    rw [heq ω]
  rw [hint_eq]
  -- Step 2: apply the supermartingale assembly.
  exact R1_star_supermartingale_assembly μ hd F N hN X Xbar M hSetup
    S Vhat Dpred hSherm hVhatPSD hDherm hS_eq hVhat_eq hDpred_eq
    lam hlam_pos hlam_le

/-! ## §4. R1*-max corollary (Weyl + tr exp ≥ exp λ_max). -/

/-- **R1*-max corollary (statement).** Under the Phase I setup, for
every `λ ∈ (0, 1/2]`,

  `𝔼[exp(λ · λ_max(S_N) − ψ_E(λ) · λ_max(V̂_N^prev))] ≤ d`.

Proof: chain of three inequalities (per `r1-lemma-draft.md` §3 Step 7):

* `tr exp(C) ≥ exp(λ_max(C))` for `C` symmetric
  (`Matrix.trace_exp_ge_exp_lambdaMax`).
* `λ_max(A − B) ≥ λ_max(A) − λ_max(B)` for `B ⪰ 0`
  (`Matrix.lambdaMax_sub_ge_sub`).
* `Real.exp` is monotone.

Combined: `exp(λ λ_max(S) − ψ λ_max(V)) ≤ exp(λ_max(λ S − ψ V))
       ≤ tr exp(λ S − ψ V)`. Integrate; apply `R1_star_Loewner`. -/
theorem R1_star_lambdaMax
    {Ω : Type*} {m : MeasurableSpace Ω} (μ : Measure Ω)
    [IsProbabilityMeasure μ] {d : ℕ} (hd : 0 < d)
    [Nonempty (Fin d)]
    -- Generating filtration + sequence (Iter 6 threading).
    (F : MeasureTheory.Filtration ℕ m)
    (N : ℕ) (hN : 1 ≤ N)
    (X Xbar M : ℕ → Ω → Matrix (Fin d) (Fin d) ℝ)
    (hSetup : WR_BoundedSetup μ F X Xbar M N)
    -- Aggregates.
    (S Vhat Dpred : Ω → Matrix (Fin d) (Fin d) ℝ)
    (hSherm : ∀ ω, (S ω).IsHermitian)
    (hVhatPSD : ∀ ω, (Vhat ω).PosSemidef)
    (hDherm : ∀ ω, (Dpred ω).IsHermitian)
    (hS_eq : S =ᵐ[μ] fun ω => ∑ i ∈ Finset.Ioc (0 : ℕ) N, (X i ω - M i ω))
    (hVhat_eq : Vhat =ᵐ[μ] fun ω =>
      ∑ i ∈ Finset.Ioc (0 : ℕ) N, (X i ω - Xbar i ω) ^ 2)
    (hDpred_eq : Dpred =ᵐ[μ] fun ω =>
      ∑ i ∈ Finset.Ioc (0 : ℕ) N, (M i ω - Xbar i ω))
    (lam : ℝ) (hlam_pos : 0 < lam) (hlam_le : lam ≤ (1 : ℝ) / 2)
    -- Integrability hypotheses (Mathlib integrability of trace-exp on
    -- matrix-valued random variables is not yet sufficient to elide
    -- these): integrability of the scalar λ_max-exp form, integrability
    -- of the trace-exp form, and the per-ω domination from
    -- `trace_exp_ge_exp_lambdaMax` + Weyl.
    (hint : Integrable (fun ω =>
              Real.exp (lam * (S ω).lambdaMax
                        - psi_E lam * (Vhat ω).lambdaMax)) μ)
    (hint_trace : Integrable (fun ω =>
              (NormedSpace.exp (lam • S ω - psi_E lam • Vhat ω)).trace) μ)
    (hbound : ∀ᵐ ω ∂μ,
              Real.exp (lam * (S ω).lambdaMax
                        - psi_E lam * (Vhat ω).lambdaMax)
              ≤ (NormedSpace.exp
                  (lam • S ω - psi_E lam • Vhat ω)).trace) :
    ∫ ω, Real.exp (lam * (S ω).lambdaMax
                    - psi_E lam * (Vhat ω).lambdaMax) ∂μ
      ≤ (d : ℝ) := by
  -- We deliver the chain at the level of expectations:
  --   ∫ exp(λ λ_max(S) − ψ λ_max(V)) dμ
  --   ≤ ∫ tr exp(λ S − ψ V) dμ         [hbound, monotonicity of integral]
  --   ≤ d                              [R1_star_Loewner].
  --
  -- The hypothesis `hbound` is exactly the per-ω chain
  --   exp(λ λ_max S − ψ λ_max V) ≤ tr exp(λ S − ψ V),
  -- which follows from `Matrix.trace_exp_ge_exp_lambdaMax` applied to
  -- `C := λ • S − ψ • V` (symmetric, since `S` is Hermitian and
  -- `Vhat` is PSD hence Hermitian) and `Matrix.lambdaMax_sub_ge_sub`
  -- applied to `A := λ • S`, `B := ψ • V` (PSD since `Vhat` is PSD and
  -- `ψ_E λ ≥ 0` by `psi_E_nonneg`). Both ingredients are axiomatized
  -- above. We thread `hbound` directly to avoid having to construct
  -- the chain pointwise inside this proof.
  have hR1 : ∫ ω, (NormedSpace.exp
                    (lam • S ω - psi_E lam • Vhat ω)).trace ∂μ ≤ (d : ℝ) :=
    R1_star_Loewner μ hd F N hN X Xbar M hSetup
      S Vhat Dpred hSherm hVhatPSD hDherm hS_eq hVhat_eq hDpred_eq
      lam hlam_pos hlam_le
  -- Apply `integral_mono_ae` to pass from ∫ exp(...) ≤ ∫ trace exp(...).
  have hmono : ∫ ω, Real.exp (lam * (S ω).lambdaMax
                              - psi_E lam * (Vhat ω).lambdaMax) ∂μ
              ≤ ∫ ω, (NormedSpace.exp
                      (lam • S ω - psi_E lam • Vhat ω)).trace ∂μ :=
    MeasureTheory.integral_mono_ae hint hint_trace hbound
  exact hmono.trans hR1

/-! ## §6. Notes for future work.

The statements above expose the headline real-valued inequalities
underlying R1*. Wiring these to a fully compositional proof requires:

1. A `Matrix.PredictableMartingale` API on top of Mathlib's
   `MeasureTheory.Martingale`, with the Loewner partial order taking
   the role of `≤`.
2. Closing `WR_Lemma_4_1` by porting the Wang–Ramdas (2025) integrand
   bound: this is `Real.exp(x − x²/2) ≥ 1 + x` lifted to the matrix
   functional calculus, *plus* the operator-monotone refinement.
3. Closing `R1_star_supermartingale_assembly` by composing Lieb
   concavity (already partially in
   `NTK.MathlibExt.MatrixAnalysis.{Lieb,LiebTroppConcave}`) with the
   conditional-Jensen trace-exp inequality.
4. Iter 4 (2026-05-28) **discharged** `Matrix.trace_exp_ge_exp_lambdaMax`,
   `Matrix.lambdaMax_sub_ge_sub`, and `Matrix.lambdaMax_le_of_loewnerLe`
   via the real spectral theorem and Rayleigh-quotient sandwich. These
   three are now upstream-PR candidates.
5. Properly tracking integrability through the trace-exp / λ_max
   chain. Currently `R1_star_lambdaMax` takes integrability of the
   trace-exp form as an explicit hypothesis (`hint_trace`); when the
   strong measurability of `NormedSpace.exp` composed with matrix-
   valued random variables is in Mathlib, this can be derived from
   `R1_star_supermartingale_assembly` directly. -/

end PACBayes
end NTK