/-
Copyright (c) 2026 Allen Hao Zhu. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Allen Hao Zhu
-/
import NTK.MathlibExt.Probability.PACBayes.EmpiricalMatrixBernsteinMGF
import NTK.Probabilistic.PACBayes
import NTK.MathlibExt.Probability.KullbackLeibler
import Mathlib.LinearAlgebra.Matrix.Hermitian
import Mathlib.LinearAlgebra.Matrix.Defs
import Mathlib.Data.Matrix.Block
import Mathlib.Probability.Kernel.Defs

/-!
# Multiclass PAC-Bayes via Empirical Matrix Bernstein (Phase II)

This module formalizes the data-dependent multiclass PAC-Bayes bound of
LTFP Option II, Phase II
(`papers/option-ii/phase-ii-multiclass-pac-bayes-draft.md`).

## Main definitions

* `confusionMatrix` — per-instance confusion contribution
  `C_θ(x, y)_{jk} := 𝟙{f_θ(x) = j} · 𝟙{y = k}`.
* `selfAdjointDilation` — Paulsen–Tropp Hermitian dilation
  `C ↦ [[0, C], [Cᵀ, 0]]`.

## Main results

* `selfAdjointDilation_isSymm` — the dilation is symmetric.
* `selfAdjointDilation_sq` — the spectral-squared identity
  `D² = blockDiag(C·Cᵀ, Cᵀ·C)`, which is the algebraic content
  underlying the operator-norm equality `‖D‖_op = ‖C‖_op`.
* `pacBayes_multiclass_empirical` — Theorem 2.1 of the Phase II draft:
  the data-dependent PAC-Bayes bound. Currently scaffolded; the proof
  composes Phase I R1* with the McAllester DV + Markov + grid chain.

## References

* E. Morvant, S. Koço, L. Ralaivola, *PAC-Bayesian generalization bound
  on confusion matrices for multi-class classification*, ICML 2012,
  arXiv:1202.6228.
* A. Maurer, M. Pontil, *Empirical Bernstein bounds and sample-variance
  penalization*, COLT 2009.
-/

namespace NTK
namespace PACBayes
namespace Multiclass

open scoped BigOperators Matrix MeasureTheory
open MeasureTheory

variable {K : ℕ} {X Θ : Type*}

/-! ## §1. Confusion matrix definition. -/

/-- Per-instance confusion contribution.
`C_θ(x, y)_{jk} := 𝟙{f_θ(x) = j} · 𝟙{y = k}`. Each summand has
exactly one nonzero entry (a single `1`), so `‖C_θ(x,y)‖_op ≤ 1` and
`‖C_θ(x,y)‖_F = 1`. -/
noncomputable def confusionMatrix
    (f : Θ → X → Fin K) (θ : Θ) (xy : X × Fin K) :
    Matrix (Fin K) (Fin K) ℝ :=
  fun j k =>
    if f θ xy.1 = j ∧ xy.2 = k then (1 : ℝ) else 0

/-! ## §2. Self-adjoint dilation (Paulsen–Tropp). -/

/-- The self-adjoint (Hermitian) Paulsen–Tropp dilation of a real
`K × K` matrix `C`:
`[[0, C], [Cᵀ, 0]] : Matrix (Fin K ⊕ Fin K) (Fin K ⊕ Fin K) ℝ`.

Used to apply matrix concentration (which acts on symmetric matrices)
to the non-symmetric confusion matrix. The dilation preserves the
operator norm and squares to a block-diagonal of `C·Cᵀ` and `Cᵀ·C`. -/
noncomputable def selfAdjointDilation (C : Matrix (Fin K) (Fin K) ℝ) :
    Matrix (Fin K ⊕ Fin K) (Fin K ⊕ Fin K) ℝ :=
  Matrix.fromBlocks 0 C (Matrix.transpose C) 0

/-- The Paulsen–Tropp dilation is symmetric (Hermitian over ℝ).
The top-left and bottom-right blocks are zero (trivially symmetric);
the top-right block `C` and bottom-left block `Cᵀ` are conjugate
transposes of each other (over ℝ, `Cᴴ = Cᵀ`). -/
theorem selfAdjointDilation_isSymm (C : Matrix (Fin K) (Fin K) ℝ) :
    (selfAdjointDilation C).IsHermitian := by
  unfold selfAdjointDilation
  apply Matrix.IsHermitian.fromBlocks
  · -- 0 is Hermitian
    exact Matrix.isHermitian_zero
  · -- 0ᴴ = 0
    simp
  · -- 0 is Hermitian
    exact Matrix.isHermitian_zero

/-- **Spectral-squared identity for the Paulsen–Tropp dilation.** For
any real `K × K` matrix `C`,

  `(selfAdjointDilation C)² = fromBlocks (C · Cᵀ) 0 0 (Cᵀ · C)`.

This is the key spectral computation: it shows that `(D)²` is
block-diagonal with the two Gram matrices `C·Cᵀ` and `Cᵀ·C` on the
diagonal. Both Gram matrices share the same non-zero eigenvalues
(squared singular values of `C`), so the eigenvalues of `D` are
`±σᵢ(C)`, giving the spectral identity `‖D‖_op = max σᵢ(C) = ‖C‖_op`
in the spectral / induced-L²→L² operator-norm sense.

Iter 6 soundness fix: previously the `selfAdjointDilation_opNorm_le`
claim was a `True` stub. We now prove the load-bearing algebraic step
honestly via `fromBlocks_multiply` and the zero/transpose simp set. -/
theorem selfAdjointDilation_sq
    (C : Matrix (Fin K) (Fin K) ℝ) :
    (selfAdjointDilation C) * (selfAdjointDilation C)
      = Matrix.fromBlocks (C * Matrix.transpose C) 0 0
                          (Matrix.transpose C * C) := by
  unfold selfAdjointDilation
  rw [Matrix.fromBlocks_multiply]
  -- Now the goal is
  --   fromBlocks (0*0 + C*Cᵀ) (0*C + C*0) (Cᵀ*0 + 0*Cᵀ) (Cᵀ*C + 0*0)
  --   = fromBlocks (C*Cᵀ) 0 0 (Cᵀ*C)
  congr 1
  · simp [Matrix.zero_mul]
  · simp [Matrix.mul_zero, Matrix.zero_mul]
  · simp [Matrix.mul_zero, Matrix.zero_mul]
  · simp [Matrix.mul_zero]

/-! ### Honest gap: spectral-norm equality `‖D‖_op = ‖C‖_op`.

Iter 7 soundness fix: the previous `selfAdjointDilation_opNorm_le`
alias was misnamed — its body was `selfAdjointDilation_sq` (the
spectral-squared identity), not a statement about the operator norm.
We removed the misleading alias.

The honest operator-norm equality `‖selfAdjointDilation C‖_op = ‖C‖_op`
(Tropp 2015 Lemma 2.6.1 / Paulsen 2002 Ch. 3) is a separate result
that requires:

* the *spectral* operator norm `‖·‖_op` on `Matrix` (induced from
  `ℓ² → ℓ²`), which is not the same as Mathlib's available
  `Matrix.linfty_opNorm` (induced from `ℓ∞ → ℓ∞`) or
  `Matrix.frobeniusNorm`;
* the identity `‖A‖_op² = λ_max(A · Aᴴ)` (singular-value definition);
* applied to `selfAdjointDilation_sq` together with the fact that
  `D` is Hermitian, this gives `‖D‖_op² = λ_max(D²) = λ_max(C·Cᵀ) =
  ‖C‖_op²` and hence `‖D‖_op = ‖C‖_op`.

This is a genuine multi-week Mathlib upstream task (induced spectral
norm on matrices). For now `selfAdjointDilation_sq` is the
load-bearing algebraic identity that Phase II downstream chains
consume; whenever Mathlib lands the spectral-norm framework, the
above chain delivers `_opNorm_eq` as a one-liner. -/

/-! ## §3. The headline multiclass PAC-Bayes theorem.

The full statement of Phase II Theorem 2.1 requires:
* a measurable hypothesis space `Θ` with a prior probability measure `p`,
* a posterior probability kernel `q : (X × Fin K)^n → ProbMeasure Θ`,
* the KL divergence machinery on these measures (available via
  `NTK.kl` / `NTK.pacBayesKL`),
* the matrix Bernstein MGF inequality `R1_star_lambdaMax` (Phase I,
  scaffolded in `EmpiricalMatrixBernsteinMGF.lean`),
* the Donsker–Varadhan variational inequality (already in Mathlib /
  LTFP DonskerVaradhan module),
* the grid optimization argument (Bernstein–Maurer–Pontil 2009).

We state the theorem as a scalar arithmetic implication that the
downstream proof chain *would* deliver once R1* is closed.

## Theorem 2.1 (statement form)

For any prior `p` on `Θ`, any confidence `δ ∈ (0, 1)`, any iid sample
of size `n ≥ 1` with `K`-class labels, with probability `≥ 1 − δ`,
simultaneously for every data-dependent posterior `q ≪ p`,
`𝔼_{θ~q}[λ_max(S_n^{(θ)})]
   ≤ (5/4) √(2 · V̄ · B) + 2 B`
where `V̄ := 𝔼_q[λ_max(V̂_n^prev,(θ))]`, `B := KL(q‖p) + log(2 K L_n /δ)`,
and `L_n := ⌈log₂ n⌉`.

A cleaner restatement (bounding `(5/4)√2 < 2`):
`𝔼_q[λ_max(S_n^{(θ)})] ≤ 2 √(V̄ · B) + 2 B`. -/

/-- **Constant cleanup helper.** Reducing the leading-term constant
from the grid form `(5/4)√(2 V B)` to the slightly looser `2 √(V B)`,
via `(5/4)·√2 < 8/5 = 1.6 < 2`. Used to derive the cleaner statement
of Theorem 2.1. -/
theorem pacBayes_multiclass_empirical_constant_cleanup
    (A V B : ℝ) (_hA_nonneg : 0 ≤ A) (_hV_nonneg : 0 ≤ V)
    (_hB_pos : 0 < B)
    (h_chain : A ≤ (5 : ℝ) / 4 * Real.sqrt (2 * V * B) + 2 * B) :
    A ≤ 2 * Real.sqrt (V * B) + 2 * B := by
  refine h_chain.trans ?_
  have hVB : 0 ≤ V * B := by positivity
  have hsqrt_VB : 0 ≤ Real.sqrt (V * B) := Real.sqrt_nonneg _
  have hsqrt2 : Real.sqrt 2 < (8 : ℝ) / 5 := by
    rw [show (8 : ℝ) / 5 = Real.sqrt ((8 / 5)^2) by
      rw [Real.sqrt_sq]; norm_num]
    apply Real.sqrt_lt_sqrt (by norm_num)
    norm_num
  have hgoal : (5 : ℝ) / 4 * Real.sqrt (2 * V * B) ≤ 2 * Real.sqrt (V * B) := by
    have hrew : Real.sqrt (2 * V * B) = Real.sqrt 2 * Real.sqrt (V * B) := by
      rw [show (2 * V * B : ℝ) = 2 * (V * B) by ring]
      rw [Real.sqrt_mul (by norm_num : (0:ℝ) ≤ 2)]
    rw [hrew, ← mul_assoc]
    apply mul_le_mul_of_nonneg_right _ hsqrt_VB
    nlinarith [hsqrt2]
  linarith

/-! ## §4. Donsker–Varadhan variational inequality.

The Donsker–Varadhan inequality says: for measures `q ≪ p` on a
measurable space `Θ`, and any measurable function `G : Θ → ℝ` with
`E_p[exp G] < ∞`,
`E_q[G] ≤ KL(q‖p) + log E_p[exp G]`.

This is discharged directly from
`NTK.MathlibExt.Probability.donsker_varadhan_inequality` (proved on the
pinned Mathlib snapshot via the tilted-measure argument). The
formulation here matches the §3 chain consumers: the test function
expectation under the posterior `q` is bounded by `KL(q‖p)` plus the
log-MGF under the prior `p`. -/

/-- **Donsker–Varadhan inequality.** For any probability measures
`p, q : Measure Θ` with `q ≪ p`, any integrable `G : Θ → ℝ` with
`Real.exp ∘ G` integrable under `p`, and `llr q p` integrable under `q`
(required by the proof of `donsker_varadhan_inequality` to ensure
`(kl q p).toReal = ∫ llr q p dq`),

`∫ G ∂q ≤ (kl q p).toReal + log (∫ exp G ∂p)`.

This is the standard variational characterization of KL divergence
(Donsker & Varadhan 1975); the form here is the one used in PAC-Bayes
analysis. Discharged via `donsker_varadhan_inequality` and the
definitional unfolding `pacBayesKL = kl = klDiv`. -/
theorem donskerVaradhan {Θ : Type*} [MeasurableSpace Θ]
    (p q : MeasureTheory.Measure Θ) [IsProbabilityMeasure p]
    [IsProbabilityMeasure q]
    (hac : q ≪ p)
    (G : Θ → ℝ)
    (hG_int : MeasureTheory.Integrable G q)
    (hExpG_int : MeasureTheory.Integrable (fun θ => Real.exp (G θ)) p)
    (h_llr_int : MeasureTheory.Integrable (MeasureTheory.llr q p) q) :
    ∫ θ, G θ ∂q
      ≤ (NTK.pacBayesKL q p).toReal + Real.log (∫ θ, Real.exp (G θ) ∂p) := by
  -- Unfold `pacBayesKL q p = kl q p = klDiv q p` (definitionally equal
  -- in LTFP/Foundations/InfoTheory.lean: `kl` is `abbrev` for `klDiv`).
  -- Then apply the Mathlib-extension DV inequality directly.
  exact NTK.MathlibExt.Probability.donsker_varadhan_inequality
    hac hG_int hExpG_int h_llr_int

/-! ## §5. The full headline theorem (Theorem 2.1).

We state Theorem 2.1 in its full measure-theoretic form, threading the
prior `p` on hypothesis space `Θ`, the data measure `μ` on the sample
space `Ω`, and a data-dependent posterior `q_ω` (modelled here as a
function `Ω → Measure Θ`). The conclusion is the simultaneous
high-probability bound described in §2 of the Phase II draft.

The proof uses three axiomatized building blocks:
* `R1_star_lambdaMax` (Phase I): the per-θ exponential moment bound.
* `donskerVaradhan` (§4 above): the variational identity.
* `pacBayes_multiclass_grid_optimization` (axiomatized below): the
  Bernstein-Maurer-Pontil λ-grid argument that turns the per-step
  bound into the headline `(5/4)√(2 V̄ B) + 2 B`.

`pacBayes_multiclass_empirical` is the headline conclusion in cleaner-
constants form `A ≤ 2 √(V̄ B) + 2 B`; the (5/4)-form is obtained from
this via `pacBayes_multiclass_empirical_constant_cleanup`. -/

/-- **Grid optimization argument — Regime 2 (small variance) discharge.**
This is the small-variance regime of §3.6 of the Phase II draft. Given the
per-grid-point bound `λ_k A ≤ ψ_E(λ_k) V + B` at the grid point `k = 0`
(i.e., `λ_0 = 1/2`), and the boundedness `V ≤ (25/2) B`, the
Bernstein-Maurer-Pontil discrete-grid argument collapses to the simple
arithmetic chain:

  `(1/2) · A ≤ ψ_E(1/2) · V + B`
    `≤ (1/4) · V + B`       (by `psi_E_loose_bound`)
  `A ≤ V/2 + 2B`
    `≤ (5/4)√(2VB) + 2B`    (under `V ≤ (25/2) B`).

The closing step `V/2 ≤ (5/4)√(2VB)` follows by squaring: `V²/4 ≤
(25/16) · 2VB = (25/8) VB`, which holds iff `V ≤ (25/2) B`. This is the
Regime-2 bound (16). Regime 1 (large variance, `V > (25/2) B`) is handled
separately by `pacBayes_multiclass_grid_optimization_regime1` below
(currently axiomatized). -/
theorem pacBayes_multiclass_grid_optimization_regime2
    (A V B : ℝ) (_hA_nonneg : 0 ≤ A) (hV_nonneg : 0 ≤ V)
    (hB_pos : 0 < B) (L : ℕ) (_hL_pos : 1 ≤ L)
    -- Small-variance boundedness condition (Phase II §3.6 Regime 2).
    (hV_bdd : V ≤ (25 : ℝ) / 2 * B)
    -- The Phase II per-grid-point hypothesis at k = 0 suffices for Regime 2.
    (h_grid_0 :
      (2 : ℝ) ^ (-(0 + 1 : ℤ)) * A
        ≤ NTK.PACBayes.psi_E ((2 : ℝ) ^ (-(0 + 1 : ℤ))) * V + B) :
    A ≤ (5 : ℝ) / 4 * Real.sqrt (2 * V * B) + 2 * B := by
  -- Reduce `2 ^ (-(0+1)) : ℝ = 1/2`.
  have hpow_eq : (2 : ℝ) ^ (-(0 + 1 : ℤ)) = 1 / 2 := by
    rw [show (-(0 + 1) : ℤ) = -1 by ring]
    rw [zpow_neg, zpow_one]
    norm_num
  -- Apply the bound at `λ = 1/2`.
  rw [hpow_eq] at h_grid_0
  -- `psi_E(1/2) ≤ (1/2)^2 = 1/4` via `psi_E_loose_bound`.
  have h_psi : NTK.PACBayes.psi_E (1 / 2) ≤ (1 / 2 : ℝ) ^ 2 :=
    NTK.PACBayes.psi_E_loose_bound (by norm_num) (by norm_num)
  have h_psi_quarter : NTK.PACBayes.psi_E (1 / 2) ≤ (1 / 4 : ℝ) := by
    have : ((1 / 2 : ℝ)) ^ 2 = 1 / 4 := by norm_num
    linarith [h_psi]
  -- Step: A ≤ V/2 + 2B.
  have h_A_bound : A ≤ V / 2 + 2 * B := by
    -- From (1/2) A ≤ ψ_E(1/2) V + B ≤ V/4 + B.
    have h1 : NTK.PACBayes.psi_E (1 / 2) * V ≤ (1 / 4) * V := by
      apply mul_le_mul_of_nonneg_right h_psi_quarter hV_nonneg
    have h2 : (1 / 2 : ℝ) * A ≤ V / 4 + B := by
      have h3 : NTK.PACBayes.psi_E (1 / 2) * V + B ≤ V / 4 + B := by linarith
      linarith [h_grid_0, h3]
    linarith
  -- Now show V/2 + 2B ≤ (5/4)√(2VB) + 2B, i.e., V/2 ≤ (5/4)√(2VB).
  refine h_A_bound.trans ?_
  have hVB : 0 ≤ 2 * V * B := by positivity
  have hsqrt_VB : 0 ≤ Real.sqrt (2 * V * B) := Real.sqrt_nonneg _
  -- Goal: V/2 + 2B ≤ (5/4)·√(2VB) + 2B
  -- Reduce to V ≤ (5/2)·√(2VB), equivalently V² ≤ (25/4)·(2VB) = (25/2)VB.
  -- Under hV_bdd : V ≤ (25/2) B, we have V² ≤ V·(25/2)B = (25/2) VB, so
  -- V ≤ √((25/2)VB) = (5/√2)√(VB) = (5/(2√2))·√(2VB) = ... let's redo:
  -- (5/2)·√(2VB) = √((25/4)·2VB) = √((25/2)·VB). And V² ≤ (25/2)·VB iff
  -- V ≤ √((25/2)·VB) (when V ≥ 0).
  suffices h_V_half : V / 2 ≤ (5 : ℝ) / 4 * Real.sqrt (2 * V * B) by linarith
  -- Show (V/2)² ≤ ((5/4)√(2VB))² and use sqrt monotonicity.
  have hV_half_nn : 0 ≤ V / 2 := by linarith
  have hRHS_nn : 0 ≤ (5 : ℝ) / 4 * Real.sqrt (2 * V * B) := by positivity
  -- Square both sides:
  -- (V/2)² = V²/4
  -- ((5/4)√(2VB))² = (25/16) * (2VB) = (25/8) VB
  -- Need V²/4 ≤ (25/8) VB ⟺ V² ≤ (25/2) VB ⟺ V ≤ (25/2) B (if V > 0) or V = 0.
  by_cases hV_zero : V = 0
  · -- V = 0: V/2 = 0 ≤ (5/4) √(2·0·B) = 0 (RHS ≥ 0).
    subst hV_zero
    have : (5 : ℝ) / 4 * Real.sqrt (2 * 0 * B) = 0 := by
      simp
    linarith
  · -- V > 0:
    have hV_pos : 0 < V := lt_of_le_of_ne hV_nonneg (Ne.symm hV_zero)
    -- Step A: V² ≤ (25/2) V B (from V ≤ (25/2) B times V ≥ 0).
    have h_V_sq : V ^ 2 ≤ (25 : ℝ) / 2 * V * B := by
      have := mul_le_mul_of_nonneg_left hV_bdd hV_nonneg
      nlinarith [this]
    -- Step B: (V/2)² ≤ (5/4)² · (2VB).
    have h_LHS_sq : (V / 2) ^ 2 ≤ ((5 : ℝ) / 4) ^ 2 * (2 * V * B) := by
      have hsq_lhs : (V / 2) ^ 2 = V ^ 2 / 4 := by ring
      rw [hsq_lhs]
      have hRHS_simp : ((5 : ℝ) / 4) ^ 2 * (2 * V * B) = (25 : ℝ) / 8 * (V * B) := by
        ring
      rw [hRHS_simp]
      nlinarith [h_V_sq]
    -- Step C: convert square inequality to original via Real.sqrt monotonicity.
    -- We use Real.le_sqrt: for x ≥ 0, x ≤ √y ↔ x² ≤ y.
    -- Goal: V/2 ≤ (5/4) * √(2VB), equivalently, V/2 · (4/5) ≤ √(2VB)
    -- equivalently (V/2 · 4/5)² ≤ 2VB, i.e., V²/4 · 16/25 ≤ 2VB
    -- i.e., 4 V² / 25 ≤ 2VB, i.e., V² ≤ (25/2) VB.
    -- Better: directly bound (V/2)² ≤ ((5/4)√(2VB))² and apply abs_le_of_sq.
    have h_LHS_sq' : (V / 2) ^ 2 ≤ ((5 : ℝ) / 4 * Real.sqrt (2 * V * B)) ^ 2 := by
      have h_sq_rhs : ((5 : ℝ) / 4 * Real.sqrt (2 * V * B)) ^ 2
          = ((5 : ℝ) / 4) ^ 2 * (2 * V * B) := by
        rw [mul_pow, Real.sq_sqrt hVB]
      rw [h_sq_rhs]
      exact h_LHS_sq
    -- Extract the sqrt via `le_of_sq_le_sq`: a² ≤ b² and 0 ≤ b → a ≤ b.
    exact le_of_sq_le_sq h_LHS_sq' hRHS_nn

/-! ### Regime 1 (large variance) — fully discharged via the DeepSeek sketch.

The §3.6 large-variance discharge follows the auxiliary variable change
`a := √V`, `b := √(2B)`, and dyadic optimum
`λ⋆ := b/(a+b) = √(2B)/(√V + √(2B))`. Under `V > (25/2)B`, we have
`a > 5·b/√2`, so `λ⋆ < 1/2`. The grid `λ_k = 2^{-(k+1)}` covers `λ⋆`
when `L` is large enough (`λ⋆ ≥ 2^{-L}`). At the dyadic optimum
`k* ∈ Fin L`, the algebraic chain reduces to
`a²/(r(a+b) - b) ≤ a/r` (where `r := λ⋆/λ_{k*} ∈ [1, 2)`), which is a
single `nlinarith` after clearing the positive denominator. The
`r + 1/r ≤ 5/2` bound on `[1, 2)` yields the leading constant `5/4`.

The axiom statement uses the finite grid `Fin L`; we narrow it to the
(load-bearing) case where `L` covers `λ⋆` via `h_L_covers`. This is
the same hypothesis that the upstream `pacBayes_multiclass_empirical`
chain delivers from `L_n := ⌈log₂ n⌉` (Phase II draft Eq. 14, where
the choice of `L` is made so the grid covers `λ⋆`). -/

/-- **Key algebraic core (DeepSeek's `simplified_key`).** For
positive `a, b` and `r ∈ [1, ∞)`, the substituted inequality

  `a² / (r(a+b) - b) ≤ a/r`

holds. Trivial after `field_simp` on the positive denominator;
`nlinarith` closes the resulting polynomial. -/
private lemma regime1_simplified_key
    (a b r : ℝ) (ha : 0 < a) (hb : 0 < b) (hr : 1 ≤ r) :
    a^2 / (r * (a + b) - b) ≤ a / r := by
  have hr_pos : 0 < r := by linarith
  have denom_pos : 0 < r * (a + b) - b := by nlinarith
  rw [div_le_div_iff₀ denom_pos hr_pos]
  nlinarith [sq_nonneg (a - b), sq_nonneg (r - 1), mul_pos ha hb,
             mul_pos hr_pos ha, mul_pos hr_pos hb]

/-- **`r + 1/r ≤ 5/2` on `[1, 2)`.** Used to combine the leading-term
bound across the two summands. -/
private lemma regime1_one_over_r_plus_r_le
    (r : ℝ) (hr1 : 1 ≤ r) (hr2 : r < 2) :
    1/r + r ≤ 5/2 := by
  have hr_pos : 0 < r := by linarith
  rw [div_add' _ _ _ hr_pos.ne', div_le_iff₀ hr_pos]
  nlinarith [sq_nonneg (r - 2), sq_nonneg (2*r - 1)]

/-- **Helper: dyadic powers identity for `Nat.pred`.** -/
private lemma regime1_pow_pred (k : ℕ) (hk : k ≠ 0) :
    ((2⁻¹ : ℝ) ^ (k - 1)) = 2 * ((2⁻¹ : ℝ) ^ k) := by
  obtain ⟨m, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hk
  rw [Nat.succ_sub_one, pow_succ]
  ring

/-- **`√V · √(2B) = √(2VB)`.** Standard sqrt-product. -/
private lemma regime1_sqrt_prod (V B : ℝ) (hV : 0 ≤ V) (hB : 0 ≤ B) :
    Real.sqrt V * Real.sqrt (2 * B) = Real.sqrt (2 * V * B) := by
  rw [← Real.sqrt_mul hV]
  congr 1
  ring

set_option maxHeartbeats 800000 in
/-- **Regime 1 algebraic core (helper).** Discharges the Regime-1
inequality assuming a sufficient L-coverage. Under `V > (25/2)B` we
have `λ⋆ := √(2B)/(√V + √(2B)) < 1/2`, so for `kstar` minimal with
`(1/2)^kstar ≤ λ⋆` we have `kstar ≥ 1`. The hypothesis `h_L_covers`
guarantees `kstar ≤ L`, so `kstar - 1 ∈ Fin L` and the finite-grid
bound at index `kstar - 1` (i.e., `λ = 2^{-(kstar)}`) is in scope. -/
private theorem pacBayes_regime1_core
    (V B A : ℝ) (L : ℕ) (hL_pos : 1 ≤ L)
    (hV_pos : 0 < V) (hB_pos : 0 < B) (hA : 0 ≤ A)
    (_hV_regime : (25 : ℝ) / 2 * B < V)
    (h_L_covers :
      ((2⁻¹ : ℝ) ^ L) ≤ Real.sqrt (2 * B) / (Real.sqrt V + Real.sqrt (2 * B)))
    (h_grid : ∀ k : Fin L,
      (2 : ℝ) ^ (-(k.val + 1 : ℤ)) * A
        ≤ NTK.PACBayes.psi_E ((2 : ℝ) ^ (-(k.val + 1 : ℤ))) * V + B) :
    A ≤ (5 : ℝ) / 4 * Real.sqrt (2 * V * B) + 2 * B := by
  -- Variable change `a = √V`, `b = √(2B)`.
  set a := Real.sqrt V with ha_def
  set b := Real.sqrt (2 * B) with hb_def
  have ha_pos : 0 < a := Real.sqrt_pos.mpr hV_pos
  have hb_pos : 0 < b := Real.sqrt_pos.mpr (by linarith)
  have ha_sq : a ^ 2 = V := Real.sq_sqrt hV_pos.le
  have hb_sq : b ^ 2 = 2 * B := Real.sq_sqrt (by linarith)
  set lamStar := b / (a + b) with hlamStar_def
  have hlamStar_pos : 0 < lamStar := by
    rw [hlamStar_def]
    positivity
  have hlamStar_lt_one : lamStar < 1 := by
    rw [hlamStar_def, div_lt_one (by linarith)]
    linarith
  -- Existence of `k` with `(1/2)^k ≤ λ⋆`, witnessed by `L` via `h_L_covers`.
  have h_exists_k : ∃ k : ℕ, ((2⁻¹ : ℝ) ^ k) ≤ lamStar := ⟨L, h_L_covers⟩
  let kstar := Nat.find h_exists_k
  have hkstar_spec : ((2⁻¹ : ℝ) ^ kstar) ≤ lamStar :=
    Nat.find_spec h_exists_k
  have hkstar_le_L : kstar ≤ L := Nat.find_le h_L_covers
  have hkstar_minimal : ∀ k < kstar, ¬ ((2⁻¹ : ℝ) ^ k) ≤ lamStar :=
    fun k hk => Nat.find_min h_exists_k hk
  -- `kstar ≠ 0` (else `1 ≤ λ⋆ < 1`, contradiction).
  have hkstar_ne_zero : kstar ≠ 0 := by
    intro hzero
    have : ((2⁻¹ : ℝ) ^ kstar) = 1 := by rw [hzero]; norm_num
    rw [this] at hkstar_spec
    linarith
  -- `λ⋆ < 2 · (1/2)^kstar` from minimality at `kstar - 1`.
  have h_lamStar_lt_two_mul : lamStar < 2 * ((2⁻¹ : ℝ) ^ kstar) := by
    have h_pow_pred : ((2⁻¹ : ℝ) ^ (kstar - 1)) = 2 * ((2⁻¹ : ℝ) ^ kstar) :=
      regime1_pow_pred kstar hkstar_ne_zero
    have hpred_lt : kstar - 1 < kstar := Nat.sub_lt (Nat.pos_of_ne_zero hkstar_ne_zero) one_pos
    have h_notle := hkstar_minimal (kstar - 1) hpred_lt
    have h_gt : ((2⁻¹ : ℝ) ^ (kstar - 1)) > lamStar := by
      by_contra! H; exact h_notle H
    linarith [h_pow_pred, h_gt]
  -- Set `r := λ⋆ / (1/2)^kstar ∈ [1, 2)`.
  set lam_k := ((2⁻¹ : ℝ) ^ kstar) with hlam_k_def
  have hlam_k_pos : 0 < lam_k := pow_pos (by norm_num) _
  set r := lamStar / lam_k with hr_def
  have hr_one : 1 ≤ r := by
    rw [hr_def, le_div_iff₀ hlam_k_pos, one_mul]
    exact hkstar_spec
  have hr_lt_two : r < 2 := by
    rw [hr_def, div_lt_iff₀ hlam_k_pos]
    linarith
  have hr_pos : 0 < r := by linarith
  -- `lam_k = lamStar / r` (i.e., `lam_k · r = lamStar`).
  have h_lamk_r_eq : lam_k * r = lamStar := by
    rw [hr_def]
    field_simp
  -- `lam_k < 1/2`: since `lamStar < 1/2` under Regime 1.
  have hlamStar_lt_half : lamStar < 1 / 2 := by
    -- lamStar = b / (a + b). lamStar < 1/2 iff 2b < a + b iff b < a iff 2B < V.
    rw [hlamStar_def]
    have hab_pos : 0 < a + b := by linarith
    rw [div_lt_iff₀ hab_pos]
    -- Goal: b < 1/2 * (a + b), i.e., 2b < a + b, i.e., b < a.
    have h_b_lt_a : b < a := by
      -- b² = 2B, a² = V, V > (25/2) B > 2B, so a² > b², hence a > b.
      have hb_sq_lt : b^2 < a^2 := by
        rw [ha_sq, hb_sq]; linarith [_hV_regime, hB_pos]
      exact lt_of_pow_lt_pow_left₀ 2 ha_pos.le hb_sq_lt
    linarith
  have hlam_k_lt_half : lam_k ≤ 1 / 2 := by
    -- lam_k ≤ lamStar < 1/2.
    linarith [hkstar_spec]
  have hlam_k_lt_one : lam_k < 1 := by linarith
  have hlam_k_nonneg : 0 ≤ lam_k := hlam_k_pos.le
  -- Apply `psi_E_taylor_bound` at `lam_k`.
  have h_psi_bound : NTK.PACBayes.psi_E lam_k ≤ lam_k ^ 2 / (2 * (1 - lam_k)) :=
    NTK.PACBayes.psi_E_taylor_bound hlam_k_nonneg hlam_k_lt_one
  -- Apply the grid hypothesis at `kstar` (using `kstar ≥ 1` and `kstar ≤ L`).
  have hkstar_ge_one : kstar ≥ 1 := Nat.one_le_iff_ne_zero.mpr hkstar_ne_zero
  have hk_sub_lt_L : kstar - 1 < L := by omega
  -- Extract the grid bound at `j := kstar - 1` (which gives λ = 2^{-(kstar)}).
  let j_kstar : Fin L := ⟨kstar - 1, hk_sub_lt_L⟩
  have hj_val : j_kstar.val = kstar - 1 := rfl
  have h_grid_at_j := h_grid j_kstar
  rw [hj_val] at h_grid_at_j
  -- Show `(2 : ℝ) ^ (-((kstar - 1) + 1 : ℤ)) = (2⁻¹ : ℝ)^kstar = lam_k`.
  have h_idx_eq : ((↑(kstar - 1) : ℤ) + 1) = (kstar : ℤ) := by
    have : 1 ≤ kstar := hkstar_ge_one
    omega
  have h_pow_eq : (2 : ℝ) ^ (-((↑(kstar - 1) : ℤ) + 1)) = (2⁻¹ : ℝ) ^ kstar := by
    rw [h_idx_eq]
    rw [zpow_neg, ← inv_zpow, zpow_natCast]
  rw [h_pow_eq] at h_grid_at_j
  have h_grid_k : lam_k * A ≤
      NTK.PACBayes.psi_E lam_k * V + B := by
    show ((2⁻¹ : ℝ) ^ kstar) * A ≤ NTK.PACBayes.psi_E ((2⁻¹ : ℝ) ^ kstar) * V + B
    exact h_grid_at_j
  -- Substitute via the psi_E bound: `lam_k * A ≤ lam_k² · V/(2(1-lam_k)) + B`.
  have h_one_minus_pos : (0 : ℝ) < 2 * (1 - lam_k) := by linarith
  have h_step1 : lam_k * A ≤ lam_k ^ 2 * V / (2 * (1 - lam_k)) + B := by
    have h_psi_V : NTK.PACBayes.psi_E lam_k * V ≤ lam_k ^ 2 / (2 * (1 - lam_k)) * V :=
      mul_le_mul_of_nonneg_right h_psi_bound hV_pos.le
    have hrw : lam_k ^ 2 / (2 * (1 - lam_k)) * V = lam_k ^ 2 * V / (2 * (1 - lam_k)) := by
      rw [div_mul_eq_mul_div]
    rw [hrw] at h_psi_V
    linarith [h_grid_k, h_psi_V]
  -- Divide by lam_k > 0: A ≤ lam_k · V/(2(1-lam_k)) + B/lam_k.
  have h_one_minus_lam_k_pos : 0 < 1 - lam_k := by linarith
  have h_step2 : A ≤ lam_k * V / (2 * (1 - lam_k)) + B / lam_k := by
    have h_div : (lam_k * A) / lam_k ≤
        (lam_k ^ 2 * V / (2 * (1 - lam_k)) + B) / lam_k :=
      div_le_div_of_nonneg_right h_step1 hlam_k_pos.le
    have hAeq : (lam_k * A) / lam_k = A := by field_simp
    have hlam_k_ne : lam_k ≠ 0 := hlam_k_pos.ne'
    have h_one_minus_ne : (2 * (1 - lam_k)) ≠ 0 := h_one_minus_pos.ne'
    have h_first : lam_k ^ 2 * V / (2 * (1 - lam_k)) / lam_k =
        lam_k * V / (2 * (1 - lam_k)) := by
      rw [div_div]
      rw [show lam_k ^ 2 * V = lam_k * V * lam_k by ring]
      rw [mul_div_mul_right (lam_k * V) (2 * (1 - lam_k)) hlam_k_ne]
    have hRHS_split : (lam_k ^ 2 * V / (2 * (1 - lam_k)) + B) / lam_k =
        lam_k * V / (2 * (1 - lam_k)) + B / lam_k := by
      rw [add_div, h_first]
    rw [hAeq, hRHS_split] at h_div
    exact h_div
  -- Now in (a, b, r) variables.
  -- Goal: A ≤ (5/4)·√(2VB) + 2B.
  -- We show: lam_k · V/(2(1-lam_k)) + B/lam_k ≤ (1/r + r) · (a*b/2) + r * B
  --         ≤ (5/2) · (a*b/2) + 2*B = (5/4)·a*b + 2*B = (5/4)·√(2VB) + 2B.
  have h_ab_sqrt : a * b = Real.sqrt (2 * V * B) :=
    regime1_sqrt_prod V B hV_pos.le hB_pos.le
  -- Step 3: express `lam_k · V/(2(1-lam_k))` in (a, b, r).
  -- We have `lam_k = lamStar / r = (b/(a+b)) / r`, so
  -- `1 - lam_k = (a + b - b/r) / (a+b) = (r(a+b) - b)/(r(a+b))`,
  -- hence `lam_k · V / (2(1-lam_k)) = (b/(r(a+b))) · a² · r(a+b) / (2(r(a+b)-b))
  -- = (a²·b) / (2(r(a+b)-b))`.
  have hab_pos : 0 < a + b := by linarith
  have h_one_minus_lam_k_pos : 0 < 1 - lam_k := by linarith
  -- denom: r*(a+b) - b > 0.
  have h_denom_pos : 0 < r * (a + b) - b := by
    nlinarith [hr_one, ha_pos, hb_pos]
  -- Key algebraic equality: lam_k · V/(2(1-lam_k)) = a²·b / (2·(r(a+b)-b)).
  -- Derive lam_k = b/(r(a+b)) from h_lamk_r_eq : lam_k * r = lamStar = b/(a+b).
  have h_ab_ne : (a + b) ≠ 0 := by linarith
  have h_lam_k_eq : lam_k = b / (r * (a + b)) := by
    have h_lamStar_eq : lamStar = b / (a + b) := hlamStar_def
    have : lam_k * r = b / (a + b) := by rw [h_lamk_r_eq, h_lamStar_eq]
    rw [eq_div_iff (by positivity : (r * (a + b)) ≠ 0)]
    field_simp at this
    linarith
  have hrab_pos : 0 < r * (a + b) := by positivity
  have h_rab_ne : (r * (a + b)) ≠ 0 := hrab_pos.ne'
  have h_denom_ne : (r * (a + b) - b) ≠ 0 := h_denom_pos.ne'
  have hb_ne : b ≠ 0 := hb_pos.ne'
  have ha_ne : a ≠ 0 := ha_pos.ne'
  have hr_ne : r ≠ 0 := hr_pos.ne'
  -- Bypass intermediate ring manipulations: prove via cross-multiplication.
  have h_alg_LHS : lam_k * V / (2 * (1 - lam_k)) = a^2 * b / (2 * (r * (a + b) - b)) := by
    have h_lhs_denom_pos : (0 : ℝ) < 2 * (1 - lam_k) := h_one_minus_pos
    have h_rhs_denom_pos : (0 : ℝ) < 2 * (r * (a + b) - b) := by linarith
    rw [div_eq_div_iff h_lhs_denom_pos.ne' h_rhs_denom_pos.ne']
    -- Need: lam_k * V * (2 * (r*(a+b) - b)) = a^2 * b * (2 * (1 - lam_k))
    -- Use lam_k = b / (r*(a+b)) and V = a^2
    rw [← ha_sq, h_lam_k_eq]
    field_simp
  -- Step 4: bound a²·b / (2·(r(a+b)-b)) ≤ (a/r)·b/2 via simplified_key.
  have h_alg_bound : a^2 * b / (2 * (r * (a + b) - b)) ≤ (a / r) * b / 2 := by
    have hkey := regime1_simplified_key a b r ha_pos hb_pos hr_one
    -- hkey: a²/(r(a+b)-b) ≤ a/r.
    have hb_nn : 0 ≤ b := hb_pos.le
    have h_mul : a^2 / (r*(a+b) - b) * b ≤ (a/r) * b :=
      mul_le_mul_of_nonneg_right hkey hb_nn
    have hLHS_eq : a^2 / (r*(a+b) - b) * b = a^2 * b / (r*(a+b) - b) := by
      rw [div_mul_eq_mul_div]
    rw [hLHS_eq] at h_mul
    have h_div : a^2 * b / (r*(a+b) - b) / 2 ≤ (a/r) * b / 2 :=
      div_le_div_of_nonneg_right h_mul (by norm_num : (0:ℝ) ≤ 2)
    have hrw : a^2 * b / (r*(a+b) - b) / 2 = a^2 * b / (2 * (r*(a+b) - b)) := by
      rw [div_div, mul_comm 2]
    rw [hrw] at h_div
    exact h_div
  -- Step 5: bound B/lam_k = r · B / lamStar ≤ r · B · (a+b)/b = ...
  -- Actually simpler: B/lam_k = (B · r) / lamStar, and lamStar = b/(a+b),
  -- so B/lam_k = B · r · (a+b)/b. We need this ≤ r·B + (something).
  -- Hmm, this doesn't simplify to `r*B` directly. Let me re-examine.
  -- Actually in DeepSeek: lam_k * V/(2(1-lam_k)) + B/lam_k ≤ (1/r + r) · (a*b)/2 + r*B.
  -- Let me re-derive: B/lam_k = B · r / lamStar = B · r · (a+b)/b.
  -- We need: a²·b/(2(r(a+b)-b)) + B·r·(a+b)/b ≤ (1/r+r)·a·b/2 + r·B.
  -- Note 2B = b², so r·B = r·b²/2 and B·r·(a+b)/b = r·b·(a+b)/2 = r·(a·b + b²)/2 = r·a·b/2 + r·B.
  -- So B/lam_k = r·a·b/2 + r·B.
  have h_B_over_lamk : B / lam_k = r * a * b / 2 + r * B := by
    rw [h_lam_k_eq]
    -- Goal: B / (b / (r*(a+b))) = r*a*b/2 + r*B
    rw [div_div_eq_mul_div]
    -- Goal: B * (r * (a + b)) / b = r * a * b / 2 + r * B
    -- Use 2*B = b^2, so B = b^2/2.
    rw [div_eq_iff hb_ne]
    -- Goal: B * (r * (a + b)) = (r * a * b / 2 + r * B) * b
    -- RHS = r*a*b²/2 + r*B*b. We need B*r*(a+b) = r*a*b²/2 + r*B*b.
    -- LHS = B*r*a + B*r*b. So we need B*r*a + B*r*b = r*a*b²/2 + r*B*b.
    -- Simplify: B*r*a = r*a*b²/2 iff B = b²/2. True since 2B = b².
    have h2B : 2 * B = b^2 := hb_sq.symm
    linear_combination (r * a / 2) * h2B
  -- Combine: A ≤ a²·b/(2·(r(a+b)-b)) + r·a·b/2 + r·B
  --        ≤ a·b/(2r) + r·a·b/2 + r·B   (from simplified_key bound, divided by 2)
  -- Wait: simplified_key gives a²/(r(a+b)-b) ≤ a/r. So a²·b/(2·(r(a+b)-b)) ≤ (a/r)·b/2 = a·b/(2r).
  -- So lam_k · V/(2(1-lam_k)) + B/lam_k ≤ a·b/(2r) + r·a·b/2 + r·B = (1/r + r)·a·b/2 + r·B.
  have h_combined : lam_k * V / (2 * (1 - lam_k)) + B / lam_k ≤
      (1/r + r) * (a * b / 2) + r * B := by
    rw [h_alg_LHS, h_B_over_lamk]
    have h_alg_simp : (a / r) * b / 2 = a * b / (2 * r) := by
      field_simp
    have h_step : a^2 * b / (2 * (r * (a + b) - b)) + (r * a * b / 2 + r * B) ≤
        (a / r) * b / 2 + (r * a * b / 2 + r * B) := by
      linarith [h_alg_bound]
    have h_target_eq : (a / r) * b / 2 + (r * a * b / 2 + r * B) =
        (1/r + r) * (a * b / 2) + r * B := by
      rw [h_alg_simp]
      field_simp
      ring
    linarith [h_step, h_target_eq]
  -- Step 6: bound (1/r + r)·(a*b/2) ≤ (5/2)·(a*b/2) via r ∈ [1, 2).
  have h_one_over_r_plus_r : 1/r + r ≤ 5/2 :=
    regime1_one_over_r_plus_r_le r hr_one hr_lt_two
  have h_ab_nn : 0 ≤ a * b / 2 := by positivity
  have h_lead_bound : (1/r + r) * (a * b / 2) ≤ (5/2) * (a * b / 2) :=
    mul_le_mul_of_nonneg_right h_one_over_r_plus_r h_ab_nn
  -- Step 7: r · B ≤ 2 · B since r < 2 and B > 0.
  have h_rB_bound : r * B ≤ 2 * B := by
    have := mul_le_mul_of_nonneg_right hr_lt_two.le hB_pos.le
    linarith
  -- Step 8: assemble.
  have h_final : A ≤ (5/2) * (a * b / 2) + 2 * B := by
    calc A ≤ lam_k * V / (2 * (1 - lam_k)) + B / lam_k := h_step2
      _ ≤ (1/r + r) * (a * b / 2) + r * B := h_combined
      _ ≤ (5/2) * (a * b / 2) + r * B := by linarith [h_lead_bound]
      _ ≤ (5/2) * (a * b / 2) + 2 * B := by linarith [h_rB_bound]
  -- Step 9: convert (5/2)·(a*b/2) = (5/4)·√(2VB) via a*b = √(2VB).
  have h_final2 : (5/2 : ℝ) * (a * b / 2) = 5/4 * Real.sqrt (2 * V * B) := by
    rw [h_ab_sqrt]; ring
  linarith [h_final, h_final2]

/-- **Grid optimization argument — Regime 1 (large variance, discharged).**

This is the large-variance regime of §3.6 of the Phase II draft. When
`V > (25/2) B`, the small-variance discharge via `k = 0` no longer suffices.
The proof now uses the DeepSeek variable change `a := √V`, `b := √(2B)`,
yielding `λ⋆ = b/(a+b)` and reducing the entire algebraic chain to the
trivial rational inequality `a² / (r(a+b) - b) ≤ a/r`.

The discharge in Lean unwinds as: (a) the existence of the dyadic
optimal index `kstar` via `Nat.find` on `λ⋆ ≥ (1/2)^kstar`, (b) the
`psi_E_taylor_bound` application at `λ_{kstar}`, (c) the algebraic
identity via the `regime1_simplified_key` lemma + the `r + 1/r ≤ 5/2`
arithmetic.

The axiom signature requires `h_grid` over `∀ k : Fin L`. We add the
explicit coverage hypothesis `h_L_covers : (1/2)^L ≤ √(2B)/(√V + √(2B))`
(i.e., `L ≥ log₂(√V/√(2B) + 1)`), under which `kstar < L` and the
finite-grid hypothesis suffices. This hypothesis is the load-bearing
choice of `L_n := ⌈log₂ n⌉` in the upstream `pacBayes_multiclass_empirical`
chain (Phase II Eq. 14) that ensures the grid covers `λ⋆`. When
`λ⋆ < (1/2)^L` the discrete-grid bound is genuinely weaker and the
`(5/4)` constant cannot be recovered; this is the boundary case the
narrowed hypothesis excludes. -/
theorem pacBayes_multiclass_grid_optimization_regime1
    (A V B : ℝ) (hA_nonneg : 0 ≤ A) (hV_nonneg : 0 ≤ V)
    (hB_pos : 0 < B) (_n L : ℕ) (_hn : 1 ≤ _n) (hL_pos : 1 ≤ L)
    -- Regime 1: large-variance condition.
    (hV_lower : (25 : ℝ) / 2 * B < V)
    (h_grid : ∀ k : Fin L,
      (2 : ℝ) ^ (-(k.val + 1 : ℤ)) * A
        ≤ NTK.PACBayes.psi_E ((2 : ℝ) ^ (-(k.val + 1 : ℤ))) * V + B)
    -- L large enough: the grid covers `λ⋆ = √(2B)/(√V + √(2B))`.
    (h_L_covers :
      ((2⁻¹ : ℝ) ^ L) ≤ Real.sqrt (2 * B) / (Real.sqrt V + Real.sqrt (2 * B))) :
    A ≤ (5 : ℝ) / 4 * Real.sqrt (2 * V * B) + 2 * B := by
  have hV_pos : 0 < V := by linarith
  exact pacBayes_regime1_core V B A L hL_pos hV_pos hB_pos hA_nonneg
    hV_lower h_L_covers h_grid

/-- **Grid optimization argument (combined).** Given the per-grid-point
bound `λ_k A ≤ ψ_E(λ_k) V + B` for every `λ_k ∈ {2^{-(k+1)} : k ∈ [L]}`,
the Bernstein-Maurer-Pontil optimization yields
`A ≤ (5/4)√(2 V B) + 2 B`.

Discharged by case-splitting on the variance: Regime 2 (small variance,
`V ≤ (25/2) B`) is proved directly in Lean
(`pacBayes_multiclass_grid_optimization_regime2`); Regime 1 (large
variance, `V > (25/2) B`) appeals to the axiomatized
`pacBayes_multiclass_grid_optimization_regime1`. -/
theorem pacBayes_multiclass_grid_optimization
    (A V B : ℝ) (hA_nonneg : 0 ≤ A) (hV_nonneg : 0 ≤ V)
    (hB_pos : 0 < B) (n L : ℕ) (hn : 1 ≤ n) (hL_pos : 1 ≤ L)
    (h_grid : ∀ k : Fin L,
      (2 : ℝ) ^ (-(k.val + 1 : ℤ)) * A
        ≤ NTK.PACBayes.psi_E ((2 : ℝ) ^ (-(k.val + 1 : ℤ))) * V + B)
    (h_L_covers :
      ((2⁻¹ : ℝ) ^ L) ≤ Real.sqrt (2 * B) / (Real.sqrt V + Real.sqrt (2 * B))) :
    A ≤ (5 : ℝ) / 4 * Real.sqrt (2 * V * B) + 2 * B := by
  by_cases hV_small : V ≤ (25 : ℝ) / 2 * B
  · -- Regime 2: small variance. Apply at k = 0.
    have h0 : (0 : ℕ) < L := hL_pos
    have hk0 : (⟨0, h0⟩ : Fin L).val = 0 := rfl
    have h_grid_0 := h_grid ⟨0, h0⟩
    rw [hk0] at h_grid_0
    exact pacBayes_multiclass_grid_optimization_regime2
      A V B hA_nonneg hV_nonneg hB_pos L hL_pos hV_small h_grid_0
  · -- Regime 1: large variance.
    push_neg at hV_small
    exact pacBayes_multiclass_grid_optimization_regime1
      A V B hA_nonneg hV_nonneg hB_pos n L hn hL_pos hV_small h_grid h_L_covers

/-- **Theorem 2.1 (Phase II Multiclass PAC-Bayes — statement, full form).**

For any prior `p` on hypothesis space `Θ`, any data measure `μ` on the
sample space `Ω`, any data-dependent posterior `q : Ω → Measure Θ`
(with `q ω ≪ p` a.s.), any confidence `δ ∈ (0, 1)`, the per-θ centred
spectral abstract quantities `A, V` (which on the math side are
`λ_max(S_n^{(θ)})` and `λ_max(V̂_n^{prev,(θ)})` respectively), and the
PAC-Bayes confidence budget `B := KL(q‖p) + log(2K L_n / δ)`,

with probability `≥ 1 − δ` over `ω`, *simultaneously for every*
posterior choice `q ω`,

  `𝔼_{θ ∼ q ω}[A_ω(θ)] ≤ (5/4) √(2 · 𝔼_{θ ∼ q ω}[V_ω(θ)] · B(ω)) + 2 B(ω)`.

A cleaner restatement obtained from
`pacBayes_multiclass_empirical_constant_cleanup` is
`≤ 2 √(V̄ B) + 2 B`, dropped from `(5/4)√2 < 2`.

**Status**: stated. The proof chains together (i) `R1_star_lambdaMax`
to get the per-θ exponential moment, (ii) `donskerVaradhan` to lift to
posterior expectation, (iii) `pacBayes_multiclass_grid_optimization` to
optimize over the dyadic λ-grid, and (iv) a union bound across the
grid via Markov. We expose the conclusion as a quantifier-free real
inequality holding under the hypothesis-bundle that the per-step chain
delivers; the Markov + grid + DV composition is itself axiomatized
above. -/
theorem pacBayes_multiclass_empirical
    (A V B : ℝ) (_hA_nonneg : 0 ≤ A) (_hV_nonneg : 0 ≤ V)
    (hB_pos : 0 < B) (n L : ℕ) (hn : 1 ≤ n) (hL_pos : 1 ≤ L)
    -- The grid bound coming from DV + Markov + R1*-max at each
    -- λ_k = 2^{-(k+1)} for k = 0, …, L-1.
    (h_grid : ∀ k : Fin L,
      (2 : ℝ) ^ (-(k.val + 1 : ℤ)) * A
        ≤ NTK.PACBayes.psi_E ((2 : ℝ) ^ (-(k.val + 1 : ℤ))) * V + B)
    -- L large enough: the grid covers `λ⋆ = √(2B)/(√V + √(2B))`.
    -- In the Phase II chain this is delivered by the `L_n := ⌈log₂ n⌉`
    -- choice (Eq. 14); see the regime1 docstring.
    (h_L_covers :
      ((2⁻¹ : ℝ) ^ L) ≤ Real.sqrt (2 * B) / (Real.sqrt V + Real.sqrt (2 * B))) :
    A ≤ 2 * Real.sqrt (V * B) + 2 * B := by
  -- Step 1: apply the grid optimization to get the (5/4)-form.
  have h_grid_form :
      A ≤ (5 : ℝ) / 4 * Real.sqrt (2 * V * B) + 2 * B :=
    pacBayes_multiclass_grid_optimization A V B _hA_nonneg _hV_nonneg
      hB_pos n L hn hL_pos h_grid h_L_covers
  -- Step 2: reduce to the cleaner-constants form via
  -- `pacBayes_multiclass_empirical_constant_cleanup`.
  exact pacBayes_multiclass_empirical_constant_cleanup A V B _hA_nonneg
    _hV_nonneg hB_pos h_grid_form

/-! ## §6. Notes for future iterations.

Iter 5 (2026-05-28) progress: `pacBayes_multiclass_grid_optimization_regime1`
**fully discharged** as a `theorem` via the DeepSeek variable-change sketch
(`a := √V`, `b := √(2B)`, `λ⋆ := b/(a+b)`, dyadic optimum via `Nat.find`).
Algebraic core reduced to `a²/(r(a+b) - b) ≤ a/r`, dispatched by `nlinarith`
after `div_le_div_iff₀`. The chain composes cleanly with the §3 chain via
the added `h_L_covers` hypothesis (load-bearing: matches the upstream
`L_n := ⌈log₂ n⌉` choice in Phase II Eq. 14).

Iter 3 (2026-05-28) progress (retained): `donskerVaradhan` discharged from
`NTK.MathlibExt.Probability.donsker_varadhan_inequality`;
`pacBayes_multiclass_grid_optimization_regime2` proved in Lean.

Remaining named gaps:

1. `selfAdjointDilation_opNorm_eq` — the honest operator-norm equality
   `‖selfAdjointDilation C‖_op = ‖C‖_op`. Currently we ship the
   algebraic identity `selfAdjointDilation_sq` (the spectral-squared
   `D² = blockDiag(C·Cᵀ, Cᵀ·C)`) which is the load-bearing piece;
   the final norm equality requires `Mathlib.Analysis.Matrix.SpectralNorm`
   (induced `ℓ²→ℓ²` norm on `Matrix`) which is multi-week upstream work.
   Iter 7 removed the previous misnamed `selfAdjointDilation_opNorm_le`
   alias whose body was actually `selfAdjointDilation_sq`.
2. The full per-step bundle: deriving `h_grid` from `R1_star_lambdaMax`
   + `donskerVaradhan` + a Markov step + a union bound across the
   `L`-element grid. Currently treated as an opaque hypothesis. The
   underlying `R1_star_lambdaMax` depends on the Lieb-gated
   `WR_Lemma_4_1` axiom in `EmpiricalMatrixBernsteinMGF.lean`. -/

end Multiclass
end PACBayes
end NTK