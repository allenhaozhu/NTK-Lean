/-
Copyright (c) 2026 Hao Zhu. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Hao Zhu
-/
import NTK.MathlibExt.MatrixAnalysis.MatrixBernsteinFinal
import NTK.MathlibExt.MatrixAnalysis.HermitianSqLeNormSqOne
import NTK.MathlibExt.MatrixAnalysis.RowCovarianceLoewner
import NTK.MathlibExt.Probability.NTKConcentrationMatrixBernstein
import NTK.Preliminaries.Concentration

/-!
# Row-covariance-tightened matrix Bernstein for the NTK

This module composes `Matrix.bernstein_full`
(`MatrixAnalysis/MatrixBernsteinFinal.lean`) with the row-covariance
Loewner tightening `Matrix.row_covariance_loewner_bound`
(`MatrixAnalysis/RowCovarianceLoewner.lean`) to produce a tightened
matrix Bernstein bound in which the variance proxy `σ²` is instantiated
as the **row-covariance operator norm** `‖Σ‖` for
`Σ := ∑ i, ∫ x, X i x * (X i x)ᴴ ∂μ i`, rather than the coarser
scalar proxy `R² · card ι`.

Under a bounded, centered, Hermitian family `X : ι → Ω i → Matrix dn dn ℂ`,
this yields the tightened tail bound

  `P(t ≤ λ_max(∑ i, X i (ω i)))`
    `≤ matrix_bernstein_bound (card dn) t ‖Σ‖ R`

where `‖Σ‖` can be much smaller than `R² · card ι` in problems with
strong correlation structure (Chizat-Bach lazy-training NTK,
Bach 2024 §12).

## Main result

* `ProbabilityTheory.ntk_matrix_bernstein_tightened` — the row-covariance
  tightened matrix Bernstein tail bound, packaged in the form required
  by `Matrix.bernstein_full`, with `σ² := ‖Σ‖`.

## Proof strategy

1. Set `Σ := ∑ i, ∫ x, X i x * (X i x)ᴴ ∂μ i` and `σ² := ‖Σ‖`.
2. Show `0 < σ²` from `Σ ≠ 0` via `norm_pos_iff.mpr hΣ_ne`.
3. Show each summand `X i x * (X i x)ᴴ` is positive semidefinite via
   `Matrix.posSemidef_self_mul_conjTranspose`.
4. Show the integrated summand `∫ x, X i x * (X i x)ᴴ ∂μ i` is
   positive semidefinite via `Matrix.posSemidef_of_integral`
   (LTFP-local, in `Probability/NTKConcentrationMatrixBernstein.lean`).
5. Show `Σ` itself is positive semidefinite by
   `Matrix.posSemidef_sum` over the finite family `ι`.
6. Apply the norm-to-Loewner bridge
   `Matrix.PosSemidef.le_norm_smul_one_of_isHermitian` to obtain
   `Σ ≤ ‖Σ‖ • 1`.
7. Rewrite `X * Xᴴ` as `X * X` under the pointwise Hermitian hypothesis
   `(hX i x).eq` (for Hermitian `H`, `Hᴴ = H`, so `H * Hᴴ = H * H`).
   Apply `Matrix.bernstein_full` with this reshaped Loewner-form
   variance bound.

## Numerical calibration (NOT certified)

The tightening ratio `κ := (R² · card ι) / ‖Σ‖` is *not* a Lean theorem.
The `Float` `#eval` block at the end of this file only re-evaluates a
closed-form expression whose input moments were computed outside Lean by
`calibration/kappa_tanh.py` (fixed seeds; output in
`calibration/kappa_tanh_output.txt`).  The running example is the `tanh`
NTK with Gaussian weights and sphere-uniform inputs.  The data-conditional
κ distribution reported in the paper is computed only by that script.

## References

* J. A. Tropp, *An introduction to matrix concentration inequalities*,
  Foundations and Trends in Machine Learning 8 (2015), §6.1.
* F. Bach, *Learning Theory from First Principles*, MIT Press 2024,
  Chapter 12 (matrix Bernstein for the NTK).
-/

open scoped MatrixOrder Matrix.Norms.L2Operator ComplexOrder

namespace ProbabilityTheory

open MeasureTheory BigOperators Matrix

/-! ### Local wrapper: PSD-of-integral for a general `Fintype` index

`Matrix.posSemidef_of_integral` in
`Probability/NTKConcentrationMatrixBernstein.lean` is stated for the
concrete index type `Fin n`.  Here we lift it to any `Fintype dn` index
by transporting along the canonical `Fintype.equivFin` equivalence.

This is a purely structural adapter — the underlying content is
identical to the `Fin n`-specific statement. -/

/-- **PSD-of-integral (general Fintype index).** The Bochner integral of
a pointwise PSD-valued function `f : Ω → Matrix dn dn ℂ` (for any
`Fintype dn`) is positive-semidefinite. -/
lemma _root_.Matrix.posSemidef_of_integral_fintype
    {dn : Type*} [Fintype dn] [DecidableEq dn]
    {Ω : Type*} [MeasurableSpace Ω]
    (μ : Measure Ω) [IsProbabilityMeasure μ]
    (f : Ω → Matrix dn dn ℂ)
    (hf_int : Integrable f μ)
    (hf_psd : ∀ ω, (f ω).PosSemidef) :
    (∫ ω, f ω ∂μ).PosSemidef := by
  classical
  -- Transport `f` through the `dn ≃ Fin (card dn)` equivalence into
  -- `Matrix (Fin n) (Fin n) ℂ`, apply the `Fin n`-specific lemma, then
  -- transport back.
  set e : dn ≃ Fin (Fintype.card dn) := Fintype.equivFin dn with he_def
  -- Reindex map (linear, isomorphism).
  set reindex : Matrix dn dn ℂ ≃ₗ[ℂ] Matrix (Fin (Fintype.card dn))
      (Fin (Fintype.card dn)) ℂ := Matrix.reindexLinearEquiv ℂ ℂ e e with hreindex_def
  -- Continuous linear map form of the reindex (finite-dimensional, so
  -- every linear map is continuous).
  set reindexCLM : Matrix dn dn ℂ →L[ℂ] Matrix (Fin (Fintype.card dn))
      (Fin (Fintype.card dn)) ℂ :=
    LinearMap.toContinuousLinearMap reindex.toLinearMap with hreindexCLM_def
  -- `reindex` preserves `PosSemidef` pointwise (via `submatrix` reindexing).
  have h_reindex_psd :
      ∀ ω, (reindex (f ω)).PosSemidef := by
    intro ω
    -- `reindexLinearEquiv e e` acts as `submatrix e.symm e.symm`.
    have h_apply :
        reindex (f ω) = (f ω).submatrix e.symm e.symm := by
      rfl
    rw [h_apply]
    exact (hf_psd ω).submatrix e.symm
  -- Integrate: `∫ (reindex ∘ f) = reindex (∫ f)` since `reindex` is a CLM.
  have h_int_reindex :
      Integrable (fun ω => reindex (f ω)) μ :=
    reindexCLM.integrable_comp hf_int
  have h_int_swap :
      reindex (∫ ω, f ω ∂μ) = ∫ ω, reindex (f ω) ∂μ := by
    have h := ContinuousLinearMap.integral_comp_comm reindexCLM hf_int
    -- `h : ∫ x, reindexCLM (f x) ∂μ = reindexCLM (∫ x, f x ∂μ)`;
    -- `reindexCLM` and `reindex` coincide on values, so we symmetrise.
    exact h.symm
  -- Apply the `Fin n`-specific PSD-of-integral.
  have h_reindex_int_psd :
      (∫ ω, reindex (f ω) ∂μ).PosSemidef :=
    Matrix.posSemidef_of_integral μ _ h_int_reindex h_reindex_psd
  -- Transport back: `∫ f = reindex.symm (reindex (∫ f)) = reindex.symm (∫ reindex ∘ f)`.
  have h_back :
      (∫ ω, f ω ∂μ) = reindex.symm (∫ ω, reindex (f ω) ∂μ) := by
    rw [← h_int_swap, reindex.symm_apply_apply]
  rw [h_back]
  -- `reindex.symm = reindexLinearEquiv ℂ ℂ e.symm e.symm`, so
  -- `reindex.symm A = A.submatrix e e`.
  have h_symm_apply :
      ∀ A : Matrix (Fin (Fintype.card dn)) (Fin (Fintype.card dn)) ℂ,
        reindex.symm A = A.submatrix e e := by
    intro A; rfl
  rw [h_symm_apply]
  exact h_reindex_int_psd.submatrix e

set_option maxHeartbeats 800000 in
/-- **Row-covariance-tightened matrix Bernstein tail bound.**

For a centered Hermitian family `X : ∀ i : m, Ω i → Matrix dn dn ℂ` with
`‖X i ω‖ ≤ R` uniformly, the tail of the maximum eigenvalue of the
sample sum satisfies the tightened matrix Bernstein bound

  `P(t ≤ λ_max(∑ i, X i (ω i)))`
    `≤ matrix_bernstein_bound (card dn) t ‖Σ‖ R`

where `Σ := ∑ i, ∫ x, X i x * (X i x)ᴴ ∂μ i` is the **row covariance**.
The proxy `‖Σ‖` is Loewner-tighter than the standard scalar proxy
`R² · card m` (which the deterministic bridge
`Matrix.row_covariance_loewner_bound` shows sits above `‖Σ‖`).  Under
correlated NTK instances the tightening ratio
`κ := (R² · card m) / ‖Σ‖` can be substantial; the `#eval` block
below gives numerical (not certified) values for the iid tanh NTK model.

Reference: Tropp 2015 §6.1; Bach 2024 §12. -/
theorem ntk_matrix_bernstein_tightened
    {dn m : Type*} [Fintype dn] [DecidableEq dn] [Nonempty dn]
    [Fintype m] [DecidableEq m]
    {Ω : m → Type*} [∀ i, MeasurableSpace (Ω i)]
    (μ : ∀ i, MeasureTheory.Measure (Ω i))
    [∀ i, MeasureTheory.IsProbabilityMeasure (μ i)]
    (X : ∀ i, Ω i → Matrix dn dn ℂ)
    (hX : ∀ i ω, (X i ω).IsHermitian)
    (hmeas : ∀ i, MeasureTheory.AEStronglyMeasurable (X i) (μ i))
    (hXX_int : ∀ i, MeasureTheory.Integrable
      (fun ω => X i ω * (X i ω)ᴴ) (μ i))
    (R : ℝ) (hR : 0 ≤ R) (hbound : ∀ i ω, ‖X i ω‖ ≤ R)
    (hcenter : ∀ i, ∫ x, X i x ∂μ i = 0)
    (hRowCov_ne :
      (∑ i, ∫ x, X i x * (X i x)ᴴ ∂μ i) ≠
        (0 : Matrix dn dn ℂ))
    (t : ℝ) (ht : 0 < t)
    (hSum : ∀ ω : ∀ i, Ω i, (∑ i, X i (ω i)).IsHermitian)
    (hLamMeas : AEMeasurable
      (fun ω => Finset.sup' Finset.univ Finset.univ_nonempty
        (hSum ω).eigenvalues)
      (MeasureTheory.Measure.pi μ))
    (htrInt : MeasureTheory.Integrable
      (fun ω => (Matrix.trace (NormedSpace.exp
        (NTK.matrix_bernstein_theta t
            (‖∑ i, ∫ x, X i x * (X i x)ᴴ ∂μ i‖) R •
          (∑ i, X i (ω i))))).re)
      (MeasureTheory.Measure.pi μ)) :
    (MeasureTheory.Measure.pi μ).real
      {ω | t ≤ Finset.sup' Finset.univ Finset.univ_nonempty
                    (hSum ω).eigenvalues}
    ≤ NTK.matrix_bernstein_bound (Fintype.card dn) t
        (‖∑ i, ∫ x, X i x * (X i x)ᴴ ∂μ i‖) R := by
  classical
  -- Step 1: name the row-covariance `Σ` and the variance proxy `σ² := ‖Σ‖`.
  set RowCov : Matrix dn dn ℂ :=
    ∑ i, ∫ x, X i x * (X i x)ᴴ ∂μ i with hRowCov_def
  set σ2 : ℝ := ‖RowCov‖ with hσ2_def
  -- Step 2: positivity of `σ²` from `Σ ≠ 0`.
  have hσ2_pos : 0 < σ2 := by
    rw [hσ2_def]
    exact norm_pos_iff.mpr hRowCov_ne
  -- Step 3: per-summand `X i x * (X i x)ᴴ` is PSD.
  have h_summand_psd : ∀ i x, (X i x * (X i x)ᴴ).PosSemidef := by
    intro i x
    exact Matrix.posSemidef_self_mul_conjTranspose (X i x)
  -- Step 4: `∫ x, X i x * (X i x)ᴴ ∂μ i` is PSD (Bochner integral of a
  -- pointwise PSD function).
  have h_int_summand_psd :
      ∀ i, (∫ x, X i x * (X i x)ᴴ ∂μ i).PosSemidef := by
    intro i
    refine Matrix.posSemidef_of_integral_fintype (μ i) _ (hXX_int i) ?_
    intro x; exact h_summand_psd i x
  -- Step 5: `RowCov` is PSD by summing PSD summands.
  have hRowCov_psd : RowCov.PosSemidef := by
    rw [hRowCov_def]
    exact Matrix.posSemidef_sum (x := fun i => ∫ x, X i x * (X i x)ᴴ ∂μ i)
      (Finset.univ) (fun i _ => h_int_summand_psd i)
  -- Step 6: Loewner-form variance bound `RowCov ≤ σ² • 1`.
  have hRowCov_le : RowCov ≤ (σ2 : ℝ) • (1 : Matrix dn dn ℂ) := by
    -- `σ² = ‖RowCov‖` and `RowCov.PosSemidef`, so the bridge applies.
    rw [hσ2_def]
    exact hRowCov_psd.le_norm_smul_one_of_isHermitian
  -- Step 7: reshape `∫ X · Xᴴ` as `∫ X · X` using pointwise Hermitianness.
  --
  -- For each `i x`, `(X i x)ᴴ = X i x` (from `(hX i x).eq`), so
  -- `X i x * (X i x)ᴴ = X i x * X i x`.
  have h_XXH_eq_XX :
      ∀ i, (fun x => X i x * (X i x)ᴴ) = fun x => X i x * X i x := by
    intro i
    funext x
    -- `(X i x)ᴴ = X i x` by `IsHermitian.eq`.
    have h_H : (X i x)ᴴ = X i x := (hX i x).eq
    rw [h_H]
  -- Rewrite `RowCov` in the `X · X` form.
  have hRowCov_eq_XX :
      (∑ i, ∫ x, X i x * X i x ∂μ i) = RowCov := by
    rw [hRowCov_def]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    exact congrArg (fun f => ∫ x, f x ∂μ i) (h_XXH_eq_XX i) |>.symm
  -- Assemble the `X · X` form of the variance hypothesis.
  have h_var_XX :
      (∑ i, ∫ x, X i x * X i x ∂μ i) ≤ σ2 • (1 : Matrix dn dn ℂ) := by
    rw [hRowCov_eq_XX]; exact hRowCov_le
  -- Step 8: apply `Matrix.bernstein_full`.
  exact Matrix.bernstein_full μ X hX hmeas R hR hbound hcenter
    σ2 hσ2_pos h_var_XX t ht hSum hLamMeas htrInt

end ProbabilityTheory

/-! ### Numerical calibration of the tightening ratio (numerics only, NOT certified)

Everything below is `Float` arithmetic for reproducibility of the paper's
tables; none of it is a theorem.  The certified statement is
`ProbabilityTheory.ntk_matrix_bernstein_tightened` above.

Running example: `σ = tanh`, `w ~ N(0, I_d)`, zero bias, inputs
`x_1, …, x_m` iid uniform on `S^{d-1}`.  Under the paired initialisation
the width is `p = 2k` and both copies of a pair have the same slice, so
`K(θ₀) = (1/k) ∑_{i=1}^k A_i` with `k` independent summands.  The slice `A_i`
has entries `A_ab = σ(z_a) σ(z_b) + σ'(z_a) σ'(z_b) ⟨x_a, x_b⟩`
with `z_a = ⟨w, x_a⟩` (this is `neuronNTK + gradNeuronNTK`); `A` is PSD with
`‖A‖ ≤ 2m`, so the `p`-free range is `R_A = 2m` and the standard variance
proxy is `R_A² = 4m²`.

*Population* model (inputs also averaged).  By exchangeability
`E[A²] = (δ - o) I + o J` with `δ = q_0 + (m-1) q_1`, `o = 2 r_1 + (m-2) r_2`,
`q_0 = E[A_aa²]`, `q_1 = E[A_ac²]`, `r_1 = E[A_aa A_ab]`, `r_2 = E[A_ac A_cb]`
(distinct `a, b, c`).  For odd `σ` and sign-symmetric inputs `r_1 = r_2 = 0`
(flip `x_b ↦ -x_b`), so `‖E[A²]‖ = δ`.  The moments `q_0, q_1` below come
from deterministic quadrature in `calibration/kappa_tanh.py`.

The population κ is optimistic: the concentration step is over neurons
with the data fixed, and the paper therefore reports the data-conditional
`Σ(X) = E_w[A² | X]` (computed only in `calibration/kappa_tanh.py`), which
gives smaller κ.

Legacy note: earlier versions of this block evaluated clipped-ReLU moments
(κ ≈ 84.08 / 112.70); clipped-ReLU is no longer used and those values were
removed. -/

/-- Top eigenvalue of `E[A²]` in the exchangeability model
`E[A²] = (δ - o) I + o J`, `δ = q_0 + (m-1) q_1`, `o = 2 r_1 + (m-2) r_2`,
assuming `o ≥ 0` (the top eigenvector is then the all-ones vector). -/
def lamEA2 (m q0 q1 r1 r2 : Float) : Float :=
  let δ := q0 + (m - 1.0) * q1
  let o := 2.0 * r1 + (m - 2.0) * r2
  δ + (m - 1.0) * o

/-- Standard-vs-tightened variance ratio `κ = R_A² / ‖E[A²]‖ = 4 m² / lam`
(the width `p` cancels in the `p`-free normalisation). -/
def kappa (m lam : Float) : Float :=
  4.0 * m * m / lam

/-- Number of independent neuron pairs `k*` certified by the two-sided matrix
Bernstein tail for `K = (1/k) ∑_i A_i` (range `R_A = 2m`, variance proxy `v`);
the total width is `p* = 2 k*`.  Uses the
constant of the Lean statement (`bernstein_full` bounds the one-sided tail
by `2m · exp(…)`; the two-sided tail via `±X` and a union bound is `4m · exp(…)`):
`k* = log (4m/δ) · (2 v + 2 R_A t / 3) / t²`. -/
def bernsteinWidthFloat (m v t δ : Float) : Float :=
  Float.log (4.0 * m / δ) * (2.0 * v + 2.0 * (2.0 * m) * t / 3.0) / (t * t)

/-- tanh moments `q_0 = E[(σ² + σ'²)²]` (independent of `d`) and
`q_1(d) = E[(σ(z)σ(z') + σ'(z)σ'(z') g)²]` from `calibration/kappa_tanh.py`. -/
def tanhQ0 : Float := 0.744602390236
def tanhQ1d8 : Float := 0.204738148689
def tanhQ1d16 : Float := 0.178659802448

-- Population κ, (d, m) = (8, 16): expected 268.3667
#eval kappa 16.0 (lamEA2 16.0 tanhQ0 tanhQ1d8 0.0 0.0)

-- Population κ, (d, m) = (16, 32): expected 651.9120
#eval kappa 32.0 (lamEA2 32.0 tanhQ0 tanhQ1d16 0.0 0.0)

-- Width certificate at t = 0.3, δ = 0.01, (d, m) = (16, 32):
-- standard proxy v = 4 m² = 4096: expected k* ≈ 862160 pairs (p* = 2k* ≈ 1724321)
#eval bernsteinWidthFloat 32.0 4096.0 0.3 0.01
-- population row-covariance proxy: expected k* ≈ 2665 pairs (p* ≈ 5331)
#eval bernsteinWidthFloat 32.0 (lamEA2 32.0 tanhQ0 tanhQ1d16 0.0 0.0) 0.3 0.01
