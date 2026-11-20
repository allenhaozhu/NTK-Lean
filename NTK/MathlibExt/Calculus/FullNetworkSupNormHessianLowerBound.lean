/-
Copyright (c) 2026 Hao Zhu. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Hao Zhu
-/
import NTK.MathlibExt.Calculus.FullNetworkSecondFrechet
import NTK.MathlibExt.Probability.NTKTanhInstance

/-!
# A width-growing lower bound on the sup-norm Hessian of `fullNet`

`Param d m` carries the product / Pi (i.e. **sup**) norm.  In that norm the
operator norm of the second Fréchet derivative of the two-layer network
`θ ↦ fullNet σ b θ x` is **not** `O(1/√m)`: at `θ = (a, 0)` (arbitrary output
weights, zero input weights), `b = 0`, `x ≠ 0` and the unit sup-norm direction
`v = (fun _ => 1, fun _ => ‖x‖⁻¹ • x)`, the closed form of the Hessian gives

  `D²f(θ)[v, v] = (1/√m) · (2 m σ'(0) ‖x‖ + σ''(0) ‖x‖² Σ_j a_j)`,

so whenever `σ''(0) = 0` (e.g. `σ = tanh`) the operator norm is at least
`2 √m |σ'(0)| ‖x‖`, which grows with the width when `σ'(0) ≠ 0`.

## Main results

* `fullNet_supNorm_hessian_lower_bound` — general `C²` activation with
  `σ''(0) = 0`: `2 √m |σ'(0)| ‖x‖ ≤ ‖D²f(a, 0)‖`.
* `fullNet_tanh_supNorm_hessian_lower_bound` — `σ = Real.tanh`:
  `2 √m ‖x‖ ≤ ‖D²f(a, 0)‖`.
* `not_hHess_tanh_supNorm` — for `σ = tanh`, the hypothesis
  `‖D²f(a, 0)‖ ≤ L₀ / √m` fails as soon as `L₀ < 2 m ‖x‖`; hence no
  width-independent constant `L₀` satisfies it for all widths.

## Scope

These are **lower bounds only** (no matching upper bound is proved here).
They refute the *pointwise* instance, at `z = (a, 0)` with zero biases, of
the sup-norm Hessian hypothesis `hHess` of the conditional Taylor route in
`ChizatBachAnalytical.lean`
(`‖iteratedFDeriv ℝ 2 (fun θ' => fullNet σ b θ' x) z‖ ≤ L₀ / √m` for all
`z` on a segment): for `tanh` and zero biases, `hHess` cannot hold with a
width-independent `L₀` on any segment containing such a point.  Other
points and nonzero biases are not covered.  This obstructs that sup-norm
proof route.  They say nothing
about gradient-flow trajectories or about the `ParamL2` (Euclidean) Hessian
bounds, which are unaffected.
-/

namespace ProbabilityTheory

open BigOperators Real

variable {d m : ℕ}

/-- The unit sup-norm test direction `(fun _ => 1, fun _ => ‖x‖⁻¹ • x)`. -/
private noncomputable def hessTestDir (x : EuclideanSpace ℝ (Fin d)) : Param d m :=
  (fun _ => 1, fun _ => ‖x‖⁻¹ • x)

private theorem norm_hessTestDir_le (x : EuclideanSpace ℝ (Fin d)) (hx : x ≠ 0) :
    ‖(hessTestDir x : Param d m)‖ ≤ 1 := by
  have hx' : ‖x‖ ≠ 0 := norm_ne_zero_iff.mpr hx
  refine max_le ?_ ?_
  · refine (pi_norm_le_iff_of_nonneg zero_le_one).mpr fun _ => ?_
    simp [hessTestDir]
  · refine (pi_norm_le_iff_of_nonneg zero_le_one).mpr fun _ => ?_
    simp only [hessTestDir]
    rw [norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ hx']

/-- Value of the Hessian quadratic form at `(a, 0)` in the test direction. -/
private theorem hessian_testDir_eq
    (σ : ℝ → ℝ) (hσ : ContDiff ℝ 2 σ)
    (a : Fin m → ℝ) (x : EuclideanSpace ℝ (Fin d)) (hx : x ≠ 0) :
    iteratedFDeriv ℝ 2 (fun θ : Param d m => fullNet σ 0 θ x) (a, 0)
        ![hessTestDir x, hessTestDir x] =
      (1 / Real.sqrt (m : ℝ)) *
        ∑ j : Fin m, (2 * deriv σ 0 * ‖x‖
          + a j * deriv (deriv σ) 0 * ‖x‖ ^ 2) := by
  rw [fullNet_iteratedFDeriv_two_apply_closed_form σ hσ 0 (a, 0) x]
  have hx' : ‖x‖ ≠ 0 := norm_ne_zero_iff.mpr hx
  have hin : inner ℝ (‖x‖⁻¹ • x) x = ‖x‖ := by
    rw [real_inner_smul_left, real_inner_self_eq_norm_sq]
    field_simp
  unfold hessianClosedForm
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  simp only [hessTestDir, Pi.zero_apply, inner_zero_left, zero_add, hin]
  ring

/-- **Sup-norm Hessian lower bound, general activation.**

For a `C²` activation `σ` with `σ''(0) = 0`, any width `m ≥ 1`, any output
weights `a`, zero input weights, zero biases and any input `x ≠ 0`, the
operator norm (w.r.t. the sup norm on `Param d m`) of the second Fréchet
derivative of `θ ↦ fullNet σ 0 θ x` at `(a, 0)` is at least
`2 √m |σ'(0)| ‖x‖`.  Lower bound only. -/
theorem fullNet_supNorm_hessian_lower_bound
    (σ : ℝ → ℝ) (hσ : ContDiff ℝ 2 σ) (hσ''0 : deriv (deriv σ) 0 = 0)
    (hm : 0 < m) (a : Fin m → ℝ)
    (x : EuclideanSpace ℝ (Fin d)) (hx : x ≠ 0) :
    2 * Real.sqrt (m : ℝ) * |deriv σ 0| * ‖x‖ ≤
      ‖iteratedFDeriv ℝ 2 (fun θ : Param d m => fullNet σ 0 θ x) (a, 0)‖ := by
  set H := iteratedFDeriv ℝ 2 (fun θ : Param d m => fullNet σ 0 θ x) (a, 0)
  set v : Param d m := hessTestDir x
  have hv : ‖v‖ ≤ 1 := norm_hessTestDir_le x hx
  have hval : H ![v, v] = 2 * Real.sqrt (m : ℝ) * deriv σ 0 * ‖x‖ := by
    rw [hessian_testDir_eq σ hσ a x hx]
    simp only [hσ''0, mul_zero, zero_mul, add_zero, Finset.sum_const,
      Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    have hs : 0 < Real.sqrt (m : ℝ) := Real.sqrt_pos.mpr (by exact_mod_cast hm)
    have hsq : Real.sqrt (m : ℝ) * Real.sqrt (m : ℝ) = m :=
      Real.mul_self_sqrt (Nat.cast_nonneg m)
    field_simp
    linear_combination (-(deriv σ 0)) * hsq
  have hle : |H ![v, v]| ≤ ‖H‖ * ∏ i, ‖(![v, v] : Fin 2 → Param d m) i‖ :=
    H.le_opNorm _
  have hprod : ∏ i, ‖(![v, v] : Fin 2 → Param d m) i‖ ≤ 1 := by
    rw [Fin.prod_univ_two]
    simp only [Matrix.cons_val_zero, Matrix.cons_val_one]
    nlinarith [norm_nonneg v]
  have hH : 0 ≤ ‖H‖ := norm_nonneg _
  calc 2 * Real.sqrt (m : ℝ) * |deriv σ 0| * ‖x‖ = |H ![v, v]| := by
        rw [hval, abs_mul, abs_mul, abs_mul, abs_of_pos (by norm_num : (0:ℝ) < 2),
          abs_of_nonneg (Real.sqrt_nonneg _), abs_of_nonneg (norm_nonneg x)]
    _ ≤ ‖H‖ * ∏ i, ‖(![v, v] : Fin 2 → Param d m) i‖ := hle
    _ ≤ ‖H‖ * 1 := mul_le_mul_of_nonneg_left hprod hH
    _ = ‖H‖ := mul_one _

/-- **Sup-norm Hessian lower bound for `tanh`.**

For `σ = Real.tanh` (the activation of `NTKTanhInstance.lean`), width
`m ≥ 1`, any output weights `a`, zero input weights, zero biases and any
input `x ≠ 0`, the operator norm (w.r.t. the sup norm on `Param d m`) of the
second Fréchet derivative of `θ ↦ fullNet tanh 0 θ x` at `(a, 0)` is at
least `2 √m ‖x‖`.  This is a lower bound only; it obstructs the sup-norm
Taylor route (hypothesis `hHess` with a width-independent `L₀`) but says
nothing about gradient-flow trajectories. -/
theorem fullNet_tanh_supNorm_hessian_lower_bound
    (hm : 0 < m) (a : Fin m → ℝ)
    (x : EuclideanSpace ℝ (Fin d)) (hx : x ≠ 0) :
    2 * Real.sqrt (m : ℝ) * ‖x‖ ≤
      ‖iteratedFDeriv ℝ 2 (fun θ : Param d m => fullNet Real.tanh 0 θ x) (a, 0)‖ := by
  have h1 : deriv Real.tanh 0 = 1 := by
    rw [NTK.Tanh.deriv_tanh]; simp
  have h2 : deriv (deriv Real.tanh) 0 = 0 := by
    rw [(NTK.Tanh.hasDerivAt_deriv_tanh 0).deriv]; simp
  have h := fullNet_supNorm_hessian_lower_bound Real.tanh NTK.Tanh.contDiff_two_tanh
    h2 hm a x hx
  rwa [h1, abs_one, mul_one] at h

/-- **The sup-norm `hHess` hypothesis fails for `tanh` with width-independent `L₀`.**

For `σ = Real.tanh`, width `m ≥ 1`, any output weights `a`, zero input
weights, zero biases and any `x ≠ 0`: if `L₀ < 2 m ‖x‖` then
`‖iteratedFDeriv ℝ 2 (fun θ => fullNet tanh 0 θ x) (a, 0)‖ ≤ L₀ / √m` is
false.  Since `2 m ‖x‖ → ∞` with `m`, no width-independent `L₀` satisfies the
sup-norm Hessian hypothesis `hHess` of `ChizatBachAnalytical.lean` at
`(a, 0)` for all widths.  Says nothing about gradient-flow trajectories. -/
theorem not_hHess_tanh_supNorm
    (hm : 0 < m) (a : Fin m → ℝ)
    (x : EuclideanSpace ℝ (Fin d)) (hx : x ≠ 0)
    {L₀ : ℝ} (hL₀ : L₀ < 2 * (m : ℝ) * ‖x‖) :
    ¬ (‖iteratedFDeriv ℝ 2 (fun θ : Param d m => fullNet Real.tanh 0 θ x) (a, 0)‖
        ≤ L₀ / Real.sqrt (m : ℝ)) := by
  intro hH
  have hlow := fullNet_tanh_supNorm_hessian_lower_bound hm a x hx
  have hs : 0 < Real.sqrt (m : ℝ) := Real.sqrt_pos.mpr (by exact_mod_cast hm)
  have hsq : Real.sqrt (m : ℝ) * Real.sqrt (m : ℝ) = m :=
    Real.mul_self_sqrt (Nat.cast_nonneg m)
  have h : 2 * Real.sqrt (m : ℝ) * ‖x‖ ≤ L₀ / Real.sqrt (m : ℝ) := hlow.trans hH
  rw [le_div_iff₀ hs] at h
  have heq : 2 * Real.sqrt (m : ℝ) * ‖x‖ * Real.sqrt (m : ℝ) = 2 * (m : ℝ) * ‖x‖ := by
    linear_combination 2 * ‖x‖ * hsq
  linarith

end ProbabilityTheory
