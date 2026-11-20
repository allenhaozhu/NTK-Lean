/-
Copyright (c) 2026 Hao Zhu. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Hao Zhu
-/
import NTK.MathlibExt.Calculus.FullNetworkSupNormHessianLowerBound
import NTK.MathlibExt.Probability.FullNetworkFrechet

/-!
# Sup-norm first-order Taylor remainder of `fullNet`: an explicit `Θ(√m)` example

`Param d m` carries the product / Pi (i.e. **sup**) norm.  This file gives a
deterministic example, at a point with zero input weights and zero biases,
where the first-order Taylor remainder of `θ ↦ fullNet tanh 0 θ x` over a
step of sup norm `1` is exactly `√m · tanh ‖x‖`.  So it is the remainder
itself, not only the Hessian bound of `FullNetworkSupNormHessianLowerBound.lean`,
that is large in the sup-norm geometry.

Take `θ₀ = (a, 0)` with `Σ_j a j = 0`, `b = 0`, `x ≠ 0` and the step
`Δ = (fun _ => 1, fun _ => ‖x‖⁻¹ • x)` (with `‖Δ‖ ≤ 1`).  Then
`f(θ₀) = 0`, `Df(θ₀)[Δ] = (1/√m) Σ_j a_j ‖x‖ = 0`, and
`f(θ₀ + Δ) = (1/√m) Σ_j (a_j + 1) tanh ‖x‖ = √m tanh ‖x‖`.

## Main results

* `fullNet_tanh_supNorm_taylor_remainder_eq` — the remainder equals
  `√m · tanh ‖x‖`, with `‖Δ‖ ≤ 1`.
* `fullNet_tanh_supNorm_taylor_remainder_large` — there is a step with
  `‖Δ‖ ≤ 1` and `|remainder| ≥ √m · tanh ‖x‖`, where `tanh ‖x‖ > 0`.
* `not_fullNet_tanh_supNorm_taylor_remainder_le` — the `O(1/√m)` bound
  `|remainder| ≤ C / √m` for unit sup-norm movement fails once
  `C < m · tanh ‖x‖`.

## Scope

A matching `O(√m)` upper bound on the remainder over unit sup-norm steps
would follow from the Hessian upper bound
`fullNet_tanh_supNorm_hessian_upper_bound` in
`FullNetworkSupNormHessianLowerBound.lean` via the second-order Taylor
estimate; that combination is **not** proved here.  The example says nothing
about gradient-flow trajectories, which move by `O(1)` in `L²` (and by a small
amount per coordinate), nor about the `ParamL2` (Euclidean) geometry.
-/

namespace ProbabilityTheory

open BigOperators Real

variable {d m : ℕ}

/-- The unit sup-norm step `(fun _ => 1, fun _ => ‖x‖⁻¹ • x)`. -/
noncomputable def taylorTestStep (x : EuclideanSpace ℝ (Fin d)) : Param d m :=
  (fun _ => 1, fun _ => ‖x‖⁻¹ • x)

theorem norm_taylorTestStep_le (x : EuclideanSpace ℝ (Fin d)) (hx : x ≠ 0) :
    ‖(taylorTestStep x : Param d m)‖ ≤ 1 := by
  have hx' : ‖x‖ ≠ 0 := norm_ne_zero_iff.mpr hx
  refine max_le ?_ ?_
  · refine (pi_norm_le_iff_of_nonneg zero_le_one).mpr fun _ => ?_
    simp [taylorTestStep]
  · refine (pi_norm_le_iff_of_nonneg zero_le_one).mpr fun _ => ?_
    simp only [taylorTestStep]
    rw [norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ hx']

/-- `tanh` is strictly increasing. -/
private theorem strictMono_tanh'' : StrictMono Real.tanh :=
  strictMono_of_deriv_pos fun z => by
    rw [NTK.Tanh.deriv_tanh]
    have := NTK.Tanh.tanh_sq_lt_one z
    linarith

/-- `tanh ‖x‖ > 0` for `x ≠ 0`. -/
theorem tanh_norm_pos (x : EuclideanSpace ℝ (Fin d)) (hx : x ≠ 0) :
    0 < Real.tanh ‖x‖ := by
  have h := strictMono_tanh'' (norm_pos_iff.mpr hx)
  simpa [Real.tanh_zero] using h

/-- **Exact sup-norm Taylor remainder for `tanh` at `(a, 0)`.**

Deterministic example at a point with zero input weights and zero biases:
for output weights `a` with `Σ_j a j = 0`, any input `x ≠ 0` and the step
`Δ = (fun _ => 1, fun _ => ‖x‖⁻¹ • x)` (sup norm `≤ 1`), the first-order
Taylor remainder of `θ ↦ fullNet tanh 0 θ x` at `(a, 0)` is exactly
`√m · tanh ‖x‖`.  So over a unit sup-norm step the remainder is `Θ(√m)`.
(The upper bound `O(√m)` would follow from the Hessian upper bound in
`FullNetworkSupNormHessianLowerBound.lean`; it is not proved here.)  Says
nothing about gradient-flow trajectories, which move by `O(1)` in `L²`. -/
theorem fullNet_tanh_supNorm_taylor_remainder_eq
    (a : Fin m → ℝ) (ha : ∑ j, a j = 0)
    (x : EuclideanSpace ℝ (Fin d)) (hx : x ≠ 0) :
    ‖(taylorTestStep x : Param d m)‖ ≤ 1 ∧
      fullNet Real.tanh 0 ((a, 0) + taylorTestStep x) x
        - fullNet Real.tanh 0 (a, 0) x
        - fderiv ℝ (fun θ : Param d m => fullNet Real.tanh 0 θ x) (a, 0)
            (taylorTestStep x)
        = Real.sqrt (m : ℝ) * Real.tanh ‖x‖ := by
  refine ⟨norm_taylorTestStep_le x hx, ?_⟩
  have hx' : ‖x‖ ≠ 0 := norm_ne_zero_iff.mpr hx
  have hin : inner ℝ (‖x‖⁻¹ • x) x = ‖x‖ := by
    rw [real_inner_smul_left, real_inner_self_eq_norm_sq]
    field_simp
  have hin' : inner ℝ x (‖x‖⁻¹ • x) = ‖x‖ := by
    rw [real_inner_comm]; exact hin
  have h1 : deriv Real.tanh 0 = 1 := by
    rw [NTK.Tanh.deriv_tanh]; simp
  rw [fullNet_fderiv_eq Real.tanh NTK.Tanh.differentiable_tanh 0 (a, 0) x]
  unfold fullNet gradFullNet
  simp only [taylorTestStep, Prod.fst_add, Prod.snd_add, Pi.add_apply, Pi.zero_apply,
    zero_add, add_zero, inner_zero_left, Real.tanh_zero, mul_zero,
    Finset.sum_const_zero, sub_zero, h1, mul_one, real_inner_smul_left, hin', hin]
  have hsplit : ∑ j : Fin m, (a j + 1) * Real.tanh ‖x‖ =
      (∑ j, a j) * Real.tanh ‖x‖ + (m : ℝ) * Real.tanh ‖x‖ := by
    rw [← Finset.sum_mul, Finset.sum_add_distrib]
    simp; ring
  have hlin : ∑ j : Fin m, 1 / Real.sqrt (m : ℝ) * a j * ‖x‖ =
      1 / Real.sqrt (m : ℝ) * (∑ j, a j) * ‖x‖ := by
    rw [Finset.mul_sum, Finset.sum_mul]
  rw [hsplit, hlin, ha]
  rcases Nat.eq_zero_or_pos m with h | h
  · subst h; simp
  · have hs : 0 < Real.sqrt (m : ℝ) := Real.sqrt_pos.mpr (by exact_mod_cast h)
    have hsq : Real.sqrt (m : ℝ) * Real.sqrt (m : ℝ) = m :=
      Real.mul_self_sqrt (Nat.cast_nonneg m)
    field_simp
    linear_combination (-(Real.tanh ‖x‖)) * hsq

/-- **The sup-norm Taylor remainder for `tanh` is large over a unit step.**

Deterministic example at a point with zero input weights and zero biases:
for output weights `a` with `Σ_j a j = 0` and any input `x ≠ 0`, there is a
step `Δ` with `‖Δ‖ ≤ 1` (sup norm) whose first-order Taylor remainder at
`(a, 0)` has absolute value at least `√m · tanh ‖x‖`, and `tanh ‖x‖ > 0`.
So the remainder over unit sup-norm movement can be `Θ(√m)`.  Says nothing
about gradient-flow trajectories. -/
theorem fullNet_tanh_supNorm_taylor_remainder_large
    (a : Fin m → ℝ) (ha : ∑ j, a j = 0)
    (x : EuclideanSpace ℝ (Fin d)) (hx : x ≠ 0) :
    0 < Real.tanh ‖x‖ ∧
      ∃ Δ : Param d m, ‖Δ‖ ≤ 1 ∧
        Real.sqrt (m : ℝ) * Real.tanh ‖x‖ ≤
          |fullNet Real.tanh 0 ((a, 0) + Δ) x
            - fullNet Real.tanh 0 (a, 0) x
            - fderiv ℝ (fun θ : Param d m => fullNet Real.tanh 0 θ x) (a, 0) Δ| := by
  obtain ⟨hΔ, heq⟩ := fullNet_tanh_supNorm_taylor_remainder_eq a ha x hx
  refine ⟨tanh_norm_pos x hx, taylorTestStep x, hΔ, ?_⟩
  rw [heq]
  exact le_abs_self _

/-- **No `O(1/√m)` sup-norm Taylor remainder bound over unit steps for `tanh`.**

For width `m ≥ 1`, output weights `a` with `Σ_j a j = 0`, zero input
weights, zero biases and any `x ≠ 0`: if `C < m · tanh ‖x‖`, then it is
false that every step `Δ` with `‖Δ‖ ≤ 1` (sup norm) has first-order Taylor
remainder at `(a, 0)` bounded by `C / √m`.  Since `m · tanh ‖x‖ → ∞` with
`m`, no width-independent `C` works for all widths.  Says nothing about
gradient-flow trajectories, which move by `O(1)` in `L²`. -/
theorem not_fullNet_tanh_supNorm_taylor_remainder_le
    (hm : 0 < m) (a : Fin m → ℝ) (ha : ∑ j, a j = 0)
    (x : EuclideanSpace ℝ (Fin d)) (hx : x ≠ 0)
    {C : ℝ} (hC : C < (m : ℝ) * Real.tanh ‖x‖) :
    ¬ (∀ Δ : Param d m, ‖Δ‖ ≤ 1 →
        |fullNet Real.tanh 0 ((a, 0) + Δ) x
          - fullNet Real.tanh 0 (a, 0) x
          - fderiv ℝ (fun θ : Param d m => fullNet Real.tanh 0 θ x) (a, 0) Δ|
          ≤ C / Real.sqrt (m : ℝ)) := by
  intro hall
  obtain ⟨hΔ, heq⟩ := fullNet_tanh_supNorm_taylor_remainder_eq a ha x hx
  have h := hall _ hΔ
  rw [heq] at h
  have hs : 0 < Real.sqrt (m : ℝ) := Real.sqrt_pos.mpr (by exact_mod_cast hm)
  have hsq : Real.sqrt (m : ℝ) * Real.sqrt (m : ℝ) = m :=
    Real.mul_self_sqrt (Nat.cast_nonneg m)
  have h' : Real.sqrt (m : ℝ) * Real.tanh ‖x‖ ≤ C / Real.sqrt (m : ℝ) :=
    (le_abs_self _).trans h
  rw [le_div_iff₀ hs] at h'
  have : Real.sqrt (m : ℝ) * Real.tanh ‖x‖ * Real.sqrt (m : ℝ) =
      (m : ℝ) * Real.tanh ‖x‖ := by
    linear_combination Real.tanh ‖x‖ * hsq
  linarith

end ProbabilityTheory
