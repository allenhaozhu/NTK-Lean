/-
Copyright (c) 2026 Hao Zhu. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Hao Zhu
-/
import NTK.MathlibExt.Calculus.FullNetworkSecondFrechet
import NTK.MathlibExt.Probability.NTKTanhInstance

/-!
# Sup-norm Hessian of `fullNet`: matching `Θ(√m)` lower and upper bounds

`Param d m` carries the product / Pi (i.e. **sup**) norm.  In that norm the
operator norm of the second Fréchet derivative of the two-layer network
`θ ↦ fullNet σ b θ x` is **not** `O(1/√m)`: at `θ = (a, 0)` (arbitrary output
weights, zero input weights), `b = 0`, `x ≠ 0` and the unit sup-norm direction
`v = (fun _ => 1, fun _ => ‖x‖⁻¹ • x)`, the closed form of the Hessian gives

  `D²f(θ)[v, v] = (1/√m) · (2 m σ'(0) ‖x‖ + σ''(0) ‖x‖² Σ_j a_j)`,

so whenever `σ''(0) = 0` (e.g. `σ = tanh`) the operator norm is at least
`2 √m |σ'(0)| ‖x‖`, which grows with the width when `σ'(0) ≠ 0`.

## Main results

* `fullNet_supNorm_hessian_lower_bound` (general `C²`, `σ''(0) = 0`) and
  `fullNet_tanh_supNorm_hessian_lower_bound` (`tanh`): `2 √m ‖x‖ ≤ ‖D²f(a, 0)‖`
  (with an extra factor `|σ'(0)|` in the general case).
* `not_hHess_tanh_supNorm` — for `tanh`, `‖D²f(a, 0)‖ ≤ L₀ / √m` fails once
  `L₀ < 2 m ‖x‖`: no width-independent `L₀` works for all widths.
* `fullNet_supNorm_hessian_upper_bound` (`|σ'| ≤ Cp`, `|σ''| ≤ Cpp`) and
  `fullNet_tanh_supNorm_hessian_upper_bound`: at any `θ` with `|θ.1 j| ≤ A`,
  `‖D²f(θ)‖ ≤ √m (2 Cp ‖x‖ + A Cpp ‖x‖²)`; `fullNet_tanh_supNorm_hessian_theta`
  combines both at `(a, 0)`: the sup-norm Hessian there is `Θ(√m)`.
* `fullNet_supNorm_hessian_lower_bound_general` — at **every** `θ`, any `b`,
  `x ≠ 0`, any `C²` σ: `‖D²f(θ)‖ ≥ (‖x‖/√m) Σ_j |σ'(⟨w_j, x⟩ + b_j)|`
  (mixed directions `(1, 0)` and `(0, ±x/‖x‖)`).
* `fullNet_tanh_supNorm_hessian_lower_bound_of_preact` /
  `not_hHess_tanh_supNorm_of_preact` — for `tanh`, if every pre-activation
  satisfies `|⟨w_j, x⟩ + b_j| ≤ R` then `‖D²f(θ)‖ ≥ √m ‖x‖ (1 − tanh² R)`, so
  `‖D²f(θ)‖ ≤ L₀ / √m` fails once `L₀ < m ‖x‖ (1 − tanh² R)`.

## Scope

The lower bounds refute the *pointwise* instance, at `z = (a, 0)` with zero
biases, of the sup-norm hypothesis `hHess` of the conditional Taylor route in
`ChizatBachAnalytical.lean` (`‖D²f(z)‖ ≤ L₀ / √m` for all `z` on a segment):
for `tanh`, `hHess` cannot hold with a width-independent `L₀` on any segment
containing such a point.  The `_of_preact` results extend this to every
point (any biases) whose pre-activations are bounded by a width-independent
`R`; that bound is a hypothesis, not derived for random initialisation or
along trajectories.  The upper bound holds at every `θ`, `b`, `x`; with the
lower bound it pins the sup-norm order at `(a, 0)` to `√m`.  These results
say nothing about gradient-flow trajectories or about the `ParamL2`
(Euclidean) Hessian bounds, which are unaffected.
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

/-! ### Matching upper bound -/

/-- **Sup-norm Hessian upper bound, general activation.**

For a `C²` activation with `|σ'| ≤ Cp` and `|σ''| ≤ Cpp` everywhere, any
biases `b`, any parameter `θ` whose output weights satisfy `|θ.1 j| ≤ A`
(with `0 ≤ A`) and any input `x`, the operator norm (w.r.t. the sup norm on
`Param d m`) of the second Fréchet derivative of `θ' ↦ fullNet σ b θ' x` at
`θ` is at most `√m · (2 Cp ‖x‖ + A Cpp ‖x‖²)`.  Pointwise in `θ`; says
nothing about gradient-flow trajectories. -/
theorem fullNet_supNorm_hessian_upper_bound
    (σ : ℝ → ℝ) (hσ : ContDiff ℝ 2 σ) {Cp Cpp : ℝ}
    (hσ' : ∀ z, |deriv σ z| ≤ Cp) (hσ'' : ∀ z, |deriv (deriv σ) z| ≤ Cpp)
    (b : Fin m → ℝ) (θ : Param d m) (x : EuclideanSpace ℝ (Fin d))
    {A : ℝ} (hA : ∀ j, |θ.1 j| ≤ A) (hA_nn : 0 ≤ A) :
    ‖iteratedFDeriv ℝ 2 (fun θ' : Param d m => fullNet σ b θ' x) θ‖ ≤
      Real.sqrt (m : ℝ) * (2 * Cp * ‖x‖ + A * Cpp * ‖x‖ ^ 2) := by
  have hCp : 0 ≤ Cp := (abs_nonneg _).trans (hσ' 0)
  have hCpp : 0 ≤ Cpp := (abs_nonneg _).trans (hσ'' 0)
  have hxn : 0 ≤ ‖x‖ := norm_nonneg x
  have hK : 0 ≤ 2 * Cp * ‖x‖ + A * Cpp * ‖x‖ ^ 2 := by positivity
  refine ContinuousMultilinearMap.opNorm_le_bound (by positivity) fun w => ?_
  have hw : w = ![w 0, w 1] := by
    ext i : 1
    fin_cases i <;> rfl
  set u := w 0
  set v := w 1
  rw [hw, Real.norm_eq_abs, fullNet_iteratedFDeriv_two_apply_closed_form σ hσ b θ x u v,
    Fin.prod_univ_two]
  simp only [Matrix.cons_val_zero, Matrix.cons_val_one]
  refine (hessianClosedForm_abs_le σ hCp hCpp hσ' hσ'' b θ x le_rfl hxn hA hA_nn u v).trans ?_
  unfold hessianPointwiseSum
  have hu1 : ∀ j, |u.1 j| ≤ ‖u‖ := fun j =>
    (Real.norm_eq_abs (u.1 j) ▸ norm_le_pi_norm u.1 j).trans (norm_fst_le u)
  have hv1 : ∀ j, |v.1 j| ≤ ‖v‖ := fun j =>
    (Real.norm_eq_abs (v.1 j) ▸ norm_le_pi_norm v.1 j).trans (norm_fst_le v)
  have hu2 : ∀ j, ‖u.2 j‖ ≤ ‖u‖ := fun j => (norm_le_pi_norm u.2 j).trans (norm_snd_le u)
  have hv2 : ∀ j, ‖v.2 j‖ ≤ ‖v‖ := fun j => (norm_le_pi_norm v.2 j).trans (norm_snd_le v)
  have hsum : ∑ j : Fin m,
      (Cp * ‖x‖ * (|u.1 j| * ‖v.2 j‖ + |v.1 j| * ‖u.2 j‖)
        + A * Cpp * ‖x‖ ^ 2 * ‖u.2 j‖ * ‖v.2 j‖) ≤
      ∑ _j : Fin m, (2 * Cp * ‖x‖ + A * Cpp * ‖x‖ ^ 2) * (‖u‖ * ‖v‖) := by
    refine Finset.sum_le_sum fun j _ => ?_
    have e1 : |u.1 j| * ‖v.2 j‖ ≤ ‖u‖ * ‖v‖ :=
      mul_le_mul (hu1 j) (hv2 j) (norm_nonneg _) (norm_nonneg _)
    have e2 : |v.1 j| * ‖u.2 j‖ ≤ ‖u‖ * ‖v‖ := by
      rw [mul_comm ‖u‖]; exact mul_le_mul (hv1 j) (hu2 j) (norm_nonneg _) (norm_nonneg _)
    have e3 : ‖u.2 j‖ * ‖v.2 j‖ ≤ ‖u‖ * ‖v‖ :=
      mul_le_mul (hu2 j) (hv2 j) (norm_nonneg _) (norm_nonneg _)
    have hc1 : 0 ≤ Cp * ‖x‖ := by positivity
    have hc2 : 0 ≤ A * Cpp * ‖x‖ ^ 2 := by positivity
    have := mul_le_mul_of_nonneg_left (add_le_add e1 e2) hc1
    have := mul_le_mul_of_nonneg_left e3 hc2
    nlinarith
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at hsum
  have hs : (1 / Real.sqrt (m : ℝ)) * (m : ℝ) = Real.sqrt (m : ℝ) := by
    rcases Nat.eq_zero_or_pos m with h | h
    · subst h; simp
    · have hs : 0 < Real.sqrt (m : ℝ) := Real.sqrt_pos.mpr (by exact_mod_cast h)
      field_simp
      exact (Real.sq_sqrt (Nat.cast_nonneg m)).symm
  calc (1 / Real.sqrt (m : ℝ)) * ∑ j : Fin m,
        (Cp * ‖x‖ * (|u.1 j| * ‖v.2 j‖ + |v.1 j| * ‖u.2 j‖)
          + A * Cpp * ‖x‖ ^ 2 * ‖u.2 j‖ * ‖v.2 j‖)
      ≤ (1 / Real.sqrt (m : ℝ)) *
          ((m : ℝ) * ((2 * Cp * ‖x‖ + A * Cpp * ‖x‖ ^ 2) * (‖u‖ * ‖v‖))) :=
        mul_le_mul_of_nonneg_left hsum (by positivity)
    _ = ((1 / Real.sqrt (m : ℝ)) * (m : ℝ)) *
          (2 * Cp * ‖x‖ + A * Cpp * ‖x‖ ^ 2) * (‖u‖ * ‖v‖) := by ring
    _ = Real.sqrt (m : ℝ) * (2 * Cp * ‖x‖ + A * Cpp * ‖x‖ ^ 2) * (‖u‖ * ‖v‖) := by
        rw [hs]

/-- **Sup-norm Hessian upper bound for `tanh`.**

For `σ = Real.tanh`, any biases `b`, any parameter `θ` with `|θ.1 j| ≤ A`
(`0 ≤ A`) and any input `x`:
`‖D²f(θ)‖ ≤ √m · (2 ‖x‖ + A ‖x‖²)` in the sup norm on `Param d m`.
Pointwise in `θ`; says nothing about gradient-flow trajectories. -/
theorem fullNet_tanh_supNorm_hessian_upper_bound
    (b : Fin m → ℝ) (θ : Param d m) (x : EuclideanSpace ℝ (Fin d))
    {A : ℝ} (hA : ∀ j, |θ.1 j| ≤ A) (hA_nn : 0 ≤ A) :
    ‖iteratedFDeriv ℝ 2 (fun θ' : Param d m => fullNet Real.tanh b θ' x) θ‖ ≤
      Real.sqrt (m : ℝ) * (2 * ‖x‖ + A * ‖x‖ ^ 2) := by
  have h := fullNet_supNorm_hessian_upper_bound Real.tanh NTK.Tanh.contDiff_two_tanh
    NTK.Tanh.abs_deriv_tanh_le_one NTK.Tanh.abs_deriv_deriv_tanh_le_one b θ x hA hA_nn
  simpa only [mul_one] using h

/-- **Sup-norm Hessian of `tanh` at `(a, 0)` is `Θ(√m)`.**

For `σ = Real.tanh`, width `m ≥ 1`, output weights `a` with `|a j| ≤ A`,
zero input weights, zero biases and any `x ≠ 0`:
`2 √m ‖x‖ ≤ ‖D²f(a, 0)‖ ≤ √m · (2 ‖x‖ + A ‖x‖²)` in the sup norm on
`Param d m`.  Pointwise at `(a, 0)`; says nothing about gradient-flow
trajectories. -/
theorem fullNet_tanh_supNorm_hessian_theta
    (hm : 0 < m) (a : Fin m → ℝ) {A : ℝ} (hA : ∀ j, |a j| ≤ A)
    (x : EuclideanSpace ℝ (Fin d)) (hx : x ≠ 0) :
    2 * Real.sqrt (m : ℝ) * ‖x‖ ≤
        ‖iteratedFDeriv ℝ 2 (fun θ : Param d m => fullNet Real.tanh 0 θ x) (a, 0)‖ ∧
      ‖iteratedFDeriv ℝ 2 (fun θ : Param d m => fullNet Real.tanh 0 θ x) (a, 0)‖ ≤
        Real.sqrt (m : ℝ) * (2 * ‖x‖ + A * ‖x‖ ^ 2) := by
  have hA_nn : 0 ≤ A := (abs_nonneg _).trans (hA ⟨0, hm⟩)
  exact ⟨fullNet_tanh_supNorm_hessian_lower_bound hm a x hx,
    fullNet_tanh_supNorm_hessian_upper_bound 0 (a, 0) x hA hA_nn⟩

/-! ### Lower bound at every point -/

/-- Sign of `σ'(z_j)`, as `±1`. -/
private noncomputable def hessSign (σ : ℝ → ℝ) (b : Fin m → ℝ) (θ : Param d m)
    (x : EuclideanSpace ℝ (Fin d)) (j : Fin m) : ℝ :=
  if 0 ≤ deriv σ (inner ℝ (θ.2 j) x + b j) then 1 else -1

private theorem hessSign_mul (σ : ℝ → ℝ) (b : Fin m → ℝ) (θ : Param d m)
    (x : EuclideanSpace ℝ (Fin d)) (j : Fin m) :
    hessSign σ b θ x j * deriv σ (inner ℝ (θ.2 j) x + b j) =
      |deriv σ (inner ℝ (θ.2 j) x + b j)| := by
  unfold hessSign
  split_ifs with h
  · rw [one_mul, abs_of_nonneg h]
  · rw [abs_of_neg (not_le.mp h)]; ring

private theorem abs_hessSign (σ : ℝ → ℝ) (b : Fin m → ℝ) (θ : Param d m)
    (x : EuclideanSpace ℝ (Fin d)) (j : Fin m) :
    |hessSign σ b θ x j| = 1 := by
  unfold hessSign; split_ifs <;> simp

/-- **Sup-norm Hessian lower bound at every point, general activation.**

For a `C²` activation `σ`, any biases `b`, any parameter `θ` and any input
`x ≠ 0`, with pre-activations `z_j = ⟪θ.2 j, x⟫ + b j`, the operator norm
(w.r.t. the sup norm on `Param d m`) of the second Fréchet derivative of
`θ' ↦ fullNet σ b θ' x` at `θ` is at least `(‖x‖ / √m) · Σ_j |σ'(z_j)|`.
Deterministic and pointwise in `θ`; says nothing about random initialization
or gradient-flow trajectories by itself. -/
theorem fullNet_supNorm_hessian_lower_bound_general
    (σ : ℝ → ℝ) (hσ : ContDiff ℝ 2 σ)
    (b : Fin m → ℝ) (θ : Param d m)
    (x : EuclideanSpace ℝ (Fin d)) (hx : x ≠ 0) :
    (‖x‖ / Real.sqrt (m : ℝ)) * ∑ j : Fin m, |deriv σ (inner ℝ (θ.2 j) x + b j)| ≤
      ‖iteratedFDeriv ℝ 2 (fun θ' : Param d m => fullNet σ b θ' x) θ‖ := by
  set H := iteratedFDeriv ℝ 2 (fun θ' : Param d m => fullNet σ b θ' x) θ
  have hx' : ‖x‖ ≠ 0 := norm_ne_zero_iff.mpr hx
  set u : Param d m := (fun _ => 1, 0)
  set v : Param d m := (0, fun j => hessSign σ b θ x j • (‖x‖⁻¹ • x))
  have hu : ‖u‖ ≤ 1 := by
    refine max_le ?_ ?_
    · refine (pi_norm_le_iff_of_nonneg zero_le_one).mpr fun _ => ?_
      simp [u]
    · simp [u]
  have hv : ‖v‖ ≤ 1 := by
    refine max_le ?_ ?_
    · simp [v]
    · refine (pi_norm_le_iff_of_nonneg zero_le_one).mpr fun j => ?_
      simp only [v]
      rw [norm_smul, norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ hx', mul_one,
        Real.norm_eq_abs, abs_hessSign]
  have hin : ∀ j, inner ℝ (hessSign σ b θ x j • (‖x‖⁻¹ • x)) x =
      hessSign σ b θ x j * ‖x‖ := by
    intro j
    rw [real_inner_smul_left, real_inner_smul_left, real_inner_self_eq_norm_sq]
    field_simp
  have hval : H ![u, v] =
      (‖x‖ / Real.sqrt (m : ℝ)) * ∑ j : Fin m, |deriv σ (inner ℝ (θ.2 j) x + b j)| := by
    rw [fullNet_iteratedFDeriv_two_apply_closed_form σ hσ b θ x u v]
    unfold hessianClosedForm
    rw [Finset.mul_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    simp only [u, v, Pi.zero_apply, inner_zero_left, hin]
    rw [← hessSign_mul σ b θ x j]
    ring
  have hle : |H ![u, v]| ≤ ‖H‖ * ∏ i, ‖(![u, v] : Fin 2 → Param d m) i‖ :=
    H.le_opNorm _
  have hprod : ∏ i, ‖(![u, v] : Fin 2 → Param d m) i‖ ≤ 1 := by
    rw [Fin.prod_univ_two]
    simp only [Matrix.cons_val_zero, Matrix.cons_val_one]
    nlinarith [norm_nonneg u, norm_nonneg v]
  have hH : 0 ≤ ‖H‖ := norm_nonneg _
  calc (‖x‖ / Real.sqrt (m : ℝ)) * ∑ j : Fin m, |deriv σ (inner ℝ (θ.2 j) x + b j)|
      = H ![u, v] := hval.symm
    _ ≤ |H ![u, v]| := le_abs_self _
    _ ≤ ‖H‖ * ∏ i, ‖(![u, v] : Fin 2 → Param d m) i‖ := hle
    _ ≤ ‖H‖ * 1 := mul_le_mul_of_nonneg_left hprod hH
    _ = ‖H‖ := mul_one _

/-- `tanh` is strictly increasing. -/
private theorem strictMono_tanh' : StrictMono Real.tanh :=
  strictMono_of_deriv_pos fun z => by
    rw [NTK.Tanh.deriv_tanh]
    have := NTK.Tanh.tanh_sq_lt_one z
    linarith

/-- `|z| ≤ R` implies `tanh² z ≤ tanh² R`. -/
private theorem tanh_sq_le_of_abs_le {z R : ℝ} (h : |z| ≤ R) :
    Real.tanh z ^ 2 ≤ Real.tanh R ^ 2 := by
  obtain ⟨h1, h2⟩ := abs_le.mp h
  have hup : Real.tanh z ≤ Real.tanh R := strictMono_tanh'.monotone h2
  have hlo : Real.tanh (-R) ≤ Real.tanh z := strictMono_tanh'.monotone h1
  rw [Real.tanh_neg] at hlo
  exact sq_le_sq' hlo hup

/-- **Sup-norm Hessian lower bound for `tanh` under bounded pre-activations.**

For `σ = Real.tanh`, width `m ≥ 1`, any biases `b`, any parameter `θ`, any
input `x ≠ 0` and any `R ≥ 0` such that every pre-activation satisfies
`|⟪θ.2 j, x⟫ + b j| ≤ R`: `√m ‖x‖ (1 - tanh² R) ≤ ‖D²f(θ)‖` in the sup norm on
`Param d m`.  Deterministic and pointwise in `θ`; the pre-activation bound is
a hypothesis, and the statement says nothing about random initialization or
gradient-flow trajectories by itself. -/
theorem fullNet_tanh_supNorm_hessian_lower_bound_of_preact
    (hm : 0 < m) (b : Fin m → ℝ) (θ : Param d m)
    (x : EuclideanSpace ℝ (Fin d)) (hx : x ≠ 0)
    {R : ℝ} (_hR : 0 ≤ R) (hpre : ∀ j, |inner ℝ (θ.2 j) x + b j| ≤ R) :
    Real.sqrt (m : ℝ) * ‖x‖ * (1 - Real.tanh R ^ 2) ≤
      ‖iteratedFDeriv ℝ 2 (fun θ' : Param d m => fullNet Real.tanh b θ' x) θ‖ := by
  have h := fullNet_supNorm_hessian_lower_bound_general Real.tanh
    NTK.Tanh.contDiff_two_tanh b θ x hx
  refine le_trans ?_ h
  have hterm : ∀ j : Fin m, 1 - Real.tanh R ^ 2 ≤
      |deriv Real.tanh (inner ℝ (θ.2 j) x + b j)| := by
    intro j
    rw [NTK.Tanh.deriv_tanh]
    have := tanh_sq_le_of_abs_le (hpre j)
    exact le_trans (by linarith) (le_abs_self _)
  have hsum : (m : ℝ) * (1 - Real.tanh R ^ 2) ≤
      ∑ j : Fin m, |deriv Real.tanh (inner ℝ (θ.2 j) x + b j)| := by
    have := Finset.sum_le_sum fun j (_ : j ∈ Finset.univ) => hterm j
    rwa [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at this
  have hs : 0 < Real.sqrt (m : ℝ) := Real.sqrt_pos.mpr (by exact_mod_cast hm)
  have hsq : Real.sqrt (m : ℝ) * Real.sqrt (m : ℝ) = m :=
    Real.mul_self_sqrt (Nat.cast_nonneg m)
  have hc : 0 ≤ ‖x‖ / Real.sqrt (m : ℝ) := by positivity
  calc Real.sqrt (m : ℝ) * ‖x‖ * (1 - Real.tanh R ^ 2)
      = (‖x‖ / Real.sqrt (m : ℝ)) * ((m : ℝ) * (1 - Real.tanh R ^ 2)) := by
        rw [div_mul_eq_mul_div, eq_div_iff hs.ne']
        linear_combination ‖x‖ * (1 - Real.tanh R ^ 2) * hsq
    _ ≤ _ := mul_le_mul_of_nonneg_left hsum hc

/-- **The sup-norm `hHess` bound fails for `tanh` under bounded pre-activations.**

Under the hypotheses of `fullNet_tanh_supNorm_hessian_lower_bound_of_preact`
(`m ≥ 1`, `x ≠ 0`, `R ≥ 0`, `|⟪θ.2 j, x⟫ + b j| ≤ R` for all `j`), if
`L₀ < m ‖x‖ (1 - tanh² R)` then `‖D²f(θ)‖ ≤ L₀ / √m` is false.  Deterministic
and pointwise in `θ`; the pre-activation bound is a hypothesis, and the
statement says nothing about random initialization or gradient-flow
trajectories by itself. -/
theorem not_hHess_tanh_supNorm_of_preact
    (hm : 0 < m) (b : Fin m → ℝ) (θ : Param d m)
    (x : EuclideanSpace ℝ (Fin d)) (hx : x ≠ 0)
    {R : ℝ} (hR : 0 ≤ R) (hpre : ∀ j, |inner ℝ (θ.2 j) x + b j| ≤ R)
    {L₀ : ℝ} (hL₀ : L₀ < (m : ℝ) * ‖x‖ * (1 - Real.tanh R ^ 2)) :
    ¬ (‖iteratedFDeriv ℝ 2 (fun θ' : Param d m => fullNet Real.tanh b θ' x) θ‖
        ≤ L₀ / Real.sqrt (m : ℝ)) := by
  intro hH
  have hlow := fullNet_tanh_supNorm_hessian_lower_bound_of_preact hm b θ x hx hR hpre
  have hs : 0 < Real.sqrt (m : ℝ) := Real.sqrt_pos.mpr (by exact_mod_cast hm)
  have hsq : Real.sqrt (m : ℝ) * Real.sqrt (m : ℝ) = m :=
    Real.mul_self_sqrt (Nat.cast_nonneg m)
  have h := hlow.trans hH
  rw [le_div_iff₀ hs] at h
  have heq : Real.sqrt (m : ℝ) * ‖x‖ * (1 - Real.tanh R ^ 2) * Real.sqrt (m : ℝ) =
      (m : ℝ) * ‖x‖ * (1 - Real.tanh R ^ 2) := by
    linear_combination ‖x‖ * (1 - Real.tanh R ^ 2) * hsq
  linarith

end ProbabilityTheory
