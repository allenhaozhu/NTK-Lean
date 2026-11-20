# NTK-Lean: Verifying and Strengthening Neural Tangent Kernel Theory in Lean 4

> **Accepted to KDD 2027** (ACM SIGKDD Conference on Knowledge Discovery and
> Data Mining, Research Track).
>
> Paper: *Verifying and Strengthening Neural Tangent Kernel Theory*.
> Hao Zhu (CSIRO Technology). arXiv: **TODO (link to be added)**.
> Code: <https://github.com/allenhaozhu/NTK-Lean>

This repository is the Lean 4 artifact of the paper. It is a standalone
library whose only external dependency is
[Mathlib](https://github.com/leanprover-community/mathlib4).

Notation follows the paper: `m` training inputs, hidden width `p`. In Lean
the number of inputs is `n` and the width is `k + k`, i.e. `p = 2k` paired
neurons.

## Overview

The paper machine-checks the finite-width neural-tangent-kernel (NTK)
lazy-training argument for a two-layer network and reports what the
formalisation exposed:

1. **End-to-end convergence theorem (Lean).** For a two-layer network with
   `1/√p` scaling, squared loss, frozen biases and the paired `±1`
   initialisation, gradient flow exists, is unique and drives the training
   residual to zero exponentially fast with probability at least `1 − δ`,
   assuming only the data non-degeneracy condition `λ₀ > 0` and explicit
   width conditions. For `tanh`, `λ₀ > 0` is itself proved whenever the
   inputs are distinct and the weight–bias law has full support. Initial coercivity (matrix Bernstein), kernel drift,
   the movement bootstrap, the residual ODE and existence/uniqueness of the
   flow are proved, not assumed. The theorem is instantiated in Lean for
   `σ = tanh`.
2. **Row-covariance variance proxy (Lean inequality; numerical
   calibration).** The matrix Bernstein carrier is parametric in the
   variance proxy. Replacing the standard proxy `R²N` (with `N = k = p/2` independent
   summands in this application) by the row covariance
   `‖Σⱼ E Xⱼ²‖` is classical (Tropp 2015, §6.1) and is not claimed as new
   mathematics; the Lean development makes the proxy an explicit argument,
   which exposed a 36–121× slack (medians 45× at `(m, d) = (16, 8)` and
   103× at `(32, 16)`) in the estimated concentration-step width
   certificate on the paper's numerical instances.
   The ratios are **numerics**, not Lean theorems.
3. **Parameter-norm observation (in Lean).** For fixed `x ≠ 0` and output
   weights bounded independently of `p`, the sup-norm operator norm of the
   network's Hessian is `Θ(√p)` at every point whose pre-activations are
   bounded independently of `p`, so the sup-norm Taylor *proof route*
   cannot give the `O(1/√p)` linearisation rate; an `L²` parameter geometry
   does (the `L²` bound is formalised as a *conditional* lemma, see below).
   Both bounds are machine-checked for `tanh`, for any frozen biases, and
   the lower bound also holds with high probability at the random paired
   initialisation θ₀ (the start of every Taylor segment).

## What is verified

### End-to-end lazy-training theorem

`ProbabilityTheory.fullNet_gradient_flow_lazy_training_whp_exists_uniform`
(`NTK/MathlibExt/Probability/NTKLazyTrainingWhpExists.lean`), and its
`tanh` instance
`ProbabilityTheory.fullNet_gradient_flow_lazy_training_whp_exists_uniform_tanh`
(`NTK/MathlibExt/Probability/NTKTanhInstance.lean`).

Setting and hypotheses (all explicit in the Lean statement):

- two-layer network `f(x) = (1/√p) Σⱼ aⱼ σ(⟨wⱼ, x⟩ + bⱼ)`, unnormalised
  squared loss `½ Σᵢ (f(xᵢ) − yᵢ)²`, gradient flow on the input and output
  weights, **biases frozen**;
- **paired ±1 initialisation**: `k` neurons `(wⱼ, bⱼ)` are sampled iid from
  an arbitrary probability law `ν`, duplicated, and given output weights
  `+1` / `−1`, so that `f(θ₀) ≡ 0` and `r(0) = −y`;
- activation `σ` **bounded and differentiable, with `σ′` bounded and
  Lipschitz**; inputs bounded, `‖xᵢ‖ ≤ X`. For `σ = tanh` these are proved
  in `NTKTanhInstance.lean` (`|tanh| ≤ 1`, `tanh′ = 1 − tanh²`,
  `|tanh′| ≤ 1`, `tanh′` is 1-Lipschitz; also `tanh ∈ C²`, `|tanh″| ≤ 1` for
  the `L²` lemma);
- **data assumption**: `λ_min(population NTK under ν) ≥ λ₀ > 0`
  (hypothesis `hpop`), the standard non-degeneracy assumption. For `tanh`
  it is proved (`populationFullNTK_tanh_posDef`,
  `exists_lam0_populationFullNTK_tanh`; Gaussian instance
  `exists_lam0_populationFullNTK_tanh_stdGaussian` for
  `N(0, I_d) ⊗ N(0, 1)`) whenever the inputs are distinct and `ν` has full
  support, and `fullNet_gradient_flow_lazy_training_whp_exists_uniform_tanh_of_injective`
  is the `tanh` end-to-end theorem with `hpop` discharged. This gives the
  existence of `λ₀`, not its value. In general it is not
  automatic: for an arbitrary `ν` it can fail (e.g. for `ν` a point mass at
  `w = 0, b = 0` and `σ = tanh`, `tanh 0 = 0` and `tanh′ 0 = 1` give the
  input Gram matrix `⟨x_a, x_b⟩` as population NTK, which is singular
  whenever `m > d`). Known sufficient conditions are Gaussian weights
  `w ~ N(0, I_d)` with zero bias and pairwise non-parallel inputs, for ReLU (Du et al.,
  ICLR 2019, Thm. 3.1) and for analytic non-polynomial activations such as
  tanh (Du et al., ICML 2019); these concern the `σ′σ′⟨x, x′⟩` block, which
  the full population NTK dominates. `hpop` remains an assumption of the
  general theorem and of the original `tanh` instance; it is discharged by
  `…_tanh_of_injective` for distinct inputs and a full-support `ν` (see above);
- **explicit width conditions**: two matrix-Bernstein width bounds
  (`ntkBernsteinWidth … ≤ k`) and two movement/drift conditions
  (`gfMovementBound … < 1`, `n · gfDriftConst · gfMovementBound < λ₀/4`),
  all closed-form expressions in the Lean source. The drift condition is of
  order `p ≳ C m³ ‖y‖² / λ₀⁴` (`∼ m⁴/λ₀⁴` for `‖y‖² ∼ m`), the same
  polynomial lazy-training regime as Du et al.; it is far beyond practical
  widths (see "Concrete widths" below).

Conclusion: there is a **measurable event `G` of probability ≥ 1 − δ**
(under `ν^⊗k`) such that for every `ω ∈ G` and **every horizon `T`**:

1. a gradient-flow trajectory on `[0, T]` from the initialisation exists;
2. it is unique on `[0, T]` (among trajectories with the stated
   right-derivative);
3. every such trajectory satisfies `‖r(t)‖² ≤ ‖y‖² · exp(−λ₀ t / 2)`
   for all `t ∈ [0, T]`.

Proved, not assumed:

- the flow field is exactly the negative gradient of the squared loss
  (`fderiv_sqLossFullNet_apply`), and the residual satisfies
  `r′ = −K(θ(t)) r` with `K` the NTK Gram matrix (`residualFullNet_ode_on_Icc`);
- kernel drift along the flow and the coercivity/movement bootstrap
  (first-exit argument), with no drift or feedback hypothesis
  (`fullNet_gradient_flow_lazy_training`);
- global existence and uniqueness of the flow (Picard–Lindelöf on a
  ball retract plus a trapping argument);
- initial coercivity w.h.p. via matrix Bernstein, including its
  measurability/integrability side conditions, and measurability of the
  good event.

**Earlier conditional interfaces.** `NTK.ntk_lazy_training_carrier_parametric`
(`NTKLazyTrainingEndToEnd.lean`) and
`ProbabilityTheory.fullNetwork_lazy_kernel_drift_parametric`
(`FullNTKLazyCarrier.lean`) take coercivity, drift, the residual ODE or the
movement bound (`hmove`) as hypotheses. They are kept as reusable parametric
interfaces and are superseded, for the concrete network, by the theorems
above; their docstrings say so.

### Matrix Bernstein and the row-covariance proxy

- `Matrix.bernstein_full`: matrix Bernstein inequality for sums of
  independent, centred, bounded Hermitian matrices, proved via the
  Lieb / Lieb–Tropp concavity chain.
- `Matrix.row_covariance_loewner_bound` and
  `ProbabilityTheory.ntk_matrix_bernstein_tightened`: a generic Bernstein
  bound whose variance proxy is `‖Σᵢ E XᵢXᵢᴴ‖` instead of `R²·N` (with `N = k = p/2` independent summands in this
  application).
- `ProbabilityTheory.fullNet_gradient_flow_lazy_training_whp_exists_uniform_rowcov`
  (`Probability/NTKLazyTrainingWhpExistsTightened.lean`, plus a `_tanh`
  instance): the end-to-end theorem with the two blockwise Bernstein width
  conditions replaced by one proxy condition on the full pair matrix `A`,
  `k ≥ log(4m/δ)(2v + 2Rt/3)/t²` at `t = λ₀/2`, for any
  `R ≥ sup‖A − EA‖` and `v > 0` with `v ≥ ‖E(A − EA)²‖`. Lean proves
  `v = ‖E A²‖` (the data-conditional proxy, when positive) and `R = m(M² + M′²X²)` (`2m` for `tanh`,
  `X = 1`) admissible, and re-derives the original theorem from it
  (`…_of_rowcov`). On the paper's numerical instances the drift condition still
  dominates the end-to-end width, so there this sharpens the concentration
  step only.

## What is NOT certified

- **κ ratios and width certificates are numerical estimates.** Lean
  certifies the tightened Bernstein *inequality* only. The numbers below
  come from `calibration/kappa_tanh.py` (fixed seeds; output in
  `calibration/kappa_tanh_output.txt`) for `σ = tanh`, `w ~ N(0, I_d)`,
  zero bias, inputs uniform on the sphere. Under the paired initialisation
  both copies of a pair have the same slice, so `K(θ₀) = (1/k) Σᵢ Aᵢ` with
  `k = p/2` *independent* pair matrices `Aᵢ`; `‖Aᵢ − EAᵢ‖ ≤ 2m`, standard
  proxy `4m²`, data-conditional proxy `‖Σ(X)‖ = ‖E_w[A² | X]‖` (Monte
  Carlo plug-in estimate, 10 draws of `X`). The Bernstein inversion gives
  `k*` independent pairs (two-sided constant `4m`, as in the Lean
  statement) and total width `p* = 2k*`. These are *estimated* certificate
  widths: a plug-in estimate of the proxy can underestimate it, so the
  script also reports a heuristic sensitivity margin `v₊ = v̂ + 3‖SE‖_F`
  (batch-means standard errors; no coverage level is claimed), at most
  1.4% / 3.1% above the estimate.
  - `(d, m) = (16, 32)`: `κ ∈ [110.6, 149.0]`, median 122.1; at `t = 0.3`,
    `δ = 0.01`: standard `p* ≈ 1,724,321` vs row-covariance
    `p* ∈ [14,244, 18,263]`, i.e. 94–121× smaller (median 103×; 93–118×
    with the heuristic margin);
  - `(d, m) = (8, 16)`: `κ ∈ [40.0, 63.8]`, median 52.1; standard
    `p* ≈ 400,108` vs `p* ∈ [7,499, 11,225]`, i.e. 36–53× smaller (median
    45×; 35–53× with the heuristic margin).
  The `Float` `#eval`s in `NTKConcentrationMatrixBernsteinTightened.lean`
  only re-evaluate the *population* closed form (inputs averaged; κ ≈ 268
  and ≈ 652), which is optimistic for tanh and is not the headline number.
  Earlier (rebuttal-stage) values 84/113 and 96×/67× were computed for
  clipped-ReLU; clipped-ReLU is no longer used.
- **Scope of the (formalised) `Θ(√p)` sup-norm Hessian bounds** — they
  certify a proof-route obstruction only. Upper bound
  (`fullNet_tanh_supNorm_hessian_upper_bound`: `‖D²f(θ)‖ ≤ √p(2‖x‖ + A‖x‖²)`
  at every `θ` with `|a_j| ≤ A`, any biases). Lower bound at every `θ`
  (`fullNet_supNorm_hessian_lower_bound_general`:
  `‖D²f(θ)‖ ≥ (‖x‖/√p) Σ_j |σ'(z_j)|`, `z_j = ⟨w_j, x⟩ + b_j`, any `C²` σ,
  any biases; for `tanh` with all `|z_j| ≤ R`,
  `fullNet_tanh_supNorm_hessian_lower_bound_of_preact` gives
  `≥ √p‖x‖(1 − tanh²R)`, and `not_hHess_tanh_supNorm_of_preact`: the
  pointwise `hHess` bound fails there whenever `L₀ < p‖x‖(1 − tanh²R)`).
  The `(a, 0)`, zero-bias versions give the sharper constant `2`. At
  random initialisation (the main theorem's model: `k = p/2` pairs
  `(w_i, b_i)` iid from any law `ν`), `tanhInitMean_pos` gives
  `μ = E tanh'(⟨w, x⟩ + b) > 0` and
  `fullNet_tanh_supNorm_hessian_lower_bound_init_whp` gives
  `‖D²f(θ₀)‖ ≥ √p‖x‖(μ − t)` except with probability `≤ exp(−2kt²)`
  (Hoeffding); `not_hHess_tanh_supNorm_init_whp`: `hHess` then fails at θ₀
  unless `L₀ ≥ p‖x‖(μ − t)`. Informative for `0 < t < μ`; e.g. with `x`, `ν`
  fixed and `t = μ/2`, `hHess` fails at θ₀ unless `L₀ ≥ p‖x‖μ/2`, with
  probability `≥ 1 − exp(−kμ²/2)`. Together the
  bounds obstruct the sup-norm Taylor *proof route*, and the remainder
  bound it yields is only `O(√p)`. The remainder can be that large:
  `fullNet_tanh_supNorm_taylor_remainder_eq` shows that at `(a, 0)` with
  `Σ a_j = 0`, zero biases, the unit sup-norm step `(1, x/‖x‖)` has
  first-order remainder exactly `√p tanh‖x‖`
  (`not_fullNet_tanh_supNorm_taylor_remainder_le`: no `C/√p` bound with
  `C < p tanh‖x‖`). That step moves every coordinate by `O(1)`; none of this
  shows that linearisation fails along gradient-flow trajectories.
- **The `L²` linearisation bound is conditional.**
  `NTK.MathlibExt.Probability.chizat_bach_analytical_L2_general`
  (`Calculus/FullNetworkSecondFrechet.lean`) proves
  `|f(θ(T)) − f(θ₀) − Df(θ₀)(θ(T) − θ₀)| ≤ (L₀/(2√m)) (2√Kmax r₀/ρ)²`
  for any `C²` activation with bounded `σ′`, `σ″`, but for an *abstract*
  `L²` flow `θ′ = −G`: the residual decay at rate `ρ`, the gradient bound
  `‖G‖ ≤ √Kmax ‖r‖` and an output-weight bound along `[θ₀, θ(T)]` are
  hypotheses, not derived from the end-to-end theorem. The older names
  `chizat_bach_analytical_softplus_L2_unconditional` /
  `chizat_bach_energy_movement_L2_bounded` are the special case `ρ = Kmax`
  (which for an NTK flow requires `λ_max/λ_min ≲ 2`); "unconditional" in
  those names refers only to the Hessian bound being proved.
- `λ₀ > 0` is proved only for `tanh` with a full-support weight–bias law,
  and only as existence: the explicit widths still depend on an unknown
  `λ₀`, and the zero-bias setting of the numerical `λ₀` estimates is not
  covered (with zero bias, `tanh` odd and `tanh′` even make the population
  NTK singular for inputs `x` and `−x`).
- Non-smooth activations (ReLU, clipped-ReLU) are not covered by the
  formal chain.

Every theorem in the development is `sorry`-free against the pinned
Mathlib revision, and the flagship theorems' axiom sets are contained in
`{propext, Classical.choice, Quot.sound}` (checked by `VERIFY.sh`).

### Concrete widths of the end-to-end theorem (numerical)

`calibration/widths_tanh.py` evaluates the Lean width hypotheses for
`σ = tanh` (`M = M′ = Lip(σ′) = 1`, `X = 1`, `‖y‖ = √m`, `δ = 0.01`) at the
data-conditional `λ₀(X) = λ_min(E_w[A | X])` (tanh, zero bias:
`λ₀ ∈ [0.048, 0.066]` at `(d, m) = (8, 16)`, `[0.054, 0.086]` at
`(16, 32)`; quadrature estimates, not certificates). The drift condition dominates: `p ≳ 2.5·10¹⁵`–`5.4·10¹⁵` at
`m = 16` and `≳ 1.0·10¹⁶`–`5.5·10¹⁶` at `m = 32` (Bernstein conditions
`p ≳ 10⁸`–`10⁹`). These are the widths of the formal theorem and are
unrelated to the concentration-only certificate above.

## Claim → Lean theorem

All files are under `NTK/MathlibExt/`. The table and the full statements
can be regenerated from source with `python3 scripts/extract_signatures.py`
(Markdown) or `--latex-dir DIR` (one listing per declaration, used in the paper).

| Claim | File | Theorem |
|---|---|---|
| End-to-end: w.p. ≥ 1−δ, for all `T`, GF exists, is unique, `‖r(t)‖² ≤ ‖y‖² e^{−λ₀t/2}` | `Probability/NTKLazyTrainingWhpExists.lean` | `ProbabilityTheory.fullNet_gradient_flow_lazy_training_whp_exists_uniform` |
| Same, instantiated at `σ = tanh` | `Probability/NTKTanhInstance.lean` | `ProbabilityTheory.fullNet_gradient_flow_lazy_training_whp_exists_uniform_tanh` |
| tanh satisfies the activation hypotheses | `Probability/NTKTanhInstance.lean` | `NTK.Tanh.hasDerivAt_tanh`, `NTK.Tanh.lipschitzWith_deriv_tanh`, `NTK.Tanh.abs_iteratedDeriv_two_tanh_le_one` |
| Same, fixed horizon `T` | `Probability/NTKLazyTrainingWhpExists.lean` | `ProbabilityTheory.fullNet_gradient_flow_lazy_training_whp_exists` |
| Good event is measurable | `Probability/NTKLazyTrainingWhpExists.lean` | `ProbabilityTheory.measurableSet_setOf_antisymInit_coercive` |
| Existence of the GF on `[0, T]` | `Probability/NTKGradientFlowExistence.lean` | `ProbabilityTheory.exists_fullNet_gradient_flow` |
| Uniqueness of the GF on `[0, T]` | `Probability/NTKGradientFlowExistence.lean` | `ProbabilityTheory.fullNet_gradient_flow_unique` |
| Deterministic lazy training (bootstrap, drift, decay, movement) | `Probability/NTKGradientFlowBootstrap.lean` | `ProbabilityTheory.fullNet_gradient_flow_lazy_training` |
| Initial coercivity w.h.p. under paired init | `Probability/NTKInitCoercivityWhp.lean` | `ProbabilityTheory.fullTrainingKernel_antisymInit_coercive_whp` |
| Flow field = −∇L | `Probability/NTKGradientFlowResidual.lean` | `ProbabilityTheory.fderiv_sqLossFullNet_apply` |
| Residual ODE `r′ = −K(θ(t)) r` along the flow | `Probability/NTKGradientFlowResidual.lean` | `ProbabilityTheory.residualFullNet_ode_on_Icc` |
| Paired init gives `r(0) = −y`, `|aⱼ(0)| = 1` | `Probability/NTKAntisymmetricInit.lean` | `ProbabilityTheory.residualFullNet_antisymInit`, `ProbabilityTheory.abs_antisymInitParam_fst` |
| Bernstein side conditions (measurability, integrability) | `Probability/NTKBernsteinRegularity.lean` | `ProbabilityTheory.empiricalFullNTK_matrix_bernstein_real_of_continuous` |
| Lieb's concavity theorem (trace-exp form) | `MatrixAnalysis/LiebTroppConcave.lean` | `Matrix.lieb_tropp_concave` |
| Matrix Bernstein inequality | `MatrixAnalysis/MatrixBernsteinFinal.lean` | `Matrix.bernstein_full` |
| Row-covariance Loewner bridge | `MatrixAnalysis/RowCovarianceLoewner.lean` | `Matrix.row_covariance_loewner_bound` |
| Row-covariance Bernstein (generic) | `Probability/NTKConcentrationMatrixBernsteinTightened.lean` | `ProbabilityTheory.ntk_matrix_bernstein_tightened` |
| End-to-end theorem with the row-covariance proxy (and `tanh`); `‖E(A−EA)²‖ ≤ ‖E A²‖`; original theorem recovered | `Probability/NTKLazyTrainingWhpExistsTightened.lean` | `ProbabilityTheory.fullNet_gradient_flow_lazy_training_whp_exists_uniform_rowcov`, `…_rowcov_tanh`, `ProbabilityTheory.norm_fullNTKCentredSecondMoment_le_secondMoment`, `…_of_rowcov` |
| `λ₀ > 0` for `tanh` (distinct inputs, full-support `ν`, e.g. Gaussian); end-to-end `tanh` theorem without `hpop` | `Probability/NTKPopulationPosDefTanh.lean` | `ProbabilityTheory.populationFullNTK_tanh_posDef`, `ProbabilityTheory.exists_lam0_populationFullNTK_tanh`, `ProbabilityTheory.exists_lam0_populationFullNTK_tanh_stdGaussian`, `ProbabilityTheory.fullNet_gradient_flow_lazy_training_whp_exists_uniform_tanh_of_injective` |
| `L²` linearisation bound, separate `ρ`, `Kmax` (conditional) | `Calculus/FullNetworkSecondFrechet.lean` | `NTK.MathlibExt.Probability.chizat_bach_analytical_L2_general` |
| `L²` movement bound (conditional) | `Probability/ChizatBachEnergyMovementL2.lean` | `NTK.MathlibExt.Probability.chizat_bach_energy_movement_L2_bounded_general` |
| Sup-norm Hessian `≤ √p(2‖x‖ + A‖x‖²)` at every `θ` with `|a_j| ≤ A`, and `≥ √p‖x‖(1 − tanh²R)` at every `θ` with pre-activations `|z_j| ≤ R` (any biases), `tanh`; pointwise `hHess` bound fails there when `L₀ < p‖x‖(1 − tanh²R)` | `Calculus/FullNetworkSupNormHessianLowerBound.lean` | `ProbabilityTheory.fullNet_tanh_supNorm_hessian_upper_bound`, `ProbabilityTheory.fullNet_tanh_supNorm_hessian_lower_bound`, `ProbabilityTheory.fullNet_supNorm_hessian_lower_bound_general`, `ProbabilityTheory.fullNet_tanh_supNorm_hessian_lower_bound_of_preact`, `ProbabilityTheory.not_hHess_tanh_supNorm_of_preact`, `ProbabilityTheory.fullNet_tanh_supNorm_hessian_theta`, `ProbabilityTheory.not_hHess_tanh_supNorm` |
| W.h.p. at random init θ₀ (`tanh`, paired init, any law `ν`): `‖D²f(θ₀)‖ ≥ √p‖x‖(μ − t)`, `μ > 0`; `hHess` fails at θ₀ | `Probability/NTKSupNormHessianInitWhp.lean` | `ProbabilityTheory.tanhInitMean_pos`, `ProbabilityTheory.fullNet_tanh_supNorm_hessian_lower_bound_init_whp`, `ProbabilityTheory.not_hHess_tanh_supNorm_init_whp` |
| Sup-norm Taylor remainder `= √p tanh‖x‖` on an explicit unit step (`tanh`, `(a, 0)`, `Σ a_j = 0`, zero biases) | `Calculus/FullNetworkSupNormTaylorRemainder.lean` | `ProbabilityTheory.fullNet_tanh_supNorm_taylor_remainder_eq`, `ProbabilityTheory.not_fullNet_tanh_supNorm_taylor_remainder_le` |
| Earlier conditional carrier (superseded) | `Probability/NTKLazyTrainingEndToEnd.lean` | `NTK.ntk_lazy_training_carrier_parametric` |
| Earlier conditional drift interface, `hmove` assumed (superseded) | `Probability/FullNTKLazyCarrier.lean` | `ProbabilityTheory.fullNetwork_lazy_kernel_drift_parametric` |
| κ, population closed form (numerics only, `Float`) | `Probability/NTKConcentrationMatrixBernsteinTightened.lean` | `kappa`, `lamEA2`, `bernsteinWidthFloat` (`#eval`) |

## Build

```bash
lake exe cache get      # download Mathlib olean cache (optional but faster)
lake build
```

Toolchain: `leanprover/lean4:v4.27.0-rc1`.
Mathlib pin: commit `80732f7660133e80dc57657649e7e09584749454`.
The default `lake build` target builds every module under `NTK/`; the
umbrella file `NTK.lean` imports the flagship modules.

## Verify

```bash
./VERIFY.sh
```

This performs four checks:

1. **`sorry`/`admit` scan** over every `.lean` file under `NTK/`, plus a
   `lake build` whose log must contain no `declaration uses 'sorry'`.
2. **Axiom audit.** Runs `#print axioms` on the flagship theorems
   (end-to-end theorem and its tanh instance, its proved ingredients,
   Bernstein, the conditional `L²` lemmas and the superseded interfaces).
   Each axiom set must be a subset of `{propext, Classical.choice,
   Quot.sound}`; Lean's line-wrapped axiom lists are joined before
   parsing, and a self-test checks that a wrapped list containing
   `sorryAx` is rejected.
3. **Numerical calibration (not a proof).** Evaluates the `Float`
   population closed form for tanh and checks it prints `268.3667…` and
   `651.9120…`.
4. **Signature extraction.** `scripts/extract_signatures.py --check`
   locates every flagship declaration in the source. If the paper source
   is available (default `../arxiv/main.tex`, override with
   `PAPER_TEX=/path/to/main.tex ./VERIFY.sh`), `--check-tex` checks that
   every Lean listing inlined in the paper is byte-identical to a freshly
   extracted one, and that the paper has no listing without an
   auto-generated header; otherwise this sub-check is skipped.

## Reproducing the numbers

```bash
python3 calibration/kappa_tanh.py    # κ, data-conditional Σ(X), λ₀(X), p*  (~1–2 min)
python3 calibration/widths_tanh.py   # concrete widths of the end-to-end theorem
```

Both scripts use fixed seeds and need only `numpy` and `scipy`.

## Repository layout

```
NTK/
├── Foundations/          concentration substrate (Hoeffding, McDiarmid, RKHS)
├── MathlibExt/
│   ├── MatrixAnalysis/   Lieb / Lieb–Tropp / matrix Bernstein
│   ├── Probability/      NTK concentration, gradient-flow lazy training, tanh instance
│   ├── Calculus/         gradient flow, Hessian bounds, L² lift
│   ├── Analysis/         parameter-norm wrappers, standard normal CDF
│   └── Topology/         auxiliary density results
├── Preliminaries/        concentration API re-export
├── Kernels/              representer theorem
├── Probabilistic/        PAC-Bayes core
└── SupervisedLearning/   ERM/risk substrate
calibration/              numerical scripts (κ, widths) and their outputs
scripts/                  signature extraction for the paper listings
```

## Citation

```bibtex
@inproceedings{zhu2027verifying,
  title     = {Verifying and Strengthening Neural Tangent Kernel Theory},
  author    = {Zhu, Hao},
  booktitle = {Proceedings of the ACM SIGKDD Conference on Knowledge Discovery
               and Data Mining (KDD '27)},
  year      = {2027}
}
```

## License

Apache License 2.0 (see [`LICENSE`](./LICENSE)), the same licence as
Mathlib. Portions of `NTK/Foundations/` derive from the upstream
Rademacher-complexity library `lean-rademacher` (Tsukamoto, Kasaura,
Onda, Sonoda, Mizuno; Apache 2.0); where present, their original
copyright notices are retained in the file headers.
