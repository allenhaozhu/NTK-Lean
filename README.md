# NTK-Lean: A Verified Neural-Tangent-Kernel Substrate in Lean 4

Companion artifact for an **anonymous KDD 2027 submission**
*Compositional Lazy-Training Substrate for Verified Neural Tangent Kernels*.
Authors are withheld per the double-blind review policy.

This repository is a **standalone Lean 4 library** whose only external
dependency is [Mathlib](https://github.com/leanprover-community/mathlib4).
Notation follows the paper: `m` training inputs, hidden width `p`
(in Lean the width is `k + k`, i.e. `p = 2k` paired neurons, and the
number of inputs is `n`).

## What is verified

### End-to-end lazy-training theorem

`ProbabilityTheory.fullNet_gradient_flow_lazy_training_whp_exists_uniform`
(`NTK/MathlibExt/Probability/NTKLazyTrainingWhpExists.lean`).

Setting and hypotheses (all explicit in the Lean statement):

- two-layer network with `1/√p` output scaling, unnormalised squared loss
  `½ Σᵢ (f(xᵢ) − yᵢ)²`, gradient flow on the input weights and output
  weights, **biases frozen**;
- **paired ±1 initialisation**: `k` neurons `(wⱼ, bⱼ)` are sampled iid from
  an arbitrary probability law `ν`, duplicated, and given output weights
  `+1` / `−1`, so that `f(θ₀) ≡ 0` and `r(0) = −y`;
- activation `σ` **bounded and differentiable, with `σ′` bounded and
  Lipschitz** (e.g. `tanh`, sigmoid); inputs bounded, `‖xᵢ‖ ≤ X`;
- **data assumption**: `λ_min(population NTK under ν) ≥ λ₀ > 0`
  (hypothesis `hpop`). This is not proved in Lean for any concrete `ν`;
- **explicit width conditions**: two matrix-Bernstein width bounds
  (`ntkBernsteinWidth … ≤ k`) and two movement/drift conditions
  (`gfMovementBound … < 1`, `n · gfDriftConst · gfMovementBound < λ₀/4`),
  all given by closed-form expressions in the Lean source.

Conclusion: there is a **measurable event `G` of probability ≥ 1 − δ**
(under `ν^⊗k`) such that for every `ω ∈ G` and **every horizon `T`**:

1. a gradient-flow trajectory on `[0, T]` from the initialisation exists;
2. it is unique on `[0, T]`;
3. every such trajectory satisfies `‖r(t)‖² ≤ ‖y‖² · exp(−λ₀ t / 2)`
   for all `t ∈ [0, T]`.

The intermediate steps are proved, not assumed:

- the flow field is exactly the negative gradient of the squared loss, and
  the residual satisfies `r′ = −K(θ(t)) r` with `K` the NTK Gram matrix of
  parameter gradients (residual ODE);
- kernel drift along the flow and the coercivity/movement bootstrap
  (first-exit argument), with no drift or feedback hypothesis;
- global existence and uniqueness of the flow (Picard–Lindelöf on a
  ball retract plus a trapping argument);
- initial coercivity w.h.p. via matrix Bernstein, including its
  measurability/integrability side conditions, and measurability of the
  good event.

### Matrix Bernstein and the row-covariance tightening

- `Matrix.bernstein_full`: matrix Bernstein inequality for sums of
  independent, centred, bounded Hermitian matrices, proved via the
  Lieb / Lieb–Tropp concavity chain.
- `Matrix.row_covariance_loewner_bound` and
  `ProbabilityTheory.ntk_matrix_bernstein_tightened`: a generic
  Bernstein bound whose variance proxy is the row covariance
  `‖Σᵢ E XᵢXᵢᴴ‖` instead of the crude `R²·p` proxy. This theorem is
  generic (any independent centred bounded Hermitian summands).
- The end-to-end theorem above currently uses the standard (untightened)
  width condition; the tightened bound is not yet composed into it.

### What is NOT certified

- **κ ratios (≈ 84 and ≈ 113).** These are numerical: `Float` `#eval`s of
  a closed-form exchangeability formula (`kappa`, `lamEA2` in
  `NTKConcentrationMatrixBernsteinTightened.lean`) whose input constants
  were computed by external quadrature for clipped-ReLU instances. They
  are not Lean theorems. Clipped-ReLU convergence is not machine-checked
  (the formal chain requires smooth `σ`).
- **The `Θ(√p)` sup-norm Hessian lower bound** is a paper calculation; it
  is not formalised here. It obstructs the sup-norm Taylor *proof route*
  only.
- **The `L²` Chizat–Bach linearisation bound**
  (`NTK.MathlibExt.Probability.chizat_bach_analytical_softplus_L2_unconditional`)
  is conditional: it requires `σ ∈ C²` with bounded `σ′`, `σ″`, a
  differentiable parameter trajectory `θ′ = −G` with
  `‖G(t)‖ ≤ √Kmax · ‖r(t)‖`, residual decay
  `‖r(t)‖ ≤ ‖r₀‖ e^{−Kmax t/2}`, bounded inputs, and a uniform bound on
  the output weights along the segment `[θ₀, θ(T)]`. The suffix
  `_unconditional` in the name refers only to the Hessian bound being
  discharged internally; these hypotheses are not derived from the
  end-to-end theorem.
- `λ₀ > 0` for a concrete initialisation law (e.g. Gaussian) is not
  proved.

Every theorem in the development is `sorry`-free against the pinned
Mathlib revision, and the flagship theorems' axiom sets are contained in
`{propext, Classical.choice, Quot.sound}` (checked by `VERIFY.sh`).

## Claim → Lean theorem

All files are under `NTK/MathlibExt/`.

| Claim | File | Theorem |
|---|---|---|
| End-to-end: w.p. ≥ 1−δ, for all `T`, GF exists, is unique, `‖r(t)‖² ≤ ‖y‖² e^{−λ₀t/2}` | `Probability/NTKLazyTrainingWhpExists.lean` | `ProbabilityTheory.fullNet_gradient_flow_lazy_training_whp_exists_uniform` |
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
| Matrix Bernstein inequality | `MatrixAnalysis/MatrixBernsteinFinal.lean` | `Matrix.bernstein_full` |
| Row-covariance Loewner bridge | `MatrixAnalysis/RowCovarianceLoewner.lean` | `Matrix.row_covariance_loewner_bound` |
| Row-covariance tightened Bernstein (generic) | `Probability/NTKConcentrationMatrixBernsteinTightened.lean` | `ProbabilityTheory.ntk_matrix_bernstein_tightened` |
| Earlier compositional carrier (assumes coercivity, drift, residual ODE) | `Probability/NTKLazyTrainingEndToEnd.lean` | `NTK.ntk_lazy_training_carrier_parametric` |
| `L²` Chizat–Bach `O(1/√p)` linearisation bound (conditional, see above) | `Calculus/FullNetworkSecondFrechet.lean` | `NTK.MathlibExt.Probability.chizat_bach_analytical_softplus_L2_unconditional` |
| `L²` energy movement bound | `Probability/ChizatBachEnergyMovementL2.lean` | `NTK.MathlibExt.Probability.chizat_bach_energy_movement_L2_bounded` |
| κ ≈ 84 / 113 (numerics only, `Float`) | `Probability/NTKConcentrationMatrixBernsteinTightened.lean` | `kappa`, `lamEA2` (`#eval`) |

## Repository layout

```
NTK/
├── Foundations/          concentration substrate (Hoeffding, McDiarmid, RKHS)
├── MathlibExt/
│   ├── MatrixAnalysis/   Lieb / Lieb–Tropp / matrix Bernstein
│   ├── Probability/      NTK concentration, gradient-flow lazy training
│   ├── Calculus/         gradient flow, Hessian bounds, L² lift
│   ├── Analysis/         parameter-norm wrappers, standard normal CDF
│   └── Topology/         auxiliary density results
├── Preliminaries/        concentration API re-export
├── Kernels/              representer theorem
├── Probabilistic/        PAC-Bayes core
└── SupervisedLearning/   ERM/risk substrate
```

The umbrella file `NTK.lean` imports the flagship modules; the default
`lake build` target builds every module under `NTK/`.

## Build

```bash
lake exe cache get      # download Mathlib olean cache (optional but faster)
lake build
```

Toolchain: `leanprover/lean4:v4.27.0-rc1`.
Mathlib pin: commit `80732f7660133e80dc57657649e7e09584749454`.

## Verify

```bash
./VERIFY.sh
```

This performs three checks:

1. **`sorry`/`admit` scan** over every `.lean` file under `NTK/`.
   Expected count: `0`.
2. **Axiom audit.** Runs `#print axioms` on the flagship theorems. Each
   axiom set must be a subset of `{propext, Classical.choice, Quot.sound}`.
3. **Numerical calibration (not a proof).** Evaluates the `Float`
   expressions `kappa`/`lamEA2` and checks they print `84.0843…` and
   `112.6958…`.

## License

MIT (see [`LICENSE`](./LICENSE)). Portions of `Foundations/` derive from
an upstream Rademacher-complexity library that carries its own
copyright; downstream contributions in this project are released under
the same terms. External URLs to third-party repositories have been
masked for double-blind review.
