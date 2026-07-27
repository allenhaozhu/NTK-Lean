# NTK-Lean: A Verified Neural-Tangent-Kernel Substrate in Lean 4

Companion artifact for an **anonymous KDD 2027 submission**
*Compositional Lazy-Training Substrate for Verified Neural Tangent Kernels*.
Authors are withheld per the double-blind review policy.

This repository is a **standalone Lean 4 library** whose only external
dependency is [Mathlib](https://github.com/leanprover-community/mathlib4).
It packages the machine-checked NTK convergence pipeline, the
row-covariance Loewner tightening of the matrix-Bernstein carrier, and
the analytical `L²` Chizat–Bach linearisation substrate described in
the paper.

## What is verified

- The two-layer lazy-training exponential residual-decay theorem, stated
  as a **compositional carrier** whose hypotheses (initial coercivity,
  uniform kernel drift, residual ODE) are each discharged by a separate
  Lean module.
- A **row-covariance Loewner refinement** of the matrix-Bernstein
  variance certificate for the empirical NTK, yielding a
  $\kappa \approx 84\times$ and $112\times$ variance-proxy tightening on
  two clipped-ReLU instances used in the paper's calibration.
- The **norm-mismatch discovery** at the heart of the paper's §4.4:
  the standard Chizat–Bach $O(1/\sqrt{p})$ linearisation rate requires
  an $L^2$ parameter geometry, not the sup-norm geometry usually assumed
  informally. The sup-norm route is blocked by a sharp $\Theta(\sqrt{p})$
  Hessian lower bound; the $L^2$ analysis restores the rate
  unconditionally (theorem
  `chizat_bach_analytical_softplus_L2_unconditional`).
- Universal approximation for two-layer ReLU networks (Cybenko–Hornik),
  packaged as reusable substrate.

Every theorem on the verified path is zero-`sorry` against the pinned
Mathlib revision, with an axiom set contained in
`{propext, Classical.choice, Quot.sound}` — the three axioms Mathlib
itself ships. The axiom set is inspectable via `#print axioms` on any
of the flagship theorems.

## Repository layout

```
NTK/
├── Foundations/          concentration substrate (Hoeffding, McDiarmid, RKHS)
├── MathlibExt/
│   ├── MatrixAnalysis/   Lieb / Lieb–Tropp / matrix Bernstein carrier
│   ├── Probability/      NTK concentration + tightening + KRR arc + Chizat–Bach
│   ├── Calculus/         gradient flow, ODE, Hessian bounds, L² lift
│   ├── Analysis/         parameter-norm wrappers, standard normal CDF
│   └── Topology/         UAT (Cybenko–Hornik)
├── Preliminaries/        Bach §1 concentration API re-export
├── Kernels/              representer theorem (needed by KRR arc)
├── Probabilistic/        PAC-Bayes core (needed by NTK-to-KRR arc)
└── SupervisedLearning/   ERM/risk substrate
```

The umbrella file `NTK.lean` imports the paper's flagship theorems so
that `lake build` transitively builds the whole verified path.

## Build

```bash
lake update -R          # respect the pinned Mathlib commit
lake exe cache get      # download Mathlib olean cache (optional but faster)
lake build              # ~5–15 min with cache, 30–60 min from scratch
```

`lake build` exits `0` when the verified path compiles zero-`sorry`.

Toolchain: `leanprover/lean4:v4.27.0-rc1`.
Mathlib pin: commit `80732f7660133e80dc57657649e7e09584749454`.

## Verify

Run the audit script:

```bash
./VERIFY.sh
```

This performs three checks:

1. **`sorry`/`admit` scan.** Greps every `.lean` file under `NTK/` for
   the tactics `sorry` and `admit`. Expected count: `0`.
2. **Axiom audit.** Runs `#print axioms` on the paper's flagship
   theorems. Each axiom set must be a subset of
   `{propext, Classical.choice, Quot.sound}`.
3. **Calibration reproduction.** Runs the `#eval kappa` blocks and
   confirms the tightening ratios `84.0843` and `112.6958` claimed in
   the paper's calibration table.

## Paper ↔ Lean correspondence

Every numbered theorem, lemma, and headline quantity in the paper maps
to a public declaration below. The `Paper reference` column names the
section, theorem, or table where the quantity appears; the `File` column
is rooted at `NTK/`; the `Name` column is the exact identifier you can
`#check`, `#print`, or `#print axioms` on.

### §4.1 Core NTK pipeline (Table 1)

| Layer | File                                                                   | Primary declaration                                     | LoC |
|:-----:|------------------------------------------------------------------------|---------------------------------------------------------|:---:|
| 1     | `NTK/MathlibExt/MatrixAnalysis/MatrixBernsteinFinal.lean`              | `Matrix.bernstein_full`                                 | 129 |
| 2     | `NTK/MathlibExt/Probability/NTKConcentrationMatrixBernstein.lean`      | `ProbabilityTheory.empiricalNTK_matrix_bernstein`       | 736 |
| 2     | `NTK/MathlibExt/Probability/GradNTKConcentrationMatrixBernstein.lean`  | `ProbabilityTheory.empiricalGradNTK_matrix_bernstein`   | 512 |
| 2     | `NTK/MathlibExt/Probability/FullNTKConcentration.lean`                 | `ProbabilityTheory.empiricalFullNTK_matrix_bernstein_real` | 260 |
| 3     | `NTK/MathlibExt/Probability/ResidualODE.lean`                          | `residual_ode_from_gradient_flow`                       | 210 |
| 3     | `NTK/MathlibExt/Calculus/GradientFlow.lean`                            | (Fréchet + Picard–Lindelöf substrate)                   | 858 |
| 3     | `NTK/MathlibExt/Calculus/GradientFlowMovementBound.lean`               | `gradient_flow_net_movement_bound`                      | 212 |
| 4     | `NTK/MathlibExt/Probability/NTKCoercivityPreservation.lean`            | `coercivity_preserved_under_param_drift`                | 144 |
| 4     | `NTK/MathlibExt/Probability/NTKBootstrapRadius.lean`                   | `bootstrap_radius_uniform_movement`                     | 115 |
| 5     | `NTK/MathlibExt/Probability/RandomFeatureDynamics.lean`                | `rfFeature_apply`, `lazyNet_apply`                      | 398 |
| 5     | `NTK/MathlibExt/Probability/NTKLazyTrainingEndToEnd.lean`              | `NTK.ntk_lazy_training_carrier_parametric`              | 519 |

The composed carrier theorem (paper's `thm:e2e`) is
`NTK.ntk_lazy_training_carrier_parametric` in
`NTK/MathlibExt/Probability/NTKLazyTrainingEndToEnd.lean`.

### §3.2 Row-covariance tightening

| Paper reference                        | File                                                                       | Declaration                                       |
|----------------------------------------|----------------------------------------------------------------------------|---------------------------------------------------|
| `thm:bridge` (bridge lemma)            | `NTK/MathlibExt/MatrixAnalysis/RowCovarianceLoewner.lean`                  | `Matrix.row_covariance_loewner_bound`             |
| `thm:tightened` (tightened Bernstein)  | `NTK/MathlibExt/Probability/NTKConcentrationMatrixBernsteinTightened.lean` | `ProbabilityTheory.ntk_matrix_bernstein_tightened` |

The two `Float`-valued calibration constants `84.0843` (for
`p=32, d=8, m=16`) and `112.6958` (for `p=64, d=16, m=32`) are
reproducible with `lake env lean --run` on the same file — see
[`VERIFY.sh`](./VERIFY.sh) step 3.

### §4.4 Norm-mismatch discovery / NTK-to-KRR arc (Group E)

| Paper reference       | File                                                     | Declaration                          |
|-----------------------|----------------------------------------------------------|--------------------------------------|
| T6b (training-set)    | `NTK/MathlibExt/Probability/NTKTrainingSetBound.lean`    | `ntk_training_set_residual_bound`    |
| T6c-lin               | `NTK/MathlibExt/Probability/NTKLinearizedRKHS.lean`      | `linearised_model_finite_rkhs`       |
| T6c-nonlin (shell)    | `NTK/MathlibExt/Probability/NTKChizatBachShell.lean`     | `chizatBachBound_parametric_shell`   |

### §4.4 Analytical Chizat–Bach substrate (Family VI, 5 modules, 1,836 LoC)

| Paper reference                         | File                                                              | Declaration                              |
|-----------------------------------------|-------------------------------------------------------------------|------------------------------------------|
| Standard normal CDF from scratch        | `NTK/MathlibExt/Analysis/SpecialFunctions/StdGaussianCDF.lean`    | `sqrt_two_pi_pos`, `Φ`                   |
| Two-layer $C^2$-regularity              | `NTK/MathlibExt/Calculus/FullNetworkContDiff2Smooth.lean`         | `fullNet_contDiff_2_of_smooth`           |
| Width-independent movement bound        | `NTK/MathlibExt/Probability/NTKWidthIndependentMovement.lean`     | `width_independent_ntk_movement`         |
| Taylor–Hessian composition              | `NTK/MathlibExt/Probability/ChizatBachTaylorScale.lean`           | `chizat_bach_taylor_scale`               |
| Analytical payoff ($O(1/\sqrt p)$)      | `NTK/MathlibExt/Probability/ChizatBachAnalytical.lean`            | `chizatBachBound_ofAnalytical`           |

### §4.4 L² parameter-norm redesign substrate (Family VII, 7 modules, 3,569 LoC)

| Paper reference                         | File                                                                       | Declaration                                                                |
|-----------------------------------------|----------------------------------------------------------------------------|----------------------------------------------------------------------------|
| $L^2$ wrapper `ParamL2`                 | `NTK/MathlibExt/Analysis/ParamL2.lean`                                     | `ParamL2`                                                                  |
| $L^2$-lifted network                    | `NTK/MathlibExt/Calculus/FullNetworkL2.lean`                               | `fullNetL2`, `fullNetL2_apply`                                             |
| $L^2$ Cauchy–Schwarz + `hessianL2Const` | `NTK/MathlibExt/Calculus/FullNetworkHessianL2Bound.lean`                   | `hessianL2Const`                                                           |
| Closed-form Hessian bilinear expansion  | `NTK/MathlibExt/Calculus/FullNetworkHessianClosedForm.lean`                | `hessian_bilinear_expansion`                                               |
| Softplus explicit Hessian               | `NTK/MathlibExt/Calculus/FullNetworkHessianSoftplusExplicit.lean`          | `softplus_hessian_explicit`                                                |
| $L^2$ energy movement bound             | `NTK/MathlibExt/Probability/ChizatBachEnergyMovementL2.lean`               | `chizat_bach_energy_movement_L2_bounded`                                   |
| Second Fréchet closure (unconditional)  | `NTK/MathlibExt/Calculus/FullNetworkSecondFrechet.lean`                    | `chizat_bach_analytical_softplus_L2_unconditional`                         |

The **norm-mismatch discovery** — that the standard sup-norm Chizat–Bach
route hits a sharp $\Theta(\sqrt p)$ Hessian lower bound, and that the
$L^2$ analysis restores the informal $O(1/\sqrt p)$ rate unconditionally
— is captured by the theorem
`chizat_bach_analytical_softplus_L2_unconditional` in
`NTK/MathlibExt/Calculus/FullNetworkSecondFrechet.lean`.

### Flagship theorems the audit script checks

`VERIFY.sh` runs `#print axioms` on the following. Each axiom set must
be a subset of `{propext, Classical.choice, Quot.sound}`:

1. `NTK.ntk_lazy_training_carrier_parametric`
   — composed carrier theorem of §4.1.
2. `ProbabilityTheory.ntk_matrix_bernstein_tightened`
   — tightened matrix-Bernstein carrier of §3.2.
3. `Matrix.row_covariance_loewner_bound`
   — row-covariance bridge lemma of §3.2.
4. `NTK.MathlibExt.Probability.chizatBachBound_ofAnalytical`
   — analytical Chizat–Bach payoff of §4.4 (Family VI).
5. `NTK.MathlibExt.Probability.chizat_bach_energy_movement_L2_bounded`
   — $L^2$ energy movement bound of §4.4 (Family VII).
6. `NTK.MathlibExt.Probability.chizat_bach_analytical_softplus_L2_unconditional`
   — norm-mismatch payoff of §4.4 (Family VII).

## Citation

If you use this artifact, please cite the paper:

```bibtex
@inproceedings{ntk-verified-kdd2027,
  title     = {Compositional Lazy-Training Substrate for Verified
               Neural Tangent Kernels},
  booktitle = {Proceedings of the 33rd ACM SIGKDD Conference on Knowledge
               Discovery and Data Mining (KDD '27)},
  year      = {2027},
  note      = {To appear.}
}
```

## License

MIT (see [`LICENSE`](./LICENSE)). Portions of `Foundations/` derive from
an upstream Rademacher-complexity kernel that carries its own MIT
copyright; downstream contributions in this project are released under
the same terms. External URLs to third-party repositories have been
masked for the double-blind KDD 2027 review; the deanonymized version
will restore them.
