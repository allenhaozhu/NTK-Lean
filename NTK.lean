/-
Standalone verified NTK artifact for the KDD 2027 paper.

This library depends only on Mathlib. Every theorem on the verified path
has axiom set ⊆ {propext, Classical.choice, Quot.sound} (checkable via
`#print axioms` on the flagship theorems).

Building this umbrella file transitively compiles the full closure
required by the paper's headline results.
-/

-- Flagship NTK theorems (paper's main verified path)
-- End-to-end: whp lazy training of the full network under gradient flow
import NTK.MathlibExt.Probability.NTKLazyTrainingWhpExists
import NTK.MathlibExt.Probability.NTKTanhInstance
import NTK.MathlibExt.Probability.NTKGradientFlowExistence
import NTK.MathlibExt.Probability.NTKLazyTrainingEndToEnd
import NTK.MathlibExt.Probability.NTKConcentrationMatrixBernsteinTightened
import NTK.MathlibExt.MatrixAnalysis.RowCovarianceLoewner
import NTK.MathlibExt.Probability.ChizatBachAnalytical
import NTK.MathlibExt.Probability.ChizatBachEnergyMovementL2
import NTK.MathlibExt.Calculus.FullNetworkSecondFrechet
import NTK.MathlibExt.Calculus.FullNetworkSupNormHessianLowerBound
import NTK.MathlibExt.Probability.NTKSupNormHessianInitWhp
import NTK.MathlibExt.Calculus.FullNetworkSupNormTaylorRemainder
import NTK.MathlibExt.Probability.NTKLazyTrainingWhpExistsTightened
import NTK.MathlibExt.Probability.NTKPopulationPosDefTanh
import NTK.MathlibExt.Topology.UAT

-- Foundational blocks (concentration, RKHS, kernels)
import NTK.Foundations.Hoeffding
import NTK.Foundations.McDiarmid
import NTK.Foundations.RKHS
import NTK.Foundations.Kernel
import NTK.Foundations.MaximalInequality
import NTK.Foundations.MeasurePiLemmas
import NTK.Foundations.ExpectationInequalities
import NTK.Foundations.ForMathlib.Probability.Moments

-- Chapter re-exports referenced by the paper
import NTK.Preliminaries.Concentration
import NTK.Kernels.Representer
