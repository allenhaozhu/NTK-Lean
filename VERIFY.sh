#!/usr/bin/env bash
# Reproducibility audit for the standalone NTK-Lean artifact.
#
# Runs four checks referenced in the paper
# "Verifying and Strengthening Neural Tangent Kernel Theory" (KDD 2027):
#   1. Zero-sorry scan across the verified path.
#   2. Axiom audit — every flagship theorem's #print axioms output must
#      be a subset of {propext, Classical.choice, Quot.sound}.
#   3. Numerical calibration (Float #eval, NOT a proof) — population
#      tanh kappa prints 268.3667 and 651.9120 (see calibration/).
#   4. The flagship signatures can be auto-extracted from source
#      (scripts/extract_signatures.py --check).
#
# Assumes `lake build` has completed successfully. Run from repo root.

set -eu

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

BOLD=$'\033[1m'; DIM=$'\033[2m'; GRN=$'\033[32m'; RED=$'\033[31m'; RST=$'\033[0m'

echo "${BOLD}[1/4]${RST} Scanning for sorry/admit tactic occurrences across NTK/ ..."
# Tactic-context patterns only:
#   - own-line:      `<indent>sorry` or `<indent>admit`
#   - term-mode:     `:= sorry` or `:= admit`
#   - inline tactic: `by sorry` / `by admit` / `; sorry` / `; admit`
# Prose in `-- ...` line comments or `/-! ... -/` block comments is excluded
# by the compiler-authoritative check below (any real sorry would surface as
# a warning in `lake build` and as `sorryAx` in `#print axioms`).
BAD=$(grep -rnE \
  '(^[[:space:]]*(sorry|admit)[[:space:]]*$|:=[[:space:]]+(sorry|admit)([[:space:]]|$)|(by|;)[[:space:]]+(sorry|admit)([[:space:]]|;|$))' \
  NTK --include='*.lean' \
  | grep -vE '^[^:]+:[0-9]+:[[:space:]]*--' || true)
if [ -z "$BAD" ]; then
  echo "     ${GRN}OK${RST}  no sorry/admit in tactic position."
  # Compiler-authoritative cross-check: (re)run `lake build` (cheap when the
  # build is up to date; Lake replays cached messages) and fail on any
  # "declaration uses 'sorry'" warning or any sorryAx in the replayed log.
  BUILD_LOG="$(mktemp --suffix=.log)"
  if ! lake build >"$BUILD_LOG" 2>&1; then
    echo "     ${RED}FAIL${RST}  lake build failed; see $BUILD_LOG"
    exit 1
  fi
  if grep -qE "declaration uses 'sorry'|sorryAx" "$BUILD_LOG"; then
    echo "     ${RED}FAIL${RST}  the build log reports a sorry; see $BUILD_LOG"
    exit 1
  fi
  echo "     ${GRN}OK${RST}  lake build log contains no \"declaration uses 'sorry'\" / sorryAx."
  rm -f "$BUILD_LOG"
else
  echo "     ${RED}FAIL${RST}  found tactic-context matches:"
  echo "$BAD" | head -20
  exit 1
fi
echo

echo "${BOLD}[2/4]${RST} Axiom audit on flagship theorems ..."
AUDIT_FILE="$(mktemp --suffix=.lean)"
trap 'rm -f "$AUDIT_FILE"' EXIT

cat > "$AUDIT_FILE" <<'EOF'
import NTK.MathlibExt.Probability.NTKLazyTrainingWhpExists
import NTK.MathlibExt.Probability.NTKGradientFlowExistence
import NTK.MathlibExt.Probability.NTKInitCoercivityWhp
import NTK.MathlibExt.Probability.NTKGradientFlowResidual
import NTK.MathlibExt.Probability.NTKAntisymmetricInit
import NTK.MathlibExt.Probability.NTKBernsteinRegularity
import NTK.MathlibExt.Probability.FullNTKLazyCarrier
import NTK.MathlibExt.Probability.NTKTanhInstance
import NTK.MathlibExt.Probability.NTKGradientFlowBootstrap
import NTK.MathlibExt.Probability.NTKLazyTrainingEndToEnd
import NTK.MathlibExt.Probability.NTKConcentrationMatrixBernsteinTightened
import NTK.MathlibExt.MatrixAnalysis.MatrixBernsteinFinal
import NTK.MathlibExt.MatrixAnalysis.LiebTroppConcave
import NTK.MathlibExt.MatrixAnalysis.RowCovarianceLoewner
import NTK.MathlibExt.Probability.ChizatBachEnergyMovementL2
import NTK.MathlibExt.Calculus.FullNetworkSecondFrechet
import NTK.MathlibExt.Calculus.FullNetworkSupNormHessianLowerBound
import NTK.MathlibExt.Probability.NTKSupNormHessianInitWhp
import NTK.MathlibExt.Calculus.FullNetworkSupNormTaylorRemainder
import NTK.MathlibExt.Probability.NTKLazyTrainingWhpExistsTightened
import NTK.MathlibExt.Probability.NTKPopulationPosDefTanh

-- End-to-end lazy training (w.h.p., existence + uniqueness + decay, all T)
#print axioms ProbabilityTheory.fullNet_gradient_flow_lazy_training_whp_exists_uniform
#print axioms ProbabilityTheory.fullNet_gradient_flow_lazy_training_whp_exists
#print axioms ProbabilityTheory.measurableSet_setOf_antisymInit_coercive
-- tanh instance of the end-to-end theorem and the tanh activation lemmas
#print axioms ProbabilityTheory.fullNet_gradient_flow_lazy_training_whp_exists_uniform_tanh
-- end-to-end theorem with a free Bernstein variance proxy v (row-covariance composition)
#print axioms ProbabilityTheory.fullNet_gradient_flow_lazy_training_whp_exists_uniform_rowcov
#print axioms ProbabilityTheory.fullNet_gradient_flow_lazy_training_whp_exists_uniform_rowcov_tanh
#print axioms ProbabilityTheory.fullNet_gradient_flow_lazy_training_whp_exists_uniform_of_rowcov
-- lam0 > 0 for tanh: distinct inputs + full-support law (e.g. N(0,I) x N(0,1))
#print axioms ProbabilityTheory.populationFullNTK_tanh_posDef
#print axioms ProbabilityTheory.exists_lam0_populationFullNTK_tanh
#print axioms ProbabilityTheory.exists_lam0_populationFullNTK_tanh_stdGaussian
#print axioms ProbabilityTheory.fullNet_gradient_flow_lazy_training_whp_exists_uniform_tanh_of_injective
#print axioms ProbabilityTheory.empiricalFullNTK_coercive_whp_proxy
#print axioms ProbabilityTheory.norm_fullNTKCentredSecondMoment_le_secondMoment
#print axioms ProbabilityTheory.norm_centredFull_le_tight
#print axioms ProbabilityTheory.rowCov_centredFull_eq
#print axioms NTK.Tanh.lipschitzWith_deriv_tanh
#print axioms NTK.Tanh.contDiff_two_tanh
#print axioms NTK.Tanh.abs_iteratedDeriv_two_tanh_le_one
-- Proved ingredients of the end-to-end theorem
#print axioms ProbabilityTheory.fullTrainingKernel_antisymInit_coercive_whp
#print axioms ProbabilityTheory.empiricalFullNTK_matrix_bernstein_real_of_continuous
#print axioms ProbabilityTheory.fderiv_sqLossFullNet_apply
#print axioms ProbabilityTheory.residualFullNet_ode_on_Icc
#print axioms ProbabilityTheory.residualFullNet_antisymInit
#print axioms ProbabilityTheory.abs_antisymInitParam_fst
-- Existence / uniqueness of the gradient flow
#print axioms ProbabilityTheory.exists_fullNet_gradient_flow
#print axioms ProbabilityTheory.fullNet_gradient_flow_unique
-- Deterministic lazy training along the flow (bootstrap, drift, decay)
#print axioms ProbabilityTheory.fullNet_gradient_flow_lazy_training
-- Matrix Bernstein and the row-covariance tightening
#print axioms Matrix.lieb_tropp_concave
#print axioms Matrix.bernstein_full
#print axioms ProbabilityTheory.ntk_matrix_bernstein_tightened
#print axioms Matrix.row_covariance_loewner_bound
-- Earlier compositional carrier and the conditional L2 Chizat-Bach bound
#print axioms NTK.ntk_lazy_training_carrier_parametric
#print axioms ProbabilityTheory.fullNetwork_lazy_kernel_drift_parametric
#print axioms NTK.MathlibExt.Probability.chizat_bach_energy_movement_L2_bounded
#print axioms NTK.MathlibExt.Probability.chizat_bach_energy_movement_L2_bounded_general
#print axioms NTK.MathlibExt.Probability.chizat_bach_analytical_softplus_L2_unconditional
#print axioms NTK.MathlibExt.Probability.chizat_bach_analytical_L2_general
-- Sup-norm Hessian lower bound (tanh): obstructs the sup-norm hHess route
#print axioms ProbabilityTheory.fullNet_tanh_supNorm_hessian_lower_bound
#print axioms ProbabilityTheory.not_hHess_tanh_supNorm
-- Sup-norm Hessian upper bound (tanh) and Theta(sqrt p) sandwich at (a,0)
#print axioms ProbabilityTheory.fullNet_tanh_supNorm_hessian_upper_bound
#print axioms ProbabilityTheory.fullNet_tanh_supNorm_hessian_theta
-- Sup-norm Hessian lower bound (tanh) at every theta with bounded pre-activations
#print axioms ProbabilityTheory.fullNet_tanh_supNorm_hessian_lower_bound_of_preact
#print axioms ProbabilityTheory.not_hHess_tanh_supNorm_of_preact
-- Sup-norm Hessian lower bound (tanh) at the paired random initialisation, w.h.p.
#print axioms ProbabilityTheory.fullNet_tanh_supNorm_hessian_lower_bound_init_whp
#print axioms ProbabilityTheory.not_hHess_tanh_supNorm_init_whp
-- sup-norm Taylor remainder is Theta(sqrt p) on an explicit unit step (tanh)
#print axioms ProbabilityTheory.fullNet_tanh_supNorm_taylor_remainder_eq
#print axioms ProbabilityTheory.not_fullNet_tanh_supNorm_taylor_remainder_le
EOF

AXIOM_RC=0
AXIOM_OUT=$(lake env lean "$AUDIT_FILE" 2>&1) || AXIOM_RC=$?
echo "$AXIOM_OUT" | sed -n 's/^/     /p'

# Extract every axiom name from `#print axioms` output.  Lean wraps long
# lists over several lines ("[propext,\n Classical.choice,\n Quot.sound]"),
# so the output is joined into one line BEFORE the bracketed lists are read.
bad_axioms() {
  tr '\n' ' ' \
  | grep -oE '\[[^]]*\]' \
  | tr -d '[]' \
  | tr ',' '\n' \
  | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' \
  | grep -v '^$' \
  | grep -vE '^(propext|Classical\.choice|Quot\.sound)$' \
  | sort -u || true
}

# Self-test of the whitelist filter: a wrapped list containing sorryAx must be
# flagged, and a wrapped clean list must not be.
SELFTEST_BAD=$(printf "'X' depends on axioms: [propext,\n sorryAx,\n Quot.sound]\n" | bad_axioms)
SELFTEST_OK=$(printf "'Y' depends on axioms: [propext,\n Classical.choice,\n Quot.sound]\n" | bad_axioms)
if [ "$SELFTEST_BAD" != "sorryAx" ] || [ -n "$SELFTEST_OK" ]; then
  echo "     ${RED}FAIL${RST}  axiom-whitelist self-test failed (filter is broken)."
  exit 1
fi
echo "     ${GRN}OK${RST}  whitelist self-test: a wrapped list containing sorryAx is rejected."

# Lean must exit cleanly and report on every #print axioms line.
if [ "$AXIOM_RC" -ne 0 ] || echo "$AXIOM_OUT" | grep -q 'error'; then
  echo "     ${RED}FAIL${RST}  Lean exited with status $AXIOM_RC or reported an error while printing axioms."
  exit 1
fi
EXPECTED=$(grep -c '^#print axioms' "$AUDIT_FILE")
# Reports with a list ("depends on axioms: [...]") and reports with no axioms
# ("does not depend on any axioms") are counted separately; together they must
# account for every #print axioms line, and every list must be parsed.
NDEP=$(echo "$AXIOM_OUT" | grep -c 'depends on axioms' || true)
NNONE=$(echo "$AXIOM_OUT" | grep -c 'does not depend on any axioms' || true)
NLIST=$(echo "$AXIOM_OUT" | tr '\n' ' ' | grep -oE '\[[^]]*\]' | wc -l)
if [ "$NLIST" -ne "$NDEP" ] || [ $((NLIST + NNONE)) -ne "$EXPECTED" ]; then
  echo "     ${RED}FAIL${RST}  expected $EXPECTED axiom reports; parsed $NLIST lists ($NDEP 'depends on' lines) + $NNONE no-axiom reports."
  exit 1
fi

# Whitelist check: only {propext, Classical.choice, Quot.sound} allowed.
BADAX=$(echo "$AXIOM_OUT" | bad_axioms)
if [ -z "$BADAX" ]; then
  echo "     ${GRN}OK${RST}  all $EXPECTED axiom reports checked ($NLIST lists parsed, $NNONE axiom-free); axiom sets ⊆ {propext, Classical.choice, Quot.sound}."
else
  echo "     ${RED}FAIL${RST}  unexpected axioms detected:"
  echo "$BADAX" | sed -n 's/^/       /p'
  exit 1
fi
echo

echo "${BOLD}[3/4]${RST} Numerical calibration (Float #eval; numerics, NOT certified) ..."
CALIB=$(mktemp --suffix=.lean)
trap 'rm -f "$AUDIT_FILE" "$CALIB"' EXIT
cat > "$CALIB" <<'EOF'
import NTK.MathlibExt.Probability.NTKConcentrationMatrixBernsteinTightened

-- tanh NTK, population model (inputs averaged), (d, m) = (8, 16).  Expected κ ≈ 268.3667.
#eval kappa 16.0 (lamEA2 16.0 tanhQ0 tanhQ1d8 0.0 0.0)
-- tanh NTK, population model, (d, m) = (16, 32).  Expected κ ≈ 651.9120.
#eval kappa 32.0 (lamEA2 32.0 tanhQ0 tanhQ1d16 0.0 0.0)
EOF
K_OUT=$(lake env lean "$CALIB" 2>&1 || true)
echo "$K_OUT" | sed -n 's/^/     /p'
K1=$(echo "$K_OUT" | grep -oE '268\.366[0-9]*' | head -1)
K2=$(echo "$K_OUT" | grep -oE '651\.912[0-9]*' | head -1)
if [ -n "$K1" ] && [ -n "$K2" ]; then
  echo "     ${GRN}OK${RST}  population κ₁=$K1, κ₂=$K2 (numerical; the data-conditional κ"
  echo "         distribution in the paper comes from calibration/kappa_tanh.py)."
else
  echo "     ${RED}FAIL${RST}  calibration numbers did not match; see output above."
  exit 1
fi
echo

echo "${BOLD}[4/4]${RST} Auto-extracting flagship signatures from source ..."
if command -v python3 >/dev/null 2>&1; then
  SIG_OUT=$(python3 scripts/extract_signatures.py --check 2>&1) || {
    echo "     ${RED}FAIL${RST}  $SIG_OUT"; exit 1; }
  echo "     ${GRN}OK${RST}  $SIG_OUT"
  # If the paper source sits next to the artifact, check that every Lean
  # listing inlined in it is identical to a freshly extracted one.
  # Override the location with PAPER_TEX=/path/to/main.tex.
  PAPER_TEX="${PAPER_TEX:-../arxiv/main.tex}"
  if [ -f "$PAPER_TEX" ]; then
    DIFF_OUT=$(python3 scripts/extract_signatures.py --check-tex "$PAPER_TEX" 2>&1) || {
      echo "     ${RED}FAIL${RST}  $DIFF_OUT"; exit 1; }
    echo "     ${GRN}OK${RST}  $DIFF_OUT"
  else
    echo "     ${DIM}SKIP${RST}  paper source $PAPER_TEX not found (set PAPER_TEX to check its listings)."
  fi
else
  echo "     ${DIM}SKIP${RST}  python3 not available."
fi
echo

echo "${BOLD}${GRN}Artifact audit complete.${RST}"
