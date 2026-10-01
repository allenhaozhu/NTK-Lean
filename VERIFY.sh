#!/usr/bin/env bash
# Reproducibility audit for the standalone NTK-Lean artifact.
#
# Runs three checks referenced in the KDD 2027 paper:
#   1. Zero-sorry scan across the verified path.
#   2. Axiom audit — every flagship theorem's #print axioms output must
#      be a subset of {propext, Classical.choice, Quot.sound}.
#   3. Numerical calibration (Float #eval, NOT a proof) — kappa prints
#      84.0843 and 112.6958.
#
# Assumes `lake build` has completed successfully. Run from repo root.

set -eu

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

BOLD=$'\033[1m'; DIM=$'\033[2m'; GRN=$'\033[32m'; RED=$'\033[31m'; RST=$'\033[0m'

echo "${BOLD}[1/3]${RST} Scanning for sorry/admit tactic occurrences across NTK/ ..."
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
  # Compiler-authoritative cross-check: any real sorry appears as sorryAx in axioms.
  if grep -q "sorryAx" /tmp/ntk_build.log /tmp/ntk_build2.log 2>/dev/null; then
    echo "     ${RED}FAIL${RST}  sorryAx surfaced in an axiom set — audit the build log."
    exit 1
  fi
else
  echo "     ${RED}FAIL${RST}  found tactic-context matches:"
  echo "$BAD" | head -20
  exit 1
fi
echo

echo "${BOLD}[2/3]${RST} Axiom audit on flagship theorems ..."
AUDIT_FILE="$(mktemp --suffix=.lean)"
trap 'rm -f "$AUDIT_FILE"' EXIT

cat > "$AUDIT_FILE" <<'EOF'
import NTK.MathlibExt.Probability.NTKLazyTrainingWhpExists
import NTK.MathlibExt.Probability.NTKGradientFlowExistence
import NTK.MathlibExt.Probability.NTKGradientFlowBootstrap
import NTK.MathlibExt.Probability.NTKLazyTrainingEndToEnd
import NTK.MathlibExt.Probability.NTKConcentrationMatrixBernsteinTightened
import NTK.MathlibExt.MatrixAnalysis.MatrixBernsteinFinal
import NTK.MathlibExt.MatrixAnalysis.RowCovarianceLoewner
import NTK.MathlibExt.Probability.ChizatBachEnergyMovementL2
import NTK.MathlibExt.Calculus.FullNetworkSecondFrechet

-- End-to-end lazy training (w.h.p., existence + uniqueness + decay, all T)
#print axioms ProbabilityTheory.fullNet_gradient_flow_lazy_training_whp_exists_uniform
-- Existence / uniqueness of the gradient flow
#print axioms ProbabilityTheory.exists_fullNet_gradient_flow
#print axioms ProbabilityTheory.fullNet_gradient_flow_unique
-- Deterministic lazy training along the flow (bootstrap, drift, decay)
#print axioms ProbabilityTheory.fullNet_gradient_flow_lazy_training
-- Matrix Bernstein and the row-covariance tightening
#print axioms Matrix.bernstein_full
#print axioms ProbabilityTheory.ntk_matrix_bernstein_tightened
#print axioms Matrix.row_covariance_loewner_bound
-- Earlier compositional carrier and the conditional L2 Chizat-Bach bound
#print axioms NTK.ntk_lazy_training_carrier_parametric
#print axioms NTK.MathlibExt.Probability.chizat_bach_energy_movement_L2_bounded
#print axioms NTK.MathlibExt.Probability.chizat_bach_analytical_softplus_L2_unconditional
EOF

AXIOM_OUT=$(lake env lean "$AUDIT_FILE" 2>&1 || true)
echo "$AXIOM_OUT" | sed -n 's/^/     /p'

# Every #print axioms line must have produced an axiom report (no errors).
EXPECTED=$(grep -c '^#print axioms' "$AUDIT_FILE")
GOT=$(echo "$AXIOM_OUT" | grep -c 'depends on axioms' || true)
if echo "$AXIOM_OUT" | grep -q 'error'; then
  echo "     ${RED}FAIL${RST}  Lean reported an error while printing axioms."
  exit 1
fi
if [ "$GOT" -ne "$EXPECTED" ]; then
  echo "     ${RED}FAIL${RST}  expected $EXPECTED axiom reports, got $GOT."
  exit 1
fi

# Whitelist check: only {propext, Classical.choice, Quot.sound} allowed.
# `#print axioms X` prints lines like:
#   'X' depends on axioms: [propext, Classical.choice, Quot.sound]
# Extract every identifier appearing inside a `[...]` axiom list.
BADAX=$(echo "$AXIOM_OUT" \
  | grep -oE '\[[^]]*\]' \
  | tr -d '[]' \
  | tr ',' '\n' \
  | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' \
  | grep -v '^$' \
  | grep -vE '^(propext|Classical\.choice|Quot\.sound)$' \
  | sort -u || true)
if [ -z "$BADAX" ]; then
  echo "     ${GRN}OK${RST}  axiom sets ⊆ {propext, Classical.choice, Quot.sound}."
else
  echo "     ${RED}FAIL${RST}  unexpected axioms detected:"
  echo "$BADAX" | sed -n 's/^/       /p'
  exit 1
fi
echo

echo "${BOLD}[3/3]${RST} Numerical calibration (Float #eval kappa; numerics, not certified) ..."
CALIB=$(mktemp --suffix=.lean)
trap 'rm -f "$AUDIT_FILE" "$CALIB"' EXIT
cat > "$CALIB" <<'EOF'
import NTK.MathlibExt.Probability.NTKConcentrationMatrixBernsteinTightened

-- Instance 1: p = 32, d = 8, m = 16.  Expected κ ≈ 84.0843.
#eval kappa 16.0
  (lamEA2 16.0 0.7548993832278547
    0.08895395440845057 0.1307942084265235 0.02935816751043612)

-- Instance 2: p = 64, d = 16, m = 32.  Expected κ ≈ 112.6958.
#eval kappa 32.0
  (lamEA2 32.0 0.7548993832278547
    0.07703769078003217 0.12582569830865648 0.02731329210258285)
EOF
K_OUT=$(lake env lean "$CALIB" 2>&1 || true)
echo "$K_OUT" | sed -n 's/^/     /p'
K1=$(echo "$K_OUT" | grep -oE '84\.0843[0-9]*' | head -1)
K2=$(echo "$K_OUT" | grep -oE '112\.6958[0-9]*' | head -1)
if [ -n "$K1" ] && [ -n "$K2" ]; then
  echo "     ${GRN}OK${RST}  κ₁=$K1, κ₂=$K2 (paper claims 84.0843, 112.6958)."
else
  echo "     ${RED}FAIL${RST}  calibration numbers did not match; see output above."
  exit 1
fi
echo

echo "${BOLD}${GRN}Artifact audit complete.${RST}"
