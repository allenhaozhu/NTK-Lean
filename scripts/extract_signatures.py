#!/usr/bin/env python3
"""Auto-extract the statements of the flagship Lean declarations from source.

Usage:
  python3 scripts/extract_signatures.py                 # Markdown to stdout
  python3 scripts/extract_signatures.py --latex-dir DIR  # one LaTeX file per declaration (environment `leanlisting`, a verbatim env defined by the paper)
  python3 scripts/extract_signatures.py --check         # exit 1 if a name is missing
  python3 scripts/extract_signatures.py --diff DIR      # exit 1 if DIR (e.g. ../arxiv/lean) differs from source
  python3 scripts/extract_signatures.py --check-tex F   # exit 1 if a listing inlined in paper F (e.g. ../arxiv/main.tex) differs from source

For each (file, fully-qualified name) in FLAGSHIP the script locates the
declaration, verifies that the enclosing `namespace` matches the qualified
name, and copies the statement verbatim up to (excluding) the `:= by` / `:=`
that starts the proof.  `def`s are copied with their (short) bodies.
Nothing is paraphrased, so paper listings cannot drift from the code.
"""
import re, sys, pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
P = "NTK/MathlibExt/Probability/"
FLAGSHIP = [
    # (file, qualified name, short claim) -- claim text is used only in the table
    (P + "NTKLazyTrainingWhpExists.lean", "ProbabilityTheory.fullNet_gradient_flow_lazy_training_whp_exists_uniform",
     "End-to-end (main theorem): w.p. >= 1-delta, for every T the GF exists, is unique, and ||r(t)||^2 <= ||y||^2 exp(-lam0 t/2)"),
    (P + "NTKTanhInstance.lean", "ProbabilityTheory.fullNet_gradient_flow_lazy_training_whp_exists_uniform_tanh",
     "End-to-end theorem instantiated at sigma = tanh (activation hypotheses discharged)"),
    (P + "NTKLazyTrainingWhpExistsTightened.lean", "ProbabilityTheory.fullNet_gradient_flow_lazy_training_whp_exists_uniform_rowcov",
     "End-to-end theorem with Bernstein width in a free variance proxy v >= ||E[(A - EA)^2]|| (row-covariance composition)"),
    (P + "NTKLazyTrainingWhpExistsTightened.lean", "ProbabilityTheory.fullNet_gradient_flow_lazy_training_whp_exists_uniform_rowcov_tanh",
     "Row-covariance end-to-end theorem at sigma = tanh"),
    (P + "NTKPopulationPosDefTanh.lean", "ProbabilityTheory.fullNet_gradient_flow_lazy_training_whp_exists_uniform_tanh_of_injective",
     "End-to-end theorem at tanh with hpop discharged: distinct inputs + full-support law give some lam0 > 0"),
    (P + "NTKPopulationPosDefTanh.lean", "ProbabilityTheory.populationFullNTK_tanh_posDef",
     "Population NTK (tanh) is positive definite for distinct inputs and a full-support weight/bias law"),
    (P + "NTKPopulationPosDefTanh.lean", "ProbabilityTheory.exists_lam0_populationFullNTK_tanh_stdGaussian",
     "lam0 > 0 exists for tanh under (w,b) ~ N(0,I_d) x N(0,1)"),
    (P + "NTKLazyTrainingWhpExistsTightened.lean", "ProbabilityTheory.fullNet_gradient_flow_lazy_training_whp_exists_uniform_of_rowcov",
     "Original end-to-end theorem re-derived from the row-covariance version (generalisation)"),
    (P + "NTKLazyTrainingWhpExistsTightened.lean", "ProbabilityTheory.norm_fullNTKCentredSecondMoment_le_secondMoment",
     "||E[(A - EA)^2]|| <= ||E[A^2]|| (the data-conditional row-covariance proxy is admissible)"),
    (P + "NTKLazyTrainingWhpExistsTightened.lean", "ProbabilityTheory.ntkBernsteinWidthProxy",
     "Proxy width log(4n/delta)(2v + 2Rt/3)/t^2"),
    (P + "NTKTanhInstance.lean", "NTK.Tanh.hasDerivAt_tanh", "tanh' = 1 - tanh^2"),
    (P + "NTKTanhInstance.lean", "NTK.Tanh.lipschitzWith_deriv_tanh", "deriv tanh is 1-Lipschitz"),
    (P + "NTKTanhInstance.lean", "NTK.Tanh.abs_iteratedDeriv_two_tanh_le_one", "|tanh''| <= 1 (for the L2 results)"),
    (P + "NTKLazyTrainingWhpExists.lean", "ProbabilityTheory.fullNet_gradient_flow_lazy_training_whp_exists",
     "Same, fixed horizon T"),
    (P + "NTKLazyTrainingWhpExists.lean", "ProbabilityTheory.measurableSet_setOf_antisymInit_coercive",
     "The good event is measurable"),
    (P + "NTKGradientFlowBootstrap.lean", "ProbabilityTheory.fullNet_gradient_flow_lazy_training",
     "Deterministic lazy training along any GF trajectory: decay + per-neuron movement (bootstrap, drift derived)"),
    (P + "NTKGradientFlowExistence.lean", "ProbabilityTheory.exists_fullNet_gradient_flow",
     "Existence of the GF on [0,T]"),
    (P + "NTKGradientFlowExistence.lean", "ProbabilityTheory.fullNet_gradient_flow_unique",
     "Uniqueness of the GF on [0,T]"),
    (P + "NTKInitCoercivityWhp.lean", "ProbabilityTheory.fullTrainingKernel_antisymInit_coercive_whp",
     "Initial coercivity w.h.p. under paired init (matrix Bernstein)"),
    (P + "NTKGradientFlowResidual.lean", "ProbabilityTheory.fderiv_sqLossFullNet_apply",
     "Flow field is the negative gradient of the squared loss"),
    (P + "NTKGradientFlowResidual.lean", "ProbabilityTheory.residualFullNet_ode_on_Icc",
     "Residual ODE r' = -K(theta(t)) r along the flow"),
    (P + "NTKAntisymmetricInit.lean", "ProbabilityTheory.residualFullNet_antisymInit",
     "Paired init gives r(0) = -y"),
    (P + "NTKBernsteinRegularity.lean", "ProbabilityTheory.empiricalFullNTK_matrix_bernstein_real_of_continuous",
     "Bernstein side conditions (measurability, integrability) discharged"),
    ("NTK/MathlibExt/MatrixAnalysis/LiebTroppConcave.lean", "Matrix.lieb_tropp_concave",
     "Lieb's concavity theorem (trace-exp form, Tropp's proof)"),
    ("NTK/MathlibExt/MatrixAnalysis/MatrixBernsteinFinal.lean", "Matrix.bernstein_full",
     "Matrix Bernstein inequality"),
    ("NTK/MathlibExt/MatrixAnalysis/RowCovarianceLoewner.lean", "Matrix.row_covariance_loewner_bound",
     "Row-covariance Loewner bridge"),
    (P + "NTKConcentrationMatrixBernsteinTightened.lean", "ProbabilityTheory.ntk_matrix_bernstein_tightened",
     "Row-covariance tightened Bernstein (generic)"),
    ("NTK/MathlibExt/Calculus/FullNetworkSecondFrechet.lean",
     "NTK.MathlibExt.Probability.chizat_bach_analytical_softplus_L2_unconditional",
     "L2 linearisation bound, special case rho = Kmax (conditional; name is historical)"),
    ("NTK/MathlibExt/Calculus/FullNetworkSecondFrechet.lean",
     "NTK.MathlibExt.Probability.chizat_bach_analytical_L2_general",
     "L2 linearisation O(1/sqrt p) bound, separate rho and Kmax (conditional on flow hypotheses)"),
    ("NTK/MathlibExt/Probability/ChizatBachEnergyMovementL2.lean",
     "NTK.MathlibExt.Probability.chizat_bach_energy_movement_L2_bounded_general",
     "Width-independent L2 movement bound (conditional on flow hypotheses)"),
    ("NTK/MathlibExt/Calculus/FullNetworkSupNormHessianLowerBound.lean",
     "ProbabilityTheory.fullNet_tanh_supNorm_hessian_lower_bound",
     "Sup-norm Hessian lower bound ||D^2 f(a,0)|| >= 2 sqrt p ||x|| (tanh, zero bias)"),
    ("NTK/MathlibExt/Calculus/FullNetworkSupNormHessianLowerBound.lean",
     "ProbabilityTheory.not_hHess_tanh_supNorm",
     "Sup-norm hHess <= L0/sqrt p fails whenever L0 < 2 p ||x|| (tanh)"),
    ("NTK/MathlibExt/Calculus/FullNetworkSupNormHessianLowerBound.lean",
     "ProbabilityTheory.fullNet_tanh_supNorm_hessian_upper_bound",
     "Sup-norm Hessian upper bound ||D^2 f(theta)|| <= sqrt p (2||x|| + A||x||^2) (tanh, |a_j| <= A)"),
    ("NTK/MathlibExt/Calculus/FullNetworkSupNormHessianLowerBound.lean",
     "ProbabilityTheory.fullNet_tanh_supNorm_hessian_theta",
     "Sup-norm Hessian at (a,0) is Theta(sqrt p): 2 sqrt p ||x|| <= ||D^2 f|| <= sqrt p (2||x|| + A||x||^2) (tanh)"),
    ("NTK/MathlibExt/Calculus/FullNetworkSupNormHessianLowerBound.lean",
     "ProbabilityTheory.fullNet_tanh_supNorm_hessian_lower_bound_of_preact",
     "Sup-norm Hessian lower bound at any theta: sqrt p ||x|| (1 - tanh^2 R) <= ||D^2 f(theta)|| if all |z_j| <= R (tanh)"),
    ("NTK/MathlibExt/Calculus/FullNetworkSupNormHessianLowerBound.lean",
     "ProbabilityTheory.not_hHess_tanh_supNorm_of_preact",
     "Sup-norm hHess <= L0/sqrt p fails at any theta with |z_j| <= R whenever L0 < p ||x|| (1 - tanh^2 R) (tanh)"),
    (P + "NTKSupNormHessianInitWhp.lean",
     "ProbabilityTheory.fullNet_tanh_supNorm_hessian_lower_bound_init_whp",
     "At paired random init (k iid pairs, p = 2k): P(||D^2 f(theta0)|| < sqrt p ||x|| (mu - t)) <= exp(-2 k t^2), mu = E tanh'(<w,x>+b) > 0 (tanh)"),
    (P + "NTKSupNormHessianInitWhp.lean",
     "ProbabilityTheory.not_hHess_tanh_supNorm_init_whp",
     "Sup-norm hHess <= L0/sqrt p fails at random init w.p. >= 1 - exp(-2 k t^2) whenever L0 < p ||x|| (mu - t) (tanh)"),
    ("NTK/MathlibExt/Calculus/FullNetworkSupNormTaylorRemainder.lean",
     "ProbabilityTheory.fullNet_tanh_supNorm_taylor_remainder_eq",
     "Explicit unit sup-norm step at (a,0), sum a = 0, b = 0: Taylor remainder = sqrt p tanh ||x|| (tanh)"),
    ("NTK/MathlibExt/Calculus/FullNetworkSupNormTaylorRemainder.lean",
     "ProbabilityTheory.not_fullNet_tanh_supNorm_taylor_remainder_le",
     "No bound |remainder| <= C/sqrt p over unit sup-norm steps when C < p tanh ||x|| (tanh)"),
    (P + "NTKLazyTrainingEndToEnd.lean", "NTK.ntk_lazy_training_carrier_parametric",
     "Earlier conditional carrier (assumes coercivity, drift, residual ODE); superseded"),
    (P + "FullNTKLazyCarrier.lean", "ProbabilityTheory.fullNetwork_lazy_kernel_drift_parametric",
     "Earlier conditional drift interface (movement hmove assumed); superseded"),
]
DEFS = [
    (P + "NTKInitCoercivityWhp.lean", "ProbabilityTheory.ntkBernsteinWidth"),
    (P + "NTKGradientFlowBootstrap.lean", "ProbabilityTheory.gfMovementBound"),
    (P + "NTKGradientFlowBootstrap.lean", "ProbabilityTheory.gfDriftConst"),
]

DECL = re.compile(r"^(?:@\[[^\]]*\]\s*)?(?:private\s+|protected\s+)?(?:noncomputable\s+)?(theorem|lemma|def)\s+(\S+)")

def namespace_at(lines, idx):
    stack = []
    for ln in lines[:idx]:
        m = re.match(r"^namespace\s+(\S+)", ln)
        if m:
            stack.extend(m.group(1).split("."))
            continue
        m = re.match(r"^end\s+(\S+)\s*$", ln)
        if m:
            parts = m.group(1).split(".")
            if stack[-len(parts):] == parts:
                del stack[-len(parts):]
    return ".".join(stack)

def extract(path, qname):
    lines = (ROOT / path).read_text(encoding="utf-8").splitlines()
    short = qname.split(".")[-1]
    for i, ln in enumerate(lines):
        m = DECL.match(ln)
        if not m:
            continue
        name = m.group(2)
        ns = namespace_at(lines, i)
        full = name if name.startswith(ns + ".") or not ns else f"{ns}.{name}"
        if full != qname and not (name == qname):
            continue
        kind = m.group(1)
        out = []
        for j in range(i, len(lines)):
            cur = lines[j]
            if kind == "def":
                if cur.strip() == "" and j > i:
                    break
                out.append(cur)
                continue
            k = cur.find(":= by")
            if k < 0 and cur.rstrip().endswith(":="):
                k = cur.rfind(":=")
            if k >= 0:
                head = cur[:k].rstrip()
                if head.strip():
                    out.append(head)
                break
            out.append(cur)
        return "\n".join(out), i + 1
    raise KeyError(f"{qname} not found in {path}")

def main(argv):
    rows, missing = [], []
    for path, q, claim in FLAGSHIP:
        try:
            sig, line = extract(path, q); rows.append((path, q, claim, sig, line))
        except KeyError as e:
            missing.append(str(e))
    defs = []
    for path, q in DEFS:
        try:
            sig, line = extract(path, q); defs.append((path, q, sig, line))
        except KeyError as e:
            missing.append(str(e))
    if missing:
        print("MISSING:\n" + "\n".join(missing), file=sys.stderr)
        return 1
    if "--check" in argv:
        print(f"OK: {len(rows)} flagship theorems and {len(defs)} definitions located.")
        return 0
    if "--diff" in argv:
        import tempfile, filecmp
        target = pathlib.Path(argv[argv.index("--diff") + 1])
        with tempfile.TemporaryDirectory() as tmp:
            rc = main(["--latex-dir", tmp, "--quiet"])
            if rc:
                return rc
            gen = {f.name for f in pathlib.Path(tmp).glob("*.tex")}
            have = {f.name for f in target.glob("*.tex")} if target.is_dir() else set()
            bad = sorted(gen ^ have)
            bad += sorted(n for n in gen & have
                          if not filecmp.cmp(pathlib.Path(tmp) / n, target / n, shallow=False))
        if bad:
            print(f"DIFF: {len(bad)} listing file(s) in {target} differ from source: {', '.join(bad)}")
            return 1
        print(f"OK: {len(gen)} listing files in {target} match the source.")
        return 0
    if "--check-tex" in argv:
        # Every Lean listing inlined in the paper (an `AUTO-GENERATED from ...`
        # comment followed by a `leanlisting` environment) must be byte-identical
        # to a freshly extracted listing, and every `leanlisting` in the paper
        # must carry such a header.
        import tempfile
        tex_path = pathlib.Path(argv[argv.index("--check-tex") + 1])
        tex = tex_path.read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            rc = main(["--latex-dir", tmp, "--quiet"])
            if rc:
                return rc
            gen = {f.read_text(encoding="utf-8").rstrip("\n")
                   for f in pathlib.Path(tmp).glob("*.tex") if f.name != "INDEX.tex"}
        block_re = re.compile(
            r"^% AUTO-GENERATED from (\S+) -- do not edit\.\n"
            r"\\begin\{leanlisting\}\n.*?\n\\end\{leanlisting\}", re.M | re.S)
        blocks = list(block_re.finditer(tex))
        n_env = len(re.findall(r"^\\begin\{leanlisting\}", tex, re.M))
        bad = [m.group(1) for m in blocks if m.group(0) not in gen]
        if not blocks:
            print(f"DIFF: no auto-generated Lean listings found in {tex_path}")
            return 1
        if n_env != len(blocks):
            bad.append(f"{n_env - len(blocks)} leanlisting environment(s) without an AUTO-GENERATED header")
        if bad:
            print(f"DIFF: {len(bad)} Lean listing(s) in {tex_path} differ from source: {', '.join(bad)}")
            return 1
        print(f"OK: {len(blocks)} Lean listings inlined in {tex_path} match the source.")
        return 0
    if "--latex-dir" in argv:
        outd = pathlib.Path(argv[argv.index("--latex-dir") + 1]); outd.mkdir(parents=True, exist_ok=True)
        chars = set()
        index = ["% AUTO-GENERATED by ntk-lean-standalone/scripts/extract_signatures.py -- do not edit.",
                 "% One file per declaration: <fully.qualified.name with dots replaced by ->.tex"]
        for path, q, claim, sig, line in rows + [(p_, q_, "", s_, l_) for p_, q_, s_, l_ in defs]:
            fn = q.replace(".", "-") + ".tex"
            chars |= {c for c in sig if ord(c) > 127}
            body = ("% AUTO-GENERATED from " + path + ":" + str(line) + " -- do not edit.\n"
                    "\\begin{leanlisting}\n" + sig + "\n\\end{leanlisting}\n")
            (outd / fn).write_text(body, encoding="utf-8")
            index.append(f"% {fn}: {q}  ({path}:{line})")
        (outd / "INDEX.tex").write_text("\n".join(index) + "\n", encoding="utf-8")
        if "--quiet" not in argv:
            print(f"wrote {len(rows) + len(defs)} listings to {outd}; non-ASCII chars: {''.join(sorted(chars))}")
        return 0
    print("| Claim | File:line | Theorem |\n|---|---|---|")
    for path, q, claim, sig, line in rows:
        print(f"| {claim} | `{path}:{line}` | `{q}` |")
    print()
    for path, q, claim, sig, line in rows:
        print(f"### `{q}`\n\n`{path}:{line}`\n\n```lean\n{sig}\n```\n")
    for path, q, sig, line in defs:
        print(f"### `{q}` (definition)\n\n`{path}:{line}`\n\n```lean\n{sig}\n```\n")
    return 0

if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
