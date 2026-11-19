#!/usr/bin/env python3
"""Concrete width hypotheses of the end-to-end theorem for sigma = tanh.

Evaluates, with the closed-form definitions copied from the Lean source,
  ntkBernsteinWidth n A s delta  (NTKInitCoercivityWhp.lean)
  gfMovementBound n p rho M M' X R0, gfDriftConst M M' L X  (NTKGradientFlowBootstrap.lean)
at the constants of `fullNet_gradient_flow_lazy_training_whp_exists_uniform_tanh`:
M = M' = 1, Lip(sigma') <= 1, X = 1 (unit inputs), labels y in {+-1}^n so ||y|| = sqrt(n),
delta = 0.01, and lambda_0 = the data-conditional lambda_min of the tanh population NTK
(min and median over the 10 input draws of kappa_tanh.py).  The theorem needs, with k = p/2:
  hWsig, hWsig' : ntkBernsteinWidth n 1 (lam0/4) delta <= k
  hW1          : gfMovementBound n p (lam0/2) 1 1 1 ||y|| < 1
  hW2          : n * gfDriftConst 1 1 1 1 * gfMovementBound ... < lam0/4
NUMERICS ONLY.  These are the widths of the formal theorem; they are unrelated to (and much
larger than) the concentration-only width certificate p* reported in kappa_tanh.py.
"""
import math, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import kappa_tanh as kt

def ntkBernsteinWidth(n, A, s, delta):
    return 2 * (4 * n**2 * A**2 + 2 * n * A * s / 3) / s**2 * math.log(8 * n / delta)

def gfDriftConst(M, Mp, L, X):
    return 2 * M * Mp * X + 2 * 2 * Mp**2 * X**2 + 2 * 2**2 * Mp * L * X * X**2

def movement_coeff(n, rho, M, Mp, X, R0):
    # gfMovementBound = movement_coeff / sqrt(p)
    return 2 / rho * ((M + 2 * Mp * X) * math.sqrt(n) * R0)

def widths(n, lam0, delta=0.01, M=1.0, Mp=1.0, L=1.0, X=1.0):
    R0 = math.sqrt(n); rho = lam0 / 2
    kB = max(ntkBernsteinWidth(n, M**2, lam0 / 4, delta), ntkBernsteinWidth(n, Mp**2 * X**2, lam0 / 4, delta))
    c = movement_coeff(n, rho, M, Mp, X, R0)
    p1 = c**2                                            # hW1: c/sqrt(p) < 1
    p2 = (n * gfDriftConst(M, Mp, L, X) * c / (lam0 / 4))**2   # hW2
    return 2 * kB, p1, p2

def main():
    print("=== end-to-end width hypotheses for tanh (NUMERICAL) ===")
    for d, m, seed in ((8, 16, 1), (16, 32, 2)):
        rng = np.random.default_rng(seed)
        lams = []
        for _ in range(10):
            X = kt.sphere(rng, m, d)
            kt.cond_moments(X, rng, nw=400_000)   # advance rng exactly as kappa_tanh.py does
            lams.append(kt.lam0_exact(X))
        for tag, lam in (("min", min(lams)), ("median", float(np.median(lams)))):
            pB, p1, p2 = widths(m, lam)
            print(f"(d,m)=({d},{m}) lambda_0[{tag}]={lam:.4f}: Bernstein p=2k >= {pB:.3g}; "
                  f"hW1 p > {p1:.3g}; hW2 p > {p2:.3g}; required p >= {max(pB, p1, p2):.3g}")

if __name__ == "__main__":
    main()
