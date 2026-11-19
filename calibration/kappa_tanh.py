#!/usr/bin/env python3
"""Numerical calibration of the row-covariance tightening for the tanh NTK.

NUMERICS ONLY -- nothing in this script is certified by Lean.  Lean certifies
the tightened Bernstein *inequality* (ProbabilityTheory.ntk_matrix_bernstein_tightened);
the numbers below only instantiate it.

Model (paper Sec. "Width certificate"; Lean `neuronNTK` + `gradNeuronNTK`, bias 0):
  sigma = tanh, sigma' = 1 - tanh^2, w ~ N(0, I_d), inputs x_1..x_m iid Unif(S^{d-1}).
  Per-neuron slice A := p K_j,  A_ab = s(z_a)s(z_b) + s'(z_a)s'(z_b)<x_a,x_b>,  z_a = <w, x_a>.
  ||A|| <= 2m and A is PSD, so ||A - EA|| <= 2m =: R_A  (p-free normalisation).
  K(theta_0) = (1/p) sum_j A_j;   v := ||E A^2||;   standard proxy v_std := R_A^2 = 4m^2.
  kappa := v_std / v.
  Width certificate (matrix Bernstein, two-sided, deviation t, failure prob delta), with the
  constant of the Lean statement: `Matrix.bernstein_full` bounds the one-sided tail by
  2m exp(-t^2/(2v + 2 R t/3)); applying it to +-X and taking a union bound gives 4m, so
     p*(v) = log(4m/delta) * (2 v + 2 R_A t / 3) / t^2 .
  (The textbook two-sided constant 2m would give log(2m/delta); the ratio p*_std/p*_tight
  does not depend on this constant.)

Outputs
  (1) population kappa (inputs also averaged): by exchangeability
      E[A^2] = (delta - o) I + o J with delta = q0 + (m-1) q1, o = 2 r1 + (m-2) r2.
      For odd sigma and sign-symmetric inputs r1 = r2 = 0 (flip x_b -> -x_b), checked by MC.
      q0, q1 by deterministic Gauss-Hermite / Gauss-Jacobi quadrature.
  (2) data-conditional Sigma(X) = E_w[A^2 | X] for 10 seeded draws of X, by Monte Carlo
      over w; kappa(X), p*(X); also lambda_0(X) = lambda_min(E_w[A | X]) (population NTK on
      fixed data, Lean hypothesis `hpop`), by deterministic 2-D Gauss-Hermite quadrature.
  (3) the (m, d) sweep of the population kappa, and the tail-probability ablation.
Seeds are fixed; rerunning reproduces every number in the paper.
"""
import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy.special import roots_jacobi

s = np.tanh
def ds(z):
    return 1.0 - np.tanh(z) ** 2

# ---------- quadrature helpers ----------
GH_X, GH_W = hermegauss(80)            # probabilists' Hermite: weight exp(-x^2/2)
GH_W = GH_W / np.sqrt(2 * np.pi)       # -> expectation under N(0,1)

def E1(f):
    return float(np.sum(GH_W * f(GH_X)))

def E2(f, rho):
    """E f(z1, z2) for standard bivariate normal with correlation rho."""
    z1 = GH_X[:, None]; u = GH_X[None, :]
    z2 = rho * z1 + np.sqrt(max(1 - rho * rho, 0.0)) * u
    return float(np.sum(GH_W[:, None] * GH_W[None, :] * f(z1, z2)))

def sphere_g_quad(d, n=60):
    """Nodes/weights for g = <x, x'> with x, x' iid Unif(S^{d-1}): density prop. (1-g^2)^((d-3)/2)."""
    a = (d - 3) / 2.0
    x, w = roots_jacobi(n, a, a)
    return x, w / w.sum()

def q0_q1(d):
    q0 = E1(lambda z: (s(z) ** 2 + ds(z) ** 2) ** 2)
    gs, gw = sphere_g_quad(d)
    q1 = sum(wi * E2(lambda a, b, g=g: (s(a) * s(b) + ds(a) * ds(b) * g) ** 2, g)
             for g, wi in zip(gs, gw))
    return q0, q1

def kappa_pop(m, q0, q1):
    return 4.0 * m * m / (q0 + (m - 1) * q1)

def pstar(v, m, t, delta):
    RA = 2.0 * m
    return np.log(4 * m / delta) * (2 * v + 2 * RA * t / 3) / t ** 2

# ---------- Monte Carlo pieces ----------
def sphere(rng, m, d):
    X = rng.standard_normal((m, d))
    return X / np.linalg.norm(X, axis=1, keepdims=True)

def cond_moments(X, rng, nw, B=20000):
    """MC estimates of E_w[A^2 | X] and E_w[A | X]."""
    m = X.shape[0]; G = X @ X.T
    S2 = np.zeros((m, m)); S1 = np.zeros((m, m))
    for _ in range(nw // B):
        Z = rng.standard_normal((B, X.shape[1])) @ X.T
        sv, dv = s(Z), ds(Z)
        A = sv[:, :, None] * sv[:, None, :] + dv[:, :, None] * dv[:, None, :] * G
        S2 += np.matmul(A, A).sum(0); S1 += A.sum(0)
    return S2 / nw, S1 / nw

def lam0_exact(X):
    """lambda_min of E_w[A | X] by 2-D Gauss-Hermite quadrature (deterministic)."""
    m = X.shape[0]; G = X @ X.T; P = np.zeros((m, m))
    for a in range(m):
        for b in range(a, m):
            g = float(np.clip(G[a, b], -1, 1))
            P[a, b] = P[b, a] = E2(lambda u, v: s(u) * s(v) + ds(u) * ds(v) * g, g)
    return float(np.linalg.eigvalsh(P)[0])

def mc_r1_r2(d, rng, N=2_000_000):
    """MC check that r1 = E[A_aa A_ab] and r2 = E[A_ac A_cb] vanish (population)."""
    xa, xb, xc = (sphere(rng, N, d) for _ in range(3))
    w = rng.standard_normal((N, d))
    za, zb, zc = (np.sum(w * x, 1) for x in (xa, xb, xc))
    gab, gac, gcb = (np.sum(u * v, 1) for u, v in ((xa, xb), (xa, xc), (xc, xb)))
    Aaa = s(za) ** 2 + ds(za) ** 2
    Aab = s(za) * s(zb) + ds(za) * ds(zb) * gab
    Aac = s(za) * s(zc) + ds(za) * ds(zc) * gac
    Acb = s(zc) * s(zb) + ds(zc) * ds(zb) * gcb
    r1, r2 = Aaa * Aab, Aac * Acb
    return r1.mean(), r1.std() / np.sqrt(N), r2.mean(), r2.std() / np.sqrt(N)

def main():
    T, DELTA = 0.3, 0.01
    print("=== tanh NTK row-covariance calibration (NUMERICAL, not certified) ===")
    print(f"width certificate: t={T}, delta={DELTA}, R_A=2m, v_std=4m^2\n")

    # (1) population moments
    Q = {}
    for d in (8, 16):
        q0, q1 = q0_q1(d); Q[d] = (q0, q1)
        r1, e1, r2, e2 = mc_r1_r2(d, np.random.default_rng(100 + d))
        print(f"[pop] d={d}: q0={q0:.12f} q1={q1:.12f}  "
              f"MC r1={r1:.2e}(+-{e1:.1e}) r2={r2:.2e}(+-{e2:.1e})")
    print()
    for d, m in ((8, 16), (16, 32)):
        q0, q1 = Q[d]; v = q0 + (m - 1) * q1
        ps, pt = pstar(4.0 * m * m, m, T, DELTA), pstar(v, m, T, DELTA)
        print(f"[pop] (d,m)=({d},{m}): ||E A^2||={v:.4f} kappa={kappa_pop(m, q0, q1):.4f} "
              f"p*_std={ps:,.0f} p*_tight={pt:,.0f} ratio={ps / pt:.1f}")
    print()

    # (3a) sweep of population kappa
    print("[sweep] population kappa(m,d) = 4m^2/(q0+(m-1)q1)")
    for m in (8, 16, 32, 64, 128):
        print(f"   m={m:4d}: d=8 -> {kappa_pop(m, *Q[8]):7.1f}   d=16 -> {kappa_pop(m, *Q[16]):7.1f}")
    print()

    # (2) data-conditional
    for d, m, seed in ((8, 16, 1), (16, 32, 2)):
        rng = np.random.default_rng(seed)
        ks, kcs, ratios, lams, vs, ps_l, pt_l, rat_l = [], [], [], [], [], [], [], []
        for _ in range(10):
            X = sphere(rng, m, d)
            S2, S1 = cond_moments(X, rng, nw=400_000)
            v = np.linalg.norm(S2, 2); vc = np.linalg.norm(S2 - S1 @ S1, 2)
            ks.append(4.0 * m * m / v); kcs.append(4.0 * m * m / vc); vs.append(v)
            ratios.append(pstar(4.0 * m * m, m, T, DELTA) / pstar(v, m, T, DELTA))
            lam = lam0_exact(X); lams.append(lam)
            # deviation actually needed for coercivity: t = lambda_0(X)/2
            a, b = pstar(4.0 * m * m, m, lam / 2, DELTA), pstar(v, m, lam / 2, DELTA)
            ps_l.append(a); pt_l.append(b); rat_l.append(a / b)
        f = lambda a: f"min={np.min(a):.1f} median={np.median(a):.1f} max={np.max(a):.1f}"
        print(f"[cond] (d,m)=({d},{m}), 10 draws of X (seed {seed}):")
        print(f"   ||Sigma(X)|| = ||E_w[A^2|X]||: min={min(vs):.3f} median={np.median(vs):.3f} max={max(vs):.3f}")
        print(f"   kappa(X)          : {f(ks)}")
        print(f"   kappa(X) centred  : {f(kcs)}")
        print(f"   p*_std/p*_tight(X): {f(ratios)}")
        print(f"   p*_tight(X)       : min={min(pstar(v, m, T, DELTA) for v in vs):,.0f} "
              f"median={np.median([pstar(v, m, T, DELTA) for v in vs]):,.0f} "
              f"max={max(pstar(v, m, T, DELTA) for v in vs):,.0f}   (p*_std={pstar(4.0 * m * m, m, T, DELTA):,.0f}, "
              f"log(4m/delta)={np.log(4 * m / DELTA):.4f})")
        print(f"   lambda_0(X)       : min={min(lams):.3f} median={np.median(lams):.3f} max={max(lams):.3f}")
        print(f"   at t=lambda_0(X)/2: p*_std in [{min(ps_l):,.0f}, {max(ps_l):,.0f}], "
              f"p*_tight in [{min(pt_l):,.0f}, {max(pt_l):,.0f}], ratio {f(rat_l)}")
        print()

    # (4) Monte Carlo stability: first input draw of the (d, m) = (8, 16) run (seed 1),
    # kappa(X) re-estimated with independent weight samples of size 4e5 and 1.6e6.
    d, m = 8, 16
    X = sphere(np.random.default_rng(1), m, d)
    kk = []
    for nw, sd in ((400_000, 11), (400_000, 12), (1_600_000, 13), (1_600_000, 14)):
        S2, _ = cond_moments(X, np.random.default_rng(sd), nw=nw)
        kk.append(4.0 * m * m / np.linalg.norm(S2, 2))
    print(f"[mc-check] (d,m)=(8,16), first draw: kappa = {', '.join(f'{k:.3f}' for k in kk)} "
          f"(n_w = 4e5, 4e5, 1.6e6, 1.6e6); max relative spread = {(max(kk) - min(kk)) / np.median(kk):.2%}")
    print()

    # (3b) tail ablation at p = 32, (d, m) = (8, 16), population v; K = sum_j X_j with
    # X_j = (A_j - E A_j)/p: R = 2m/p, sigma^2_std = R^2 p, ||Sigma|| = ||E A^2||/p.
    d, m, p = 8, 16, 32
    q0, q1 = Q[d]; R = 2.0 * m / p; sstd = R * R * p; stight = (q0 + (m - 1) * q1) / p
    print(f"[ablation] (p,d,m)=({p},{d},{m}): R={R} sigma2_std={sstd} ||Sigma||={stight:.4f}")
    for tt in (1, 3, 5, 10):
        Ps = np.exp(-tt * tt / (2 * sstd + 2 * R * tt / 3))
        Pt = np.exp(-tt * tt / (2 * stight + 2 * R * tt / 3))
        print(f"   t={tt:2d}: P_std={Ps:.3e} P_tight={Pt:.3e} ratio={Ps / Pt:.3g}")

if __name__ == "__main__":
    main()
