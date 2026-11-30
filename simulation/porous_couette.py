"""Unsteady flow between two concentric porous cylinders with radial suction.

The inner cylinder (radius R1) rotates with angular velocity Omega(t), the outer
cylinder (radius R2) is at rest, and fluid is sucked radially inwards through
both walls, u_r = -U R1 / r.  The azimuthal velocity u(t, r) = u_theta obeys

    du/dt = nu * L u,     L = d2/dr2 + (alpha / r) d/dr + beta / r**2,
    u(t, R1) = Omega(t) R1,     u(t, R2) = 0,     u(0, r) = 0,

with alpha = Re + 1, beta = Re - 1 and Re = U R1 / nu.

Two independent solvers are provided:

* ``SpectralSolution`` - the eigenfunction (Fourier-Bessel) series from the
  hand-written solution (see ``sem3_losning.tex``).
* ``FiniteDifferenceSolver`` - a theta-scheme (implicit Euler / Crank-Nicolson)
  on the PDE itself, used to verify the series and to study time-step accuracy.

All quantities are dimensional.  With the defaults R1 = 1 and nu = 1 lengths are
in units of R1 and times in units of R1**2 / nu.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy import optimize, sparse, special
from scipy.sparse.linalg import splu

# Bessel orders below this are treated as the degenerate case kappa = 0 (Re = 2).
_KAPPA_ZERO = 1e-9


# ---------------------------------------------------------------------------
# Geometry and base flow
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Annulus:
    """Geometry, viscosity and suction strength."""

    Re: float
    R1: float = 1.0
    R2: float = 2.0
    nu: float = 1.0

    def __post_init__(self) -> None:
        if not 0.0 < self.R1 < self.R2:
            raise ValueError("require 0 < R1 < R2")
        if self.nu <= 0.0:
            raise ValueError("require nu > 0")
        if self.Re < 0.0:
            raise ValueError("require Re >= 0 (suction towards the axis)")

    @property
    def alpha(self) -> float:
        return self.Re + 1.0

    @property
    def beta(self) -> float:
        return self.Re - 1.0

    @property
    def kappa(self) -> float:
        """Order of the Bessel functions, sqrt(Re**2 / 4 - Re + 1) = |Re - 2| / 2."""
        return abs(self.Re - 2.0) / 2.0

    @property
    def m(self) -> float:
        """Exponent in f(r) = r**m * Z(r) that turns L f = -lambda f into Bessel's equation."""
        return -self.Re / 2.0

    @property
    def U(self) -> float:
        """Suction speed at the inner cylinder."""
        return self.Re * self.nu / self.R1

    def u_r(self, r):
        """Radial velocity from mass conservation."""
        return -self.U * self.R1 / np.asarray(r, dtype=float)

    # The steady profile is p(r) = a * (r**m_plus + b * r**m_minus) with
    # m_plus/minus = -Re/2 +- kappa.  It is evaluated in the equivalent form
    #     p(r) = R1 * (r / R1)**m_minus * E(r) / E(R1),   E(r) = 1 - (r / R2)**(2 kappa),
    # which neither overflows for large Re nor divides 0 by 0 at Re = 2.
    def _E(self, r):
        log_ratio = np.log(np.asarray(r, dtype=float) / self.R2)
        if self.kappa < _KAPPA_ZERO:
            return -log_ratio
        return -np.expm1(2.0 * self.kappa * log_ratio)

    def _dE_dr(self, r):
        r = np.asarray(r, dtype=float)
        if self.kappa < _KAPPA_ZERO:
            return -1.0 / r
        return -2.0 * self.kappa / r * (r / self.R2) ** (2.0 * self.kappa)

    def p(self, r):
        """Steady azimuthal velocity per unit Omega: L p = 0, p(R1) = R1, p(R2) = 0."""
        r = np.asarray(r, dtype=float)
        m_minus = self.m - self.kappa
        return self.R1 * (r / self.R1) ** m_minus * self._E(r) / self._E(self.R1)

    def dp_dr(self, r):
        r = np.asarray(r, dtype=float)
        m_minus = self.m - self.kappa
        power = self.R1 * (r / self.R1) ** m_minus / self._E(self.R1)
        return power * (m_minus / r * self._E(r) + self._dE_dr(r))

    def steady_wall_shear_rate(self) -> float:
        """(du/dr - u/r) at r = R1 per unit Omega, in the steady state.

        The torque per unit length on the inner cylinder is
        2 pi R1**2 * mu * Omega * steady_wall_shear_rate().
        """
        return float(self.dp_dr(self.R1) - self.p(self.R1) / self.R1)


# ---------------------------------------------------------------------------
# Rotation histories Omega(t)
# ---------------------------------------------------------------------------
class Drive(Protocol):
    """Angular velocity of the inner cylinder as a function of time."""

    def omega(self, t):
        """Omega(t)."""

    def response(self, mu, t):
        """D(mu, t) = Omega(0) exp(-mu t) + int_0^t Omega'(s) exp(-mu (t - s)) ds.

        With the fluid at rest at t = 0 the modal amplitudes are
        g_n(t) = -P_n * D(nu * lambda_n, t).
        """


@dataclass(frozen=True)
class StepStart:
    """Impulsive start: Omega jumps from 0 to omega0 at t = 0."""

    omega0: float = 1.0

    def omega(self, t):
        return np.full_like(np.asarray(t, dtype=float), self.omega0)

    def response(self, mu, t):
        return self.omega0 * np.exp(-mu * t)


@dataclass(frozen=True)
class ExponentialStart:
    """Smooth start-up: Omega(t) = omega0 * (1 - exp(-t / tau))."""

    omega0: float = 1.0
    tau: float = 0.1

    def omega(self, t):
        return -self.omega0 * np.expm1(-np.asarray(t, dtype=float) / self.tau)

    def response(self, mu, t):
        # (exp(-t/tau) - exp(-mu t)) / (mu - 1/tau), written so that it stays
        # accurate when mu is close to 1/tau.
        rate = 1.0 / self.tau
        slow = np.minimum(mu, rate)
        x = np.abs(mu - rate) * t
        with np.errstate(invalid="ignore", divide="ignore"):
            phi = np.where(x > 1e-12, -np.expm1(-x) / x, 1.0)
        return self.omega0 * rate * np.exp(-slow * t) * t * phi


@dataclass(frozen=True)
class Oscillation:
    """Oscillating cylinder: Omega(t) = omega0 * sin(frequency * t)."""

    omega0: float = 1.0
    frequency: float = 2.0 * np.pi

    def omega(self, t):
        return self.omega0 * np.sin(self.frequency * np.asarray(t, dtype=float))

    def response(self, mu, t):
        w = self.frequency
        return (
            self.omega0 * w * (mu * np.cos(w * t) + w * np.sin(w * t) - mu * np.exp(-mu * t)) / (mu**2 + w**2)
        )


# ---------------------------------------------------------------------------
# Eigenfunction series
# ---------------------------------------------------------------------------
class SpectralSolution:
    """u_theta(t, r) = Omega(t) p(r) + sum_n g_n(t) f_n(r).

    The eigenfunctions of L with f(R1) = f(R2) = 0 are f_n(r) = (r / R1)**m Z_n(r),

        Z_n(r) = J_kappa(k_n r) Y_kappa(k_n R1) - J_kappa(k_n R1) Y_kappa(k_n r),

    with eigenvalues lambda_n = k_n**2.  Z_n is the bracket
    J_kappa(k_n r) + a_n Y_kappa(k_n r) of the hand-written solution multiplied
    by the constant Y_kappa(k_n R1); this form stays finite when Y_kappa(k_n R1)
    happens to be close to zero.
    """

    def __init__(self, annulus: Annulus, drive: Drive, n_modes: int = 400) -> None:
        self.annulus = annulus
        self.drive = drive
        self.k = self._wavenumbers(n_modes)
        self.decay_rates = annulus.nu * self.k**2

        R1, R2 = annulus.R1, annulus.R2
        dZ1 = self.dZ_dr(R1)[:, 0]
        dZ2 = self.dZ_dr(R2)[:, 0]
        # <f_n, f_n> and <f_n, p> in the inner product with weight r**alpha, in
        # closed form (remark 10 in sem3_losning.tex).
        self.norms = (R2**2 * dZ2**2 - R1**2 * dZ1**2) / (2.0 * self.k**2)
        self.P = R1**2 * dZ1 / (self.k**2 * self.norms)

    # -- eigenvalues --------------------------------------------------------
    def _characteristic(self, k):
        a = self.annulus
        return special.jv(a.kappa, k * a.R1) * special.yv(a.kappa, k * a.R2) - special.jv(
            a.kappa, k * a.R2
        ) * special.yv(a.kappa, k * a.R1)

    def _wavenumbers(self, n_modes: int) -> np.ndarray:
        """First n_modes positive roots k of Z(R2) = 0, by bracketing and Brent's method."""
        gap = self.annulus.R2 - self.annulus.R1
        # Consecutive roots are about pi / gap apart; sample 24 times finer.
        step = np.pi / gap / 24.0
        roots: list[float] = []
        left = step * 1e-3
        chunk = 24 * (n_modes + 8)
        while len(roots) < n_modes:
            grid = left + step * np.arange(chunk + 1)
            values = self._characteristic(grid)
            for i in np.flatnonzero(np.sign(values[:-1]) != np.sign(values[1:])):
                roots.append(optimize.brentq(self._characteristic, grid[i], grid[i + 1], xtol=1e-14))
            left = grid[-1]
        return np.array(roots[:n_modes])

    # -- eigenfunctions -----------------------------------------------------
    def Z(self, r) -> np.ndarray:
        """Z_n(r), shape (n_modes, len(r))."""
        a = self.annulus
        kr = self.k[:, None] * np.atleast_1d(np.asarray(r, dtype=float))[None, :]
        k1 = (self.k * a.R1)[:, None]
        return special.jv(a.kappa, kr) * special.yv(a.kappa, k1) - special.jv(a.kappa, k1) * special.yv(
            a.kappa, kr
        )

    def dZ_dr(self, r) -> np.ndarray:
        a = self.annulus
        kr = self.k[:, None] * np.atleast_1d(np.asarray(r, dtype=float))[None, :]
        k1 = (self.k * a.R1)[:, None]
        return self.k[:, None] * (
            special.jvp(a.kappa, kr) * special.yv(a.kappa, k1)
            - special.jv(a.kappa, k1) * special.yvp(a.kappa, kr)
        )

    def f(self, r) -> np.ndarray:
        """Eigenfunctions f_n(r) of L, shape (n_modes, len(r))."""
        r = np.atleast_1d(np.asarray(r, dtype=float))
        return (r / self.annulus.R1) ** self.annulus.m * self.Z(r)

    def df_dr(self, r) -> np.ndarray:
        r = np.atleast_1d(np.asarray(r, dtype=float))
        a = self.annulus
        scale = (r / a.R1) ** a.m
        return scale * (a.m / r * self.Z(r) + self.dZ_dr(r))

    # -- solution -----------------------------------------------------------
    def amplitudes(self, t) -> np.ndarray:
        """Modal amplitudes g_n(t), shape (len(t), n_modes)."""
        t = np.atleast_1d(np.asarray(t, dtype=float))
        return -self.P[None, :] * self.drive.response(self.decay_rates[None, :], t[:, None])

    def u_theta(self, t, r) -> np.ndarray:
        """Azimuthal velocity, shape (len(t), len(r))."""
        t = np.atleast_1d(np.asarray(t, dtype=float))
        r = np.atleast_1d(np.asarray(r, dtype=float))
        steady = self.drive.omega(t)[:, None] * self.annulus.p(r)[None, :]
        return steady + self.amplitudes(t) @ self.f(r)

    def wall_shear_rate(self, t) -> np.ndarray:
        """(du/dr - u/r) at the inner cylinder; multiply by mu for the shear stress.

        The series for the derivative converges like 1 / n_modes, so use a few
        thousand modes when this quantity matters.
        """
        t = np.atleast_1d(np.asarray(t, dtype=float))
        steady = self.drive.omega(t) * self.annulus.steady_wall_shear_rate()
        # f_n(R1) = 0, so only the derivative contributes.
        return steady + self.amplitudes(t) @ self.df_dr(self.annulus.R1)[:, 0]


# ---------------------------------------------------------------------------
# Finite differences in r, theta-scheme in t
# ---------------------------------------------------------------------------
class FiniteDifferenceSolver:
    """Second-order central differences on a uniform grid with n_r intervals."""

    def __init__(self, annulus: Annulus, drive: Drive, n_r: int = 400) -> None:
        self.annulus = annulus
        self.drive = drive
        self.r = np.linspace(annulus.R1, annulus.R2, n_r + 1)
        h = self.r[1] - self.r[0]
        if annulus.alpha * h / (2.0 * annulus.R1) >= 1.0:
            raise ValueError("grid too coarse for this Re: central differences would oscillate")

        ri = self.r[1:-1]
        lower = annulus.nu * (1.0 / h**2 - annulus.alpha / (2.0 * h * ri))
        diag = annulus.nu * (-2.0 / h**2 + annulus.beta / ri**2)
        upper = annulus.nu * (1.0 / h**2 + annulus.alpha / (2.0 * h * ri))
        self._A = sparse.diags([lower[1:], diag, upper[:-1]], [-1, 0, 1], format="csc")
        # The inner boundary value enters the first interior equation.
        self._inner_coupling = lower[0]

    def solve(self, t_end: float, n_steps: int, theta: float = 0.5, store_every: int = 1):
        """Integrate from rest at t = 0 to t_end.

        theta = 0.5 is Crank-Nicolson, theta = 1 is implicit Euler.
        Returns (t, u) with u of shape (len(t), len(r)), stored every
        ``store_every`` steps.
        """
        if n_steps % store_every:
            raise ValueError("store_every must divide n_steps")
        a = self.annulus
        dt = t_end / n_steps
        n = self._A.shape[0]
        identity = sparse.identity(n, format="csc")
        implicit = splu((identity - theta * dt * self._A).tocsc())
        explicit = (identity + (1.0 - theta) * dt * self._A).tocsr()

        t_all = dt * np.arange(n_steps + 1)
        wall = self.drive.omega(t_all) * a.R1

        u = np.zeros(n)
        t_out = [0.0]
        u_out = [self._with_boundaries(u, wall[0])]
        for step in range(n_steps):
            rhs = explicit @ u
            rhs[0] += dt * self._inner_coupling * (theta * wall[step + 1] + (1.0 - theta) * wall[step])
            u = implicit.solve(rhs)
            if (step + 1) % store_every == 0:
                t_out.append(t_all[step + 1])
                u_out.append(self._with_boundaries(u, wall[step + 1]))
        return np.array(t_out), np.array(u_out)

    @staticmethod
    def _with_boundaries(interior: np.ndarray, inner_value: float) -> np.ndarray:
        return np.concatenate(([inner_value], interior, [0.0]))
