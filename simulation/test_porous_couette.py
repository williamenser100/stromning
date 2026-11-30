"""Checks of the derivation and of the two solvers against each other."""

import numpy as np
import pytest
from scipy import integrate

from porous_couette import (
    Annulus,
    ExponentialStart,
    FiniteDifferenceSolver,
    Oscillation,
    SpectralSolution,
    StepStart,
)

REYNOLDS = [0.0, 0.5, 2.0, 5.0, 20.0, 60.0]


def apply_L(annulus, func, r, h=1e-3):
    """L func at r, with fourth-order central differences."""
    f = [func(r + j * h) for j in (-2, -1, 0, 1, 2)]
    d1 = (f[0] - 8 * f[1] + 8 * f[3] - f[4]) / (12 * h)
    d2 = (-f[0] + 16 * f[1] - 30 * f[2] + 16 * f[3] - f[4]) / (12 * h**2)
    return d2 + annulus.alpha / r * d1 + annulus.beta / r**2 * f[2]


@pytest.mark.parametrize("Re", REYNOLDS)
def test_steady_profile_solves_the_boundary_value_problem(Re):
    annulus = Annulus(Re=Re)
    assert annulus.p(annulus.R1) == pytest.approx(annulus.R1)
    assert annulus.p(annulus.R2) == pytest.approx(0.0, abs=1e-14)

    r = np.linspace(1.05, 1.95, 19)
    # Each term of L p is of size (1 + Re**2) p / r**2; the sum must cancel.
    scale = (1 + Re**2) * np.abs(annulus.p(r)) / r**2
    assert np.max(np.abs(apply_L(annulus, annulus.p, r, h=2e-4)) / scale) < 1e-6

    h = 1e-6
    numeric = (annulus.p(r + h) - annulus.p(r - h)) / (2 * h)
    assert annulus.dp_dr(r) == pytest.approx(numeric, rel=1e-6, abs=1e-12)


def test_steady_profile_is_continuous_across_the_double_root():
    r = np.linspace(1.0, 2.0, 11)
    assert Annulus(Re=2.0 + 1e-6).p(r) == pytest.approx(Annulus(Re=2.0).p(r), abs=1e-6)
    assert Annulus(Re=2.0 - 1e-6).p(r) == pytest.approx(Annulus(Re=2.0).p(r), abs=1e-6)


def test_no_suction_gives_classical_couette_flow():
    annulus = Annulus(Re=0.0, R1=0.7, R2=1.9)
    R1, R2 = annulus.R1, annulus.R2
    r = np.linspace(R1, R2, 9)
    couette = R1**2 / (R2**2 - R1**2) * (R2**2 / r - r)
    assert annulus.p(r) == pytest.approx(couette)
    assert annulus.steady_wall_shear_rate() == pytest.approx(-2 * R2**2 / (R2**2 - R1**2))


def test_wide_gap_recovers_the_single_cylinder_exam_solution():
    # Sem 3, section 1: u_theta = Omega R (r / R)**(1 - Re) for Re > 2.
    annulus = Annulus(Re=6.0, R2=200.0)
    r = np.linspace(1.0, 5.0, 9)
    assert annulus.p(r) == pytest.approx(r ** (1 - 6.0), rel=1e-6)


@pytest.mark.parametrize("Re", REYNOLDS)
def test_eigenfunctions(Re):
    annulus = Annulus(Re=Re)
    solution = SpectralSolution(annulus, StepStart(), n_modes=30)

    # Boundary conditions.
    ends = solution.f([annulus.R1, annulus.R2])
    scale = np.max(np.abs(solution.f(np.linspace(1, 2, 201))), axis=1)
    assert np.max(np.abs(ends) / scale[:, None]) < 1e-10

    # Sturm oscillation theorem: mode n has n - 1 interior zeros, so no root was missed.
    r = np.linspace(annulus.R1, annulus.R2, 4001)[1:-1]
    sign_changes = np.count_nonzero(np.diff(np.sign(solution.Z(r)), axis=1), axis=1)
    assert list(sign_changes) == list(range(30))

    # L f_n = -lambda_n f_n for the first few modes.
    r = np.linspace(1.1, 1.9, 9)
    for n in range(5):
        fn = lambda x, n=n: solution.f(x)[n]
        residual = apply_L(annulus, fn, r, h=2e-3) + solution.k[n] ** 2 * fn(r)
        assert np.max(np.abs(residual)) < 1e-5 * solution.k[n] ** 2 * scale[n]


@pytest.mark.parametrize("Re", [0.0, 2.0, 5.0, 20.0])
def test_closed_form_norms_and_projections_match_quadrature(Re):
    annulus = Annulus(Re=Re)
    solution = SpectralSolution(annulus, StepStart(), n_modes=6)
    r = np.linspace(annulus.R1, annulus.R2, 20001)
    weight = r**annulus.alpha
    f = solution.f(r)

    gram = integrate.simpson(f[:, None, :] * f[None, :, :] * weight, x=r)
    norms = np.diag(gram)
    assert norms == pytest.approx(solution.norms, rel=1e-8)
    off_diagonal = gram - np.diag(norms)
    assert np.max(np.abs(off_diagonal)) < 1e-9 * np.max(norms)

    projections = integrate.simpson(f * annulus.p(r) * weight, x=r)
    assert projections / norms == pytest.approx(solution.P, rel=1e-7)


@pytest.mark.parametrize(
    "drive",
    [StepStart(1.3), ExponentialStart(1.3, tau=0.2), ExponentialStart(0.7, tau=1 / 3), Oscillation(0.8, 5.0)],
)
def test_drive_response_matches_its_definition(drive):
    t_end = 0.9
    for mu in (0.3, 3.0, 40.0):
        s = np.linspace(0.0, t_end, 40001)
        d_omega = np.gradient(drive.omega(s), s, edge_order=2)
        if isinstance(drive, StepStart):
            d_omega[:] = 0.0
            omega0 = drive.omega0
        else:
            omega0 = drive.omega(0.0)
        expected = omega0 * np.exp(-mu * t_end) + integrate.simpson(d_omega * np.exp(-mu * (t_end - s)), x=s)
        assert drive.response(mu, t_end) == pytest.approx(expected, rel=1e-6, abs=1e-9)


@pytest.mark.parametrize("Re", [0.0, 2.0, 5.0, 20.0])
@pytest.mark.parametrize("drive", [ExponentialStart(tau=0.1), Oscillation(frequency=12.0)])
def test_series_and_finite_differences_agree(Re, drive):
    annulus = Annulus(Re=Re)
    fd = FiniteDifferenceSolver(annulus, drive, n_r=800)
    t, u_fd = fd.solve(t_end=0.6, n_steps=3000, store_every=500)
    u_series = SpectralSolution(annulus, drive, n_modes=600).u_theta(t, fd.r)
    assert np.max(np.abs(u_fd - u_series)) < 2e-5


def test_impulsive_start_begins_from_rest_and_reaches_the_steady_state():
    annulus = Annulus(Re=5.0)
    solution = SpectralSolution(annulus, StepStart(), n_modes=2000)
    r = np.linspace(1.1, 1.9, 9)
    # sum_n P_n f_n = p: the series cancels the steady part at t = 0.
    assert np.max(np.abs(solution.u_theta(0.0, r))) < 2e-3
    assert solution.u_theta(50.0, r)[0] == pytest.approx(annulus.p(r), abs=1e-12)


def test_wall_shear_rate_tends_to_the_steady_value():
    annulus = Annulus(Re=5.0)
    solution = SpectralSolution(annulus, ExponentialStart(tau=0.1), n_modes=200)
    assert solution.wall_shear_rate(30.0)[0] == pytest.approx(annulus.steady_wall_shear_rate())


@pytest.mark.parametrize(("theta", "order"), [(1.0, 1.0), (0.5, 2.0)])
def test_time_stepping_order_of_accuracy(theta, order):
    annulus = Annulus(Re=5.0)
    fd = FiniteDifferenceSolver(annulus, ExponentialStart(tau=0.1), n_r=200)
    reference = fd.solve(0.2, 25600, theta=0.5)[1][-1]
    # Crank-Nicolson only reaches its asymptotic order once the time step resolves
    # the kink in Omega'(t) at t = 0, hence the fairly small steps.
    errors = [np.max(np.abs(fd.solve(0.2, n, theta=theta)[1][-1] - reference)) for n in (400, 800, 1600)]
    observed = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    assert observed == pytest.approx(order, abs=0.15)
