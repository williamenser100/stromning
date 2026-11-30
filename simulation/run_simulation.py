"""Figures and animation for the flow between two porous cylinders.

Run ``python run_simulation.py`` to regenerate everything in ``output/``.
Use ``--skip-animation`` to produce only the figures.

Everything is shown in dimensionless form: radius r / R1, time t nu / R1**2 and
velocity u_theta / (Omega0 R1).  The flow is then set by three numbers: the
suction Reynolds number Re = U R1 / nu, the radius ratio R2 / R1, and the time
scale of the rotation history Omega(t).
"""

from __future__ import annotations

import argparse
import io
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap

from porous_couette import (
    Annulus,
    ExponentialStart,
    FiniteDifferenceSolver,
    Oscillation,
    SpectralSolution,
    StepStart,
)

OUTPUT = Path(__file__).parent / "output"

# -- base case ---------------------------------------------------------------
BASE = Annulus(Re=5.0, R1=1.0, R2=2.0, nu=1.0)
START_UP = ExponentialStart(omega0=1.0, tau=0.1)
REYNOLDS_NUMBERS = [0.0, 1.0, 2.0, 5.0, 10.0, 20.0]

# -- colours -----------------------------------------------------------------
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
BLUE = "#257de0"
ORANGE = "#f47230"
# One-hue ramp, light to dark, for ordered quantities (time, Reynolds number).
BLUE_RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e"]
FIELD_CMAP = LinearSegmentedColormap.from_list(
    "field", ["#f4f9ff", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"]
)
DIVERGING_CMAP = LinearSegmentedColormap.from_list(
    "diverging", ["#0e3d7e", "#257de0", "#9dc8f7", "#efefef", "#f5a3a3", "#ec4647", "#9c2223"]
)

LABEL_R = r"radius  $r\,/\,R_1$"
LABEL_T = r"time  $t\,\nu\,/\,R_1^2$"
LABEL_U = r"azimuthal velocity  $u_\theta\,/\,(\Omega_0 R_1)$"


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"],
            "font.size": 10,
            "mathtext.fontset": "stixsans",
            "text.color": INK,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 10,
            "axes.labelsize": 10,
            "axes.labelcolor": INK_SECONDARY,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": INK_SECONDARY,
            "ytick.color": INK_SECONDARY,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.minor.size": 0,
            "ytick.minor.size": 0,
            "lines.linewidth": 2.0,
            "lines.solid_capstyle": "round",
            "legend.frameon": False,
            "legend.fontsize": 9,
            "legend.labelcolor": INK_SECONDARY,
            "legend.title_fontsize": 9,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
        }
    )


def save(fig, name: str) -> None:
    OUTPUT.mkdir(exist_ok=True)
    for suffix in (".png", ".pdf"):
        fig.savefig(OUTPUT / f"{name}{suffix}")
    plt.close(fig)
    print(f"wrote {OUTPUT / name}.png")


def ramp(n: int) -> list[str]:
    """n colours from the blue ramp, light to dark."""
    if n > len(BLUE_RAMP):
        raise ValueError("more ordered series than ramp steps")
    start = len(BLUE_RAMP) - n
    return BLUE_RAMP[start:]


# ---------------------------------------------------------------------------
# Figure 1: start-up, series solution checked against finite differences
# ---------------------------------------------------------------------------
def figure_start_up() -> None:
    times = np.array([0.02, 0.05, 0.1, 0.2, 0.5])
    r = np.linspace(BASE.R1, BASE.R2, 400)
    series = SpectralSolution(BASE, START_UP, n_modes=400)
    u_series = series.u_theta(times, r)

    fd = FiniteDifferenceSolver(BASE, START_UP, n_r=400)
    t_fd, u_fd = fd.solve(t_end=0.5, n_steps=5000, store_every=100)
    rows = [int(np.argmin(np.abs(t_fd - t))) for t in times]
    assert np.allclose(t_fd[rows], times)
    marks = slice(16, -1, 32)

    fig, (ax, ax_t) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1.25, 1]})

    for colour, t, u, row in zip(ramp(len(times)), times, u_series, rows, strict=True):
        ax.plot(r, u, color=colour, label=f"{t:g}")
        ax.plot(fd.r[marks], u_fd[row][marks], "o", ms=5, mfc="white", mec=colour, mew=1.4)
    ax.plot(r, BASE.p(r), color=INK, lw=1.4, ls=(0, (4, 3)), label="steady state")
    ax.set(xlabel=LABEL_R, ylabel=LABEL_U, xlim=(BASE.R1, BASE.R2), ylim=(0, 1.02))
    ax.set_title(f"Start-up of the inner cylinder, Re = {BASE.Re:g}")
    legend = ax.legend(title=r"$t\,\nu\,/\,R_1^2$", loc="upper right", alignment="left")
    ax.add_artist(legend)
    ax.plot([], [], color=INK_SECONDARY, label="eigenfunction series")
    ax.plot([], [], "o", ms=5, mfc="white", mec=INK_SECONDARY, mew=1.4, label="finite differences")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[-2:], labels[-2:], loc="upper right", bbox_to_anchor=(0.72, 1.0))

    # Torque on the inner cylinder, from the wall shear rate.
    t = np.linspace(0.0, 0.6, 601)
    shear = SpectralSolution(BASE, START_UP, n_modes=6000).wall_shear_rate(t)
    torque = shear / (START_UP.omega0 * BASE.steady_wall_shear_rate())
    speed = START_UP.omega(t) / START_UP.omega0
    ax_t.plot(t, speed, color=BLUE)
    ax_t.plot(t, torque, color=ORANGE)
    ax_t.axhline(1.0, color=AXIS, lw=0.8, zorder=0)
    ax_t.annotate(r"rotation speed  $\Omega\,/\,\Omega_0$", (0.2, speed[200]), (0.26, 0.55),
                  color=INK, arrowprops={"arrowstyle": "-", "color": AXIS})  # fmt: skip
    ax_t.annotate("torque on inner cylinder\n(fraction of steady value)", (0.05, torque[50]), (0.10, 0.25),
                  color=INK, arrowprops={"arrowstyle": "-", "color": AXIS})  # fmt: skip
    ax_t.set(xlabel=LABEL_T, ylabel="fraction of final value", xlim=(0, 0.6), ylim=(0, 1.08))
    ax_t.set_title("Rotation speed and torque")

    fig.tight_layout(w_pad=3)
    save(fig, "fig1_start_up")


# ---------------------------------------------------------------------------
# Figure 2: accuracy of the numerical solution
# ---------------------------------------------------------------------------
def figure_convergence() -> None:
    t_end = 0.2
    fig, (ax_t, ax_r) = plt.subplots(1, 2, figsize=(11, 4.4))

    # (a) time step, on a grid fine enough that the time-stepping error dominates.
    n_r = 1600
    fd = FiniteDifferenceSolver(BASE, START_UP, n_r=n_r)
    exact = SpectralSolution(BASE, START_UP, n_modes=3000).u_theta(t_end, fd.r)[0]
    steps = np.array([10, 20, 40, 80, 160, 320, 640, 1280, 2560, 5120])
    dt = t_end / steps
    schemes = [("implicit Euler", 1.0, BLUE, "o"), ("Crank-Nicolson", 0.5, ORANGE, "s")]
    errors = {}
    for name, theta, colour, marker in schemes:
        errors[name] = np.array(
            [np.max(np.abs(fd.solve(t_end, int(n), theta=theta)[1][-1] - exact)) for n in steps]
        )
        ax_t.loglog(dt, errors[name], marker=marker, ms=6, color=colour, mec="white", mew=1.2, label=name)
    floor = errors["Crank-Nicolson"][-1]
    ax_t.axhline(floor, color=INK_SECONDARY, lw=1.0, ls=(0, (2, 3)))
    ax_t.text(
        dt[0], floor * 1.35, f"grid error, {n_r} intervals", color=INK_SECONDARY, ha="right", fontsize=9
    )

    guide = np.array([dt[2], dt[6]])
    ax_t.loglog(guide, 0.45 * errors["implicit Euler"][2] * guide / guide[0], color=AXIS, lw=1.2)
    ax_t.text(guide[1] * 0.9, 0.3 * errors["implicit Euler"][6], r"$\propto \Delta t$", color=INK_SECONDARY)
    guide = np.array([dt[0], dt[2]])
    ax_t.loglog(guide, 0.3 * errors["Crank-Nicolson"][0] * (guide / guide[0]) ** 2, color=AXIS, lw=1.2)
    ax_t.text(
        guide[1] * 1.15,
        0.12 * errors["Crank-Nicolson"][2],
        r"$\propto \Delta t^{2}$",
        color=INK_SECONDARY,
        ha="right",
    )
    ax_t.set(
        xlabel=r"time step  $\Delta t\,\nu\,/\,R_1^2$", ylabel=r"max error in $u_\theta\,/\,(\Omega_0 R_1)$"
    )
    ax_t.set_title(f"Error against the series solution at t = {t_end:g}")
    ax_t.legend(loc="upper left")

    # (b) grid spacing, with a time step small enough not to matter.
    intervals = np.array([25, 50, 100, 200, 400, 800, 1600])
    grid_errors = []
    for n in intervals:
        fd = FiniteDifferenceSolver(BASE, START_UP, n_r=int(n))
        exact = SpectralSolution(BASE, START_UP, n_modes=3000).u_theta(t_end, fd.r)[0]
        grid_errors.append(np.max(np.abs(fd.solve(t_end, 8000)[1][-1] - exact)))
    grid_errors = np.array(grid_errors)
    h = (BASE.R2 - BASE.R1) / intervals
    ax_r.loglog(h, grid_errors, marker="s", ms=6, color=ORANGE, mec="white", mew=1.2, label="Crank-Nicolson")
    guide = np.array([h[1], h[4]])
    ax_r.loglog(guide, 0.4 * grid_errors[1] * (guide / guide[0]) ** 2, color=AXIS, lw=1.2)
    ax_r.text(guide[1] * 1.1, 0.25 * grid_errors[4], r"$\propto \Delta r^{2}$", color=INK_SECONDARY)
    ax_r.set(xlabel=r"grid spacing  $\Delta r\,/\,R_1$", ylabel=r"max error in $u_\theta\,/\,(\Omega_0 R_1)$")
    ax_r.set_title("Error against the series solution, small time step")

    for ax in (ax_t, ax_r):
        ax.grid(True, which="major")
        ax.grid(False, which="minor")
    fig.tight_layout(w_pad=3)
    save(fig, "fig2_convergence")

    print("  time step      implicit Euler   Crank-Nicolson")
    for row in zip(dt, errors["implicit Euler"], errors["Crank-Nicolson"], strict=True):
        print("  {:.3e}      {:.3e}        {:.3e}".format(*row))


# ---------------------------------------------------------------------------
# Figure 3: effect of the suction Reynolds number
# ---------------------------------------------------------------------------
def settling_time(annulus: Annulus, tolerance: float = 0.05) -> float:
    """Time after an impulsive start at which the torque stays within 5 % of its steady value.

    An impulsive start is used so that the result is a property of the flow
    alone, not of how quickly the cylinder is spun up.
    """
    t = np.geomspace(1e-4, 3.0, 4000)
    solution = SpectralSolution(annulus, StepStart(), n_modes=3000)
    fraction = solution.wall_shear_rate(t) / annulus.steady_wall_shear_rate()
    outside = np.flatnonzero(np.abs(fraction - 1.0) > tolerance)
    return float(t[outside[-1] + 1])


def figure_reynolds_study() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
    ax_p, ax_m, ax_t = axes
    r = np.linspace(BASE.R1, BASE.R2, 400)

    for colour, Re in zip(ramp(len(REYNOLDS_NUMBERS)), REYNOLDS_NUMBERS, strict=True):
        ax_p.plot(r, Annulus(Re=Re).p(r), color=colour, label=f"{Re:g}")
    ax_p.set(xlabel=LABEL_R, ylabel=LABEL_U, xlim=(BASE.R1, BASE.R2), ylim=(0, 1.02))
    ax_p.set_title("Steady velocity profile")
    ax_p.legend(title="Re", loc="upper right", alignment="left")

    Re_fine = np.linspace(0.0, 20.0, 201)
    torque = np.array([-Annulus(Re=Re).steady_wall_shear_rate() for Re in Re_fine])
    ax_m.plot(Re_fine, torque, color=BLUE)
    ax_m.plot(Re_fine[40:], Re_fine[40:], color=INK, lw=1.2, ls=(0, (4, 3)))
    ax_m.annotate("two cylinders,\n" + r"$R_2 = 2R_1$", (5.0, torque[50]), (1.0, 12.0), color=INK,
                  arrowprops={"arrowstyle": "-", "color": AXIS})  # fmt: skip
    ax_m.annotate("single cylinder\n(exam problem): Re", (15.0, 15.0), (10.5, 5.0), color=INK,
                  arrowprops={"arrowstyle": "-", "color": AXIS})  # fmt: skip
    ax_m.set(xlabel=r"suction Reynolds number  $Re = U R_1 / \nu$",
             ylabel=r"steady torque  $|M|\,/\,(2\pi\mu\,\Omega_0 R_1^2)$", xlim=(0, 20), ylim=(0, 21),
             xticks=range(0, 21, 5), yticks=range(0, 21, 5))  # fmt: skip
    ax_t.set_xticks(range(0, 21, 5))
    ax_m.set_title("Torque needed to keep the cylinder turning")

    Re_coarse = np.arange(0.0, 20.5, 1.0)
    settle = np.array([settling_time(Annulus(Re=Re)) for Re in Re_coarse])
    slowest = np.array([1.0 / SpectralSolution(Annulus(Re=Re), START_UP, 3).decay_rates[0] for Re in Re_fine])
    ax_t.plot(Re_coarse, settle, color=BLUE, marker="o", ms=6, mec="white", mew=1.2)
    ax_t.plot(Re_fine, slowest, color=ORANGE)
    ax_t.annotate("torque within 5 % of\nits steady value", (6.0, settle[6]), (8.0, 0.2), color=INK,
                  arrowprops={"arrowstyle": "-", "color": AXIS})  # fmt: skip
    ax_t.annotate("slowest mode,\n" + r"$1/(\nu\lambda_1)$", (2.0, slowest[20]), (1.0, 0.03), color=INK,
                  arrowprops={"arrowstyle": "-", "color": AXIS})  # fmt: skip
    ax_t.set(
        xlabel=r"suction Reynolds number  $Re = U R_1 / \nu$", ylabel=LABEL_T, xlim=(0, 20), ylim=(0, 0.3)
    )
    ax_t.set_title("Response time after an impulsive start")

    fig.tight_layout(w_pad=2.5)
    save(fig, "fig3_reynolds_study")

    print("  Re      settling time   1/(nu lambda_1)   steady torque")
    for Re, ts in list(zip(Re_coarse, settle, strict=True))[::5]:
        a = Annulus(Re=Re)
        tau1 = 1.0 / SpectralSolution(a, START_UP, 3).decay_rates[0]
        print(f"  {Re:5.1f}   {ts:8.3f}        {tau1:8.4f}          {-a.steady_wall_shear_rate():8.3f}")


# ---------------------------------------------------------------------------
# Figure 4: oscillating inner cylinder
# ---------------------------------------------------------------------------
def figure_oscillation() -> None:
    period = 0.1
    drive = Oscillation(omega0=1.0, frequency=2.0 * np.pi / period)
    r = np.linspace(BASE.R1, BASE.R2, 300)
    # Late enough that the start-up transient has died out.
    t = np.linspace(20 * period, 22 * period, 401)

    fig, (ax_f, ax_e) = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.3, 1]})
    u = SpectralSolution(BASE, drive, n_modes=400).u_theta(t, r)
    mesh = ax_f.pcolormesh((t - t[0]) / period, r, u.T, cmap=DIVERGING_CMAP, vmin=-1, vmax=1, shading="gouraud",
                           rasterized=True)  # fmt: skip
    # Zero crossings; the outer wall itself (u = 0 there at all times) is left out.
    ax_f.contour(
        (t - t[0]) / period, r[:-3], u[:, :-3].T, levels=[0.0], colors=[INK_SECONDARY], linewidths=0.6
    )
    ax_f.grid(False)
    ax_f.set(xlabel="time in periods of the oscillation", ylabel=LABEL_R)
    ax_f.set_title(f"Oscillating inner cylinder, Re = {BASE.Re:g}")
    bar = fig.colorbar(mesh, ax=ax_f, pad=0.02)
    bar.set_label(r"$u_\theta\,/\,(\Omega_0 R_1)$", color=INK_SECONDARY)
    bar.outline.set_visible(False)

    for colour, Re in zip(ramp(len(REYNOLDS_NUMBERS)), REYNOLDS_NUMBERS, strict=True):
        u = SpectralSolution(Annulus(Re=Re), drive, n_modes=400).u_theta(t, r)
        ax_e.plot(r, np.max(np.abs(u), axis=0), color=colour, label=f"{Re:g}")
    ax_e.set(xlabel=LABEL_R, ylabel=r"amplitude of  $u_\theta\,/\,(\Omega_0 R_1)$",
             xlim=(BASE.R1, BASE.R2), ylim=(0, 1.02))  # fmt: skip
    ax_e.set_title("How far the oscillation reaches")
    ax_e.legend(title="Re", loc="upper right", alignment="left")

    fig.tight_layout(w_pad=3)
    save(fig, "fig4_oscillation")


# ---------------------------------------------------------------------------
# Animation of the start-up
# ---------------------------------------------------------------------------
class OpenCVWriter(animation.AbstractMovieWriter):
    """MP4 writer that uses OpenCV, for machines without a working ffmpeg."""

    def setup(self, fig, outfile, dpi=None):
        import cv2

        super().setup(fig, outfile, dpi)
        self._cv2 = cv2
        width, height = self.frame_size
        self._video = cv2.VideoWriter(
            str(outfile), cv2.VideoWriter_fourcc(*"avc1"), self.fps, (width, height)
        )
        if not self._video.isOpened():
            raise OSError("OpenCV could not open an H.264 video writer")

    def grab_frame(self, **savefig_kwargs):
        buffer = io.BytesIO()
        self.fig.savefig(buffer, format="rgba", dpi=self.dpi, **savefig_kwargs)
        width, height = self.frame_size
        rgba = np.frombuffer(buffer.getvalue(), dtype=np.uint8).reshape(height, width, 4)
        self._video.write(self._cv2.cvtColor(rgba, self._cv2.COLOR_RGBA2BGR))

    def finish(self):
        self._video.release()


def ffmpeg_works() -> bool:
    try:
        return subprocess.run(["ffmpeg", "-version"], capture_output=True, check=False).returncode == 0
    except OSError:
        return False


def save_mp4(movie: animation.Animation, path: Path, fps: int, dpi: int) -> None:
    """Write an MP4 with ffmpeg, or with OpenCV when ffmpeg is missing or broken."""
    if ffmpeg_works():
        writer = animation.FFMpegWriter(fps=fps, bitrate=2400)
    else:
        print("  ffmpeg is not usable here, encoding with OpenCV instead")
        writer = OpenCVWriter(fps=fps)
    with plt.rc_context({"savefig.bbox": "standard"}):  # movie frames need a fixed size
        movie.save(path, writer=writer, dpi=dpi)
    print(f"wrote {path}")


def animate_start_up(
    rotation_number: float = 30.0, t_end: float = 0.8, fps: int = 30, still_only: bool = False
) -> None:
    """Top view of the annulus with tracer particles, next to the velocity profile.

    rotation_number = Omega0 R1**2 / nu sets how far the tracers are carried
    round; the scaled profile u_theta / (Omega0 R1) does not depend on it.
    """
    a = BASE
    drive = ExponentialStart(omega0=rotation_number * a.nu / a.R1**2, tau=START_UP.tau)
    n_frames = round(t_end * fps * 10)  # 10 s of video per unit of dimensionless time
    sub_steps = 4
    t_fine = np.linspace(0.0, t_end, n_frames * sub_steps + 1)
    r_grid = np.linspace(a.R1, a.R2, 240)
    u_fine = SpectralSolution(a, drive, n_modes=400).u_theta(t_fine, r_grid)
    scale = drive.omega0 * a.R1

    # Tracers: r**2 decreases linearly in time (exact), theta is advanced with the midpoint rule.
    rng = np.random.default_rng(1)
    n_tracers, trail = 260, 7
    r_sq = rng.uniform(a.R1**2, a.R2**2, n_tracers)
    theta = rng.uniform(0.0, 2.0 * np.pi, n_tracers)
    sink_rate = 2.0 * a.U * a.R1
    dt = t_fine[1] - t_fine[0]
    history = np.empty((n_frames + 1, n_tracers, 2))
    fresh = np.zeros((n_frames + 1, n_tracers), dtype=bool)
    history[0] = np.column_stack((np.sqrt(r_sq), theta))
    for frame in range(n_frames):
        for sub in range(sub_steps):
            i = frame * sub_steps + sub
            r_mid = np.sqrt(np.maximum(r_sq - 0.5 * sink_rate * dt, a.R1**2))
            u_mid = 0.5 * (np.interp(r_mid, r_grid, u_fine[i]) + np.interp(r_mid, r_grid, u_fine[i + 1]))
            theta = theta + dt * u_mid / r_mid
            r_sq = r_sq - sink_rate * dt
            absorbed = r_sq < a.R1**2
            # Re-enter through the outer wall; the uniform inflow keeps the density uniform.
            r_sq[absorbed] += a.R2**2 - a.R1**2
            theta[absorbed] = rng.uniform(0.0, 2.0 * np.pi, np.count_nonzero(absorbed))
            fresh[frame + 1] |= absorbed
        history[frame + 1] = np.column_stack((np.sqrt(r_sq), theta))
    angle = np.concatenate(
        ([0.0], np.cumsum(0.5 * dt * (drive.omega(t_fine[1:]) + drive.omega(t_fine[:-1]))))
    )

    fig = plt.figure(figsize=(11, 5.4))
    grid = fig.add_gridspec(2, 2, width_ratios=[1, 1.05], height_ratios=[2.6, 1], hspace=0.5, wspace=0.22,
                            left=0.03, right=0.97, top=0.9, bottom=0.11)  # fmt: skip
    ax_top = fig.add_subplot(grid[:, 0], projection="polar")
    ax_u = fig.add_subplot(grid[0, 1])
    ax_w = fig.add_subplot(grid[1, 1])

    # Polar field: one ring of cells per radius, the same at every angle.
    phi = np.linspace(0.0, 2.0 * np.pi, 91)
    mesh = ax_top.pcolormesh(phi, r_grid, np.zeros((r_grid.size - 1, phi.size - 1)), cmap=FIELD_CMAP,
                             vmin=0.0, vmax=1.0, shading="flat", rasterized=True)  # fmt: skip
    ax_top.fill_between(phi, 0.0, a.R1, color="#d9d9d9", zorder=3)
    for radius in (a.R1, a.R2):
        ax_top.plot(phi, np.full_like(phi, radius), color=INK, lw=1.6, ls=(0, (1.5, 1.5)), zorder=4)
    (spoke,) = ax_top.plot([0.0, 0.0], [0.0, a.R1], color=INK, lw=2.0, zorder=5)
    (spoke_tip,) = ax_top.plot([0.0], [0.72 * a.R1], "o", color=INK, ms=6, zorder=5)
    tails = LineCollection(
        [], colors=ORANGE, linewidths=1.3, alpha=0.75, zorder=6, transform=ax_top.transData
    )
    ax_top.add_collection(tails)
    (heads,) = ax_top.plot([], [], "o", color=ORANGE, ms=3.2, mec="none", zorder=7)
    ax_top.set(ylim=(0, a.R2 * 1.02), xticks=[], yticks=[])
    ax_top.grid(False)
    ax_top.spines["polar"].set_visible(False)
    ax_top.set_title(f"Top view, Re = {a.Re:g}", loc="left")
    bar = fig.colorbar(mesh, ax=ax_top, orientation="horizontal", fraction=0.04, pad=0.03, shrink=0.6)
    bar.set_label(r"$u_\theta\,/\,(\Omega_0 R_1)$", color=INK_SECONDARY)
    bar.outline.set_visible(False)

    ax_u.plot(r_grid, a.p(r_grid), color=INK, lw=1.4, ls=(0, (4, 3)))
    ax_u.text(1.32, float(a.p(1.32)) + 0.07, "steady state", color=INK_SECONDARY)
    (profile,) = ax_u.plot([], [], color=BLUE, lw=2.4)
    clock = ax_u.text(0.98, 0.93, "", transform=ax_u.transAxes, ha="right", color=INK)
    ax_u.set(xlabel=LABEL_R, ylabel=r"$u_\theta\,/\,(\Omega_0 R_1)$", xlim=(a.R1, a.R2), ylim=(0, 1.02))
    ax_u.set_title("Velocity profile")

    ax_w.plot(t_fine, drive.omega(t_fine) / drive.omega0, color=AXIS, lw=2.0)
    (speed_line,) = ax_w.plot([], [], color=BLUE, lw=2.4)
    (speed_dot,) = ax_w.plot([], [], "o", color=BLUE, ms=7, mec="white", mew=1.5)
    ax_w.set(
        xlabel=LABEL_T, ylabel=r"$\Omega\,/\,\Omega_0$", xlim=(0, t_end), ylim=(0, 1.1), yticks=[0, 0.5, 1]
    )

    def draw(frame: int):
        i = frame * sub_steps
        u = u_fine[i] / scale
        mesh.set_array(np.repeat(0.5 * (u[:-1] + u[1:]), phi.size - 1))
        spoke.set_data([angle[i], angle[i]], [0.0, a.R1])
        spoke_tip.set_data([angle[i]], [0.72 * a.R1])

        first = max(frame - trail, 0)
        segments = []
        for j in range(n_tracers):
            # A tracer that re-entered at the outer wall starts a new trail.
            resets = np.flatnonzero(fresh[first + 1 : frame + 1, j])
            start = first if resets.size == 0 else first + 1 + resets[-1]
            if frame > start:
                segments.append(history[start : frame + 1, j, ::-1])
        tails.set_segments(segments)
        heads.set_data(history[frame, :, 1], history[frame, :, 0])

        profile.set_data(r_grid, u)
        clock.set_text(rf"$t\,\nu/R_1^2$ = {t_fine[i]:.2f}")
        speed_line.set_data(t_fine[: i + 1], drive.omega(t_fine[: i + 1]) / drive.omega0)
        speed_dot.set_data([t_fine[i]], [drive.omega(t_fine[i]) / drive.omega0])
        return mesh, spoke, spoke_tip, tails, heads, profile, clock, speed_line, speed_dot

    OUTPUT.mkdir(exist_ok=True)
    draw(n_frames // 4)
    fig.savefig(OUTPUT / "start_up_frame.png", bbox_inches=None)
    print(f"wrote {OUTPUT / 'start_up_frame.png'}")
    if still_only:
        plt.close(fig)
        return

    movie = animation.FuncAnimation(fig, draw, frames=n_frames + 1, blit=False)
    save_mp4(movie, OUTPUT / "start_up.mp4", fps=fps, dpi=160)
    # The GIF uses every second frame to keep the file small.
    gif = animation.FuncAnimation(fig, draw, frames=range(0, n_frames + 1, 2), blit=False)
    with plt.rc_context({"savefig.bbox": "standard"}):
        gif.save(OUTPUT / "start_up.gif", writer=animation.PillowWriter(fps=fps // 2), dpi=80)
    print(f"wrote {OUTPUT / 'start_up.gif'}")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--skip-animation", action="store_true")
    args = parser.parse_args()

    apply_style()
    figure_start_up()
    figure_convergence()
    figure_reynolds_study()
    figure_oscillation()
    if not args.skip_animation:
        animate_start_up()


if __name__ == "__main__":
    main()
