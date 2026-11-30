# Simulation: flow between two porous cylinders

Simulation of the solution in `../sem3_losning.tex` (Sem 3, SG1218, Problem A).
The inner cylinder (radius R1) rotates with angular velocity Ω(t), the outer cylinder (radius R2) is at rest, and fluid is sucked radially inwards with `u_r = -U R1 / r`.

## Run it

```
python run_simulation.py                    # all figures and the animation, about 1.5 min
python run_simulation.py --skip-animation   # figures only, about 30 s
python -m pytest                            # checks of the derivation and of both solvers
```

Requires `numpy`, `scipy` and `matplotlib`.
The MP4 is written with `ffmpeg` if it works, otherwise with OpenCV (`cv2`).

## Files

- `porous_couette.py` - the model.
  `SpectralSolution` is the eigenfunction series from the hand-written solution.
  `FiniteDifferenceSolver` solves the same PDE directly (central differences in r, implicit Euler or Crank-Nicolson in t) and is used to check the series.
- `run_simulation.py` - produces everything in `output/`.
- `test_porous_couette.py` - tests.

## Output

- `fig1_start_up` - velocity profiles during start-up, series (lines) against finite differences (markers), and the torque on the inner cylinder.
- `fig2_convergence` - error of the numerical solution against the series when the time step and the grid spacing are varied.
- `fig3_reynolds_study` - parameter study in the suction Reynolds number Re = U R1 / ν.
- `fig4_oscillation` - oscillating inner cylinder, Ω(t) = Ω0 sin(ωt).
- `start_up.mp4`, `start_up.gif` - animation of the start-up with tracer particles.

## Scaling

Everything is plotted in dimensionless form: radius r / R1, time t ν / R1², velocity u_θ / (Ω0 R1).
The base case is Re = 5, R2 = 2 R1 and Ω(t) = Ω0 (1 - exp(-t/τ)) with τ ν / R1² = 0.1, set at the top of `run_simulation.py`.
To use physical values, pass `R1`, `R2` and `nu` to `Annulus`.
The scaled velocity does not depend on Ω0, because the equation for u_θ is linear.
Ω0 only matters for how far the tracers in the animation are carried round (`rotation_number` in `animate_start_up`).

## Assumptions

- The fluid is at rest at t = 0.
- The flow stays laminar and axisymmetric, with no variation along the axis.
  Real flow between rotating cylinders becomes unstable (Taylor vortices) when the rotation is fast enough, which this model cannot show.
- The suction is steady and the same through both walls, so that `u_r r` is constant.
