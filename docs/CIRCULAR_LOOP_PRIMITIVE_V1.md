# Composable Circular Current Loop Primitive (`circular_current_loop` V1)

Adds `circular_current_loop` as a composable static vacuum magnetic source in `magnetic-field` (V1 probes, V2 magnetic forces, V3 crossed-field forces, V4 wire force per unit length), `lorentz-motion`, and `lorentz_view` (3D schematic ring + current-direction cue).

## Schema

```json
{
  "id": "coil_top",
  "type": "circular_current_loop",
  "center_m": [0.0, 0.0, 0.5],
  "normal": [0.0, 0.0, 1.0],
  "radius_m": 1.0,
  "current_A": 5.0
}
```

- `center_m`: finite 3-vector in metres (`|coord| <= 1e5`).
- `normal`: resolved nonzero 3-vector (`1e-8 <= |normal| <= 2e5`). Positive `current_A` circulates counterclockwise when viewed from the tip of `+normal` (right-hand rule, magnetic dipole moment $\mathbf{m} = I \pi R^2 \hat{\mathbf{n}}$).
- `radius_m`: `1e-8 <= radius_m <= 1e5` m (and resolved relative to `center_m`).
- `current_A`: `0.0` or `1e-6 <= |current_A| <= 1e4` A.

## Analytic Physics & Safeguards

- **Exact off-axis Biot–Savart**: in loop-centered cylindrical coordinates $(\rho, z)$ with $Q^2 = (R + \rho)^2 + z^2$, $\alpha^2 = (R - \rho)^2 + z^2$, and $m = 4 R \rho / Q^2$,
  $$B_z = \frac{\mu_0 I}{2\pi Q}\left[K(m) + \frac{R^2 - \rho^2 - z^2}{\alpha^2} E(m)\right], \qquad B_\rho = \frac{\mu_0 I z}{2\pi \rho Q}\left[-K(m) + \frac{R^2 + \rho^2 + z^2}{\alpha^2} E(m)\right],$$
  evaluated via adaptive-precision Decimal Arithmetic-Geometric Mean (AGM, `64 -> 128 -> 256 -> 512` digits) for all off-axis points ($\rho > 0$) and the exact rotational-symmetry formula on-axis ($\rho = 0$), with no near-axis or far-field series truncation. Severely cancelled multi-loop totals in `magnetic-field` are refined in high-precision Decimal (`128 -> 256` digits) or fail closed with `numerical_error`.
- **Filament singularity**: probes or trajectories on or numerically unresolved near the circular filament (checked against the 2D sum of coordinate-wise propagated float64 ULP bounds on radial and axial separation) report `domain_error` (`WireAxisError`), never a softened value.
- **Boundaries**: ideal infinitely thin steady DC filament in vacuum; no finite wire thickness, self-inductance, backreaction, or radiation.

## Example

See [examples/magnetic/helmholtz_coils_field.json](../examples/magnetic/helmholtz_coils_field.json) (Helmholtz pair separated by $d = R$, checking the exact midpoint field $B_z(0) = (4/5)^{3/2} \mu_0 I / R$ and vanishing first/second axial derivatives).
