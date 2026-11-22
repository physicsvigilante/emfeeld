# Finite straight wire segment magnetic source (`finite_straight_wire_segment`)

Run the [square current loop example](../examples/magnetic/square_loop_field.json) (four composed `finite_straight_wire_segment` sources, zero bespoke loop solver) with:

```sh
python -m emfeeld magnetic-field examples/magnetic/square_loop_field.json
```

## Schema and composability
`finite_straight_wire_segment` is a first-class static magnetic source registered in `SOURCE_TYPES`. It composes seamlessly across `magnetic-field` V1 (probes), V2 (magnetic force on test charges), V3 (crossed E+B forces), V4 (external field on a named infinite straight wire), `lorentz-motion` (nonrelativistic test-charge trajectories), and `lorentz_view` (schematic 3D cues).

Required keys:
- `id`: unique identifier matching the standard ID pattern.
- `type`: `"finite_straight_wire_segment"`.
- `start_m`: finite 3-vector in metres within ±1e5 m.
- `end_m`: finite 3-vector in metres within ±1e5 m; `end_m - start_m` must define a resolved nonzero segment (length at least `max(1e-8 m, 64 * ulp(1) * (|start_m| + |end_m|))`).
- `current_A`: signed DC current in amperes (positive from `start_m` toward `end_m`), either `0` or magnitude `1e-6..1e4 A`.

## Physics and numerical boundaries
For a straight filament from $\mathbf{a}$ (`start_m`) to $\mathbf{b}$ (`end_m`) with $\mathbf{L} = \mathbf{b} - \mathbf{a}$, $\mathbf{r}_1 = \mathbf{p} - \mathbf{a}$, and $\mathbf{r}_2 = \mathbf{p} - \mathbf{b}$, the static vacuum Biot–Savart contribution is evaluated via the cancellation-free Hanson–Hirshman form:

$$\mathbf{B}(\mathbf{p}) = \frac{\mu_0 I}{4\pi} \frac{(r_1 + r_2)\,(\mathbf{L} \times \mathbf{r}_1)}{r_1 r_2 \,(r_1 r_2 + \mathbf{r}_1 \cdot \mathbf{r}_2)}$$

using exact `Fraction` displacements and 64-digit `Decimal` square roots (with conjugate reformulation when $\mathbf{r}_1 \cdot \mathbf{r}_2 < 0$).

- **Steady-current continuity caveat:** A single open finite DC segment does not satisfy $\nabla \cdot \mathbf{J} = 0$ at its endpoints; it represents one straight segment's Biot–Savart contribution. Compose segments into a closed polygonal circuit (e.g. a square or rectangular loop) for a physically closed DC current path.
- **Collinear extension vs. on-segment singularity:** Points strictly on the collinear line *outside* the closed segment $[\mathbf{a}, \mathbf{b}]$ have well-defined exact zero field `[0.0, 0.0, 0.0]`. Points on or numerically unresolved near the closed segment (interior or endpoints) raise `WireAxisError` (`domain_error`) when `current_A != 0`.
- **Zero current:** `current_A == 0` yields `[0.0, 0.0, 0.0]` everywhere in domain.
