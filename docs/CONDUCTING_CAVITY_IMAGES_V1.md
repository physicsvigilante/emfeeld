# Composable Spherical Conducting Cavity (Kelvin Method of Images V1)

`python -m emfeeld conducting-cavity MODEL.json [--output NEW_REPORT.json]`

Evaluates the exact analytic electrostatic field, potential, inner/outer surface charge densities, total inner/outer induced charges, conductor potential, per-charge forces, cavity interaction energy, and outer field energy for an arbitrary superposition of static free point charges strictly inside a spherical cavity ($r < R_{\text{in}}$) within a concentric ideal conducting spherical shell ($R_{\text{in}} < r < R_{\text{out}}$, no external free charges).

## Boundary conditions (explicitly distinguished)

- **`grounded`** ($V_{\text{conductor}} = 0$): $Q_{\text{inner}} = -\sum_i q_i$, $Q_{\text{outer}} = 0$, complete electrostatic shielding ($\mathbf{E} = \mathbf{0}, V = 0$ for $r > R_{\text{out}}$). `net_conductor_charge_C` must not be supplied.
- **`isolated_neutral`** ($Q_{\text{cond}} = 0$): $Q_{\text{inner}} = -\sum_i q_i$, $Q_{\text{outer}} = +\sum_i q_i$ uniformly distributed on $r = R_{\text{out}}$, $V_{\text{conductor}} = Q_{\text{outer}} / (4\pi\varepsilon_0 R_{\text{out}})$. Exterior field ($r > R_{\text{out}}$) equals a point charge $Q_{\text{outer}}$ at $\mathbf{c}$, independent of cavity charge positions. `net_conductor_charge_C` must not be supplied.
- **`isolated_charged`** (prescribed `net_conductor_charge_C` $= Q_{\text{cond}}$): $Q_{\text{inner}} = -\sum_i q_i$, $Q_{\text{outer}} = Q_{\text{cond}} + \sum_i q_i$ uniformly on $r = R_{\text{out}}$, $V_{\text{conductor}} = Q_{\text{outer}} / (4\pi\varepsilon_0 R_{\text{out}})$.

## Physical domains and safeguards

- **Cavity interior ($r < R_{\text{in}}$)**: each off-center free charge $q_i$ at $\mathbf{r}_i$ ($0 < d_i < R_{\text{in}}$) induces a mathematical Kelvin exterior image $q_i' = -q_i R_{\text{in}} / d_i$ at $\mathbf{r}_i' = \mathbf{c} + (R_{\text{in}}^2 / d_i^2)(\mathbf{r}_i - \mathbf{c})$. A centered charge ($d_i = 0$) contributes zero image field and exact constant image potential $-q_i / (4\pi\varepsilon_0 R_{\text{in}})$. Potential inside the cavity includes the constant shell offset $V_{\text{conductor}}$.
- **Conductor wall ($R_{\text{in}} < r < R_{\text{out}}$)**: $\mathbf{E} = \mathbf{0}$ and $V = V_{\text{conductor}}$ (electrostatic equilibrium). Mathematical images are never physical charges.
- **Physical exterior ($r > R_{\text{out}}$)**: exact spherical field of $Q_{\text{outer}}$ at $\mathbf{c}$ (identically zero for `grounded`).
- **Inner & outer surfaces ($r = R_{\text{in}}, R_{\text{out}}$)**:
  - General `probes` on or unresolved near either surface report `status: "domain_error"` with `E_N_C: null` and `V_V: V_conductor`.
  - Dedicated `surface_probes` declare `"surface": "inner" | "outer"`, validated by coordinate-wise radial ULP + `1e-9 * R` membership bounds (and near-charge conditioning on the inner surface), reporting exact $\sigma_{\text{in}}(\mathbf{p}) = -\sum_i \frac{q_i (R_{\text{in}}^2 - d_i^2)}{4\pi R_{\text{in}} |\mathbf{p} - \mathbf{r}_i|^3}$ (with cavity-side $\mathbf{E}(R_{\text{in}}^-) = (\sigma_{\text{in}} / \varepsilon_0)(-\hat{\mathbf{r}})$) and uniform $\sigma_{\text{out}} = \frac{Q_{\text{outer}}}{4\pi R_{\text{out}}^2}$ (with exterior-side $\mathbf{E}(R_{\text{out}}^+) = (\sigma_{\text{out}} / \varepsilon_0)(+\hat{\mathbf{r}})$).
- **Boundaries**: static prescribed free point charges strictly inside $r < R_{\text{in}}$, concentric spherical shell, no external free charges, no general PDE/BEM/FEM solver.

## Example

See [examples/conductors/conducting_cavity_charges.json](../examples/conductors/conducting_cavity_charges.json).
