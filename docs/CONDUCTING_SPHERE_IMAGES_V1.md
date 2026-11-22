# Composable Conducting Sphere (Kelvin Method of Images V1)

`python -m emfeeld conducting-sphere MODEL.json [--output NEW_REPORT.json]`

Evaluates the exact analytic electrostatic field, potential, induced surface charge density, total surface charge, sphere potential, per-charge forces, and system interaction energy for an arbitrary superposition of static free point charges strictly outside an ideal conducting sphere ($r > R$).

## Boundary conditions (explicitly distinguished)

- **`grounded`** ($V_{\text{sphere}} = 0$): each external free charge $q_i$ at $\mathbf{r}_i$ ($d_i = |\mathbf{r}_i - \mathbf{c}| > R$) induces a mathematical Kelvin image $q_i' = -q_i R / d_i$ at $\mathbf{r}_i' = \mathbf{c} + (R^2 / d_i^2)(\mathbf{r}_i - \mathbf{c})$. Total surface charge is $Q_{\text{surface}} = \sum_i q_i'$. `net_charge_C` must not be supplied.
- **`isolated_neutral`** ($Q_{\text{net}} = 0$): adds a mathematical central image $q_0 = -\sum_i q_i'$ at $\mathbf{c}$ so the total surface charge is conserved at $0$ and the sphere floats to $V_{\text{sphere}} = q_0 / (4\pi\varepsilon_0 R)$. `net_charge_C` must not be supplied.
- **`isolated_charged`** (prescribed `net_charge_C` $= Q_{\text{net}}$): adds a mathematical central image $q_0 = Q_{\text{net}} - \sum_i q_i'$ at $\mathbf{c}$ so the total surface charge is $Q_{\text{net}}$ and $V_{\text{sphere}} = q_0 / (4\pi\varepsilon_0 R)$.

## Physical domains and safeguards

- **Physical exterior ($r > R$)**: $\mathbf{E}(\mathbf{p})$ and $V(\mathbf{p})$ equal the exact superposition of all free charges, their Kelvin images, and (for isolated spheres) the central image $q_0$.
- **Conductor interior ($r < R$)**: $\mathbf{E} = \mathbf{0}$ and $V = V_{\text{sphere}}$ (electrostatic equilibrium). Mathematical images are a boundary-value construction valid only for $r > R$; they do not exist physically inside the metal.
- **Conducting surface ($r = R$)**:
  - General `probes` on or unresolved near $r = R$ report `status: "domain_error"` with `E_N_C: null` and `V_V: V_sphere`.
  - Dedicated `surface_probes` (validated to lie on $r = R$) report exact surface charge density
    $$\sigma(\mathbf{p}) = \frac{q_0}{4\pi R^2} - \sum_i \frac{q_i (d_i^2 - R^2)}{4\pi R |\mathbf{p} - \mathbf{r}_i|^3}$$
    and vacuum-side normal field $\mathbf{E}(R^+) = (\sigma / \varepsilon_0)\,\hat{\mathbf{n}}_{\text{out}}$.
- **Interaction energy**: `system_interaction_energy` is the exact external work required to bring all free charges from infinity to their positions in the presence of the sphere ($\mathbf{F}_i = -\nabla_{\mathbf{r}_i} U_{\text{interaction}}$ and $U_{\text{interaction}} \to 0$ as free charges go to infinity), excluding the constant isolated-sphere self-energy `isolated_sphere_self_energy_J` $= k Q_{\text{net}}^2 / (2 R)$.
- **Boundaries**: static prescribed free point charges only; no polarizable dielectrics, moving charges, radiation, or general PDE/BEM/FEM solver.

## Example

See [examples/conductors/conducting_sphere_charges.json](../examples/conductors/conducting_sphere_charges.json).
