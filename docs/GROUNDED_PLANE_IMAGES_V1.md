# Grounded conducting plane — composable method of images (V1)

Run the [two-charge grounded plane example](../examples/conductors/grounded_plane_charges.json) with:

```sh
python -m emfeeld grounded-plane examples/conductors/grounded_plane_charges.json
```

This is a **JEE-first analytic conductor capability** (Issue #42): it composes the exact method-of-images solution over an arbitrary nonempty set of prescribed static free point charges strictly inside the physical vacuum half-space ($s = (\mathbf{r} - \mathbf{p}_0)\cdot \hat{\mathbf{n}} > 0$) of an infinite ideal grounded conducting plane ($V = 0$). There is no PDE, BEM, or FEM mesh solver.

## Schema
Model version 1 uses kind `grounded_conducting_plane` with:
- Required top-level keys: `model_version` (`1`), `kind` (`"grounded_conducting_plane"`), `plane` (`{"origin_m": [x,y,z], "normal": [nx,ny,nz]}`), `free_charges` (nonempty array of `{"id", "position_m", "charge_C"}` with every charge strictly at $s > 0$).
- Optional top-level arrays (at least one must be nonempty):
  - `probes`: `[{"id", "position_m"}]` — field $\mathbf{E}$ (N/C) and potential $V$ (V) in either the physical half-space ($s > 0$) or conductor interior ($s < 0$).
  - `surface_probes`: `[{"id", "position_m"}]` — points lying on the conducting plane ($s = 0$); reports induced surface charge density $\sigma$ ($\text{C/m}^2$), vacuum-side limiting field $\mathbf{E}(0^+) = (\sigma/\varepsilon_0)\hat{\mathbf{n}}$, and $V_{\text{surface}} = 0$.
  - `charge_force_observations`: `[{"id", "charge_id"}]` — electrostatic force on a named free charge, decomposed into `induced_force_N` (from induced surface charge on the plane), `other_free_charges_force_N`, and `total_force_N`.

## Physics and boundaries
- **Equilibrium inside the conductor ($s < 0$):** $\mathbf{E} = \mathbf{0}$ and $V = 0$ identically. Mirrored opposite-sign image charges are a **mathematical boundary-value construction valid only for $s > 0$**; they never represent physical charges inside the metal.
- **Conducting surface ($s = 0$):** $V = 0$ everywhere on the plane. General field `probes` placed on or unresolved near $s = 0$ report `domain_error` for $\mathbf{E}$ (discontinuous across the surface charge sheet) while preserving `V_V = 0.0`; use `surface_probes` for $\sigma$ and $\mathbf{E}(0^+)$.
- **Induced surface density & total charge:**
  $$\sigma(\mathbf{p}) = -\frac{1}{2\pi}\sum_{i=1}^N \frac{q_i\, d_i}{|\mathbf{p} - \mathbf{r}_i|^3}, \qquad Q_{\text{induced}} = -\sum_{i=1}^N q_i.$$
- **Half-space assembly energy:** `system_interaction_energy` computes
  $$U_{\text{system}} = \frac{1}{2}\sum_{i=1}^N q_i V_{\text{images}}(\mathbf{r}_i) + \sum_{1 \le i < j \le N} \frac{q_i q_j}{4\pi\varepsilon_0 |\mathbf{r}_i - \mathbf{r}_j|},$$
  retaining the exact half-space factor of $\tfrac{1}{2}$ on image interactions (for one charge $q$ at height $d$, $U = -\frac{q^2}{16\pi\varepsilon_0 d}$ and $\mathbf{F} = -\frac{q^2}{16\pi\varepsilon_0 d^2}\hat{\mathbf{n}}$).
- **Exact arithmetic:** Plane reflections use exact rational `Fraction` arithmetic (no normal-vector rounding error even for non-unit oblique normals); square roots and superpositions use adaptive-precision `Decimal` (64 to 720 digits) summed exactly in `Fraction` for order-independent cancellation safety, with overflow, unresolved-cancellation, and 8-ULP subnormal precision-loss checks.
- **Exclusions:** Finite/curved/isolated/charged plates, dielectrics, moving charges, and general boundary-value problems are out of scope.
