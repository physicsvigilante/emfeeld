# Named-Model Workflow Support for `static_magnetic_field` and `lorentz_motion` (V1)

Extends the existing immutable named-model workflow (`emfeeld.model_revisions`, `emfeeld.model_runs`, `emfeeld.structural_revisions`, `emfeeld.particle_revisions`, `emfeeld.atomic_revisions`, and `emfeeld.model_cli`) to support `static_magnetic_field` (`model_version: 1`) and `lorentz_motion` (`model_version: 1`) models without creating a second store or solver.

## Physical & Architectural Invariants

- **Same immutable store:** Uses `model_format: 1`, exact-parent SHA-256 references, append-only revision/proposal directories, `output_safety.protect_saved_evidence`, and strict JSON float64 representability (`finite_float`).
- **Authoritative backends unchanged:**
  - `static_magnetic_field` snapshots validate and execute exclusively through `emfeeld.magnetic_probes`.
  - `lorentz_motion` snapshots validate and execute exclusively through `emfeeld.lorentz_dynamics` and render recorded trajectories exclusively through `emfeeld.lorentz_presentation` + `emfeeld.lorentz_view` without re-integrating.
- **No gauge shifts or mixed coupling:**
  - `origin_m` is editable on `infinite_straight_wire` (a physical wire-axis point), never on electric `uniform` sources inside `lorentz_motion` (which would shift the electric potential gauge).
  - Discontinuous electric `shell` and `plane` sources remain refused in `lorentz_motion` during import and structural edits.
  - `static_magnetic_field` models forbid test particles and trajectory analyses.
- **Explicit ID binding at import:**
  - `static_magnetic_field` import requires `assignment.source_ids` to match the exact ordered source IDs of the source packet and `assignment.particle_ids == []`.
  - `lorentz_motion` import requires `assignment.source_ids` to match `[magnetic_sources ids] + [electric_sources ids]` and `assignment.particle_ids` to match `[particles ids]`.

## Supported Operations

| Domain (`kind`) | Analysis Modes | Observations | Revisions | Recorded View (`model view` / `model apply --render`) |
|---|---|---|---|---|
| `static_magnetic_field` | `static` | `magnetic_field` (`id`, `type`, `position_m`) | V1 property edits, V2 `add_source`/`remove_source`, V3 atomic edits | Unavailable (`render_ready: false`) |
| `lorentz_motion` | `trajectory` | `trajectory_sample` (`id`, `type`, `particle_id`, `quantity`, `sample_index`) | V1 property edits, V2 `add_source`/`remove_source`/`add_particle`/`remove_particle`, V3 atomic edits | Supported via recorded `lorentz_view` (no re-solve) |

`lorentz_motion` `trajectory_sample` quantities and SI units: `position` (`m`), `velocity` (`m/s`), `speed` (`m/s`), `kinetic_energy` (`J`), `potential_energy` (`J`), `total_energy` (`J`).

## Comparison & Integrity Semantics

- `inspect_run` verifies `integrity.json`, exact input hashes, re-lowered `native/packet.json` and `mapping.json`, `report.input_sha256 == sha256(native/packet.json)`, and (for `lorentz_motion`) exact correspondence between `native/observations.json` and `native/result.json`.
- `compare_runs` requires the same root model lineage, identical `kind`, and identical `investigation.observations`. Differences are signed `variant_minus_baseline` (`right - left`). Unavailable/error statuses and mismatched sample times are preserved explicitly and never coerced to zero.
- Global partial status is preserved when any probe fails, any trajectory fails, or any trajectory exceeds `analysis.checks.max_normalized_energy_drift`.

## Scope Boundaries (Out of Scope for V1)

- `sweeps`, `scenario_comparisons`, and `scenario_ensembles` remain bounded to `electric` and `gravity` models in this slice.
- `static_magnetic_field` `model_version` 2/3/4 (force observations, wire forces, mixed static EM) and dedicated conductor-domain image solvers (`grounded_conducting_plane`, `conducting_sphere`, `conducting_cavity`) remain standalone commands.
