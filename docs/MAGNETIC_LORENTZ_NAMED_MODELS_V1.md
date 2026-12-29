# Named-Model Workflow Support for `static_magnetic_field`, `static_electromagnetic_field`, and `lorentz_motion` (V1)

Extends the existing immutable named-model workflow (`emfeeld.model_revisions`, `emfeeld.model_runs`, `emfeeld.structural_revisions`, `emfeeld.particle_revisions`, `emfeeld.atomic_revisions`, `emfeeld.sweeps`, and `emfeeld.model_cli`) to support `static_magnetic_field` (`model_version` 1/2/4 imports), `static_electromagnetic_field` (`model_version` 3 imports), and `lorentz_motion` (`model_version` 1) models without creating a second store or solver.

## Physical & Architectural Invariants

- **Same immutable store:** Uses `model_format: 1`, exact-parent SHA-256 references, append-only revision/proposal directories, `output_safety.protect_saved_evidence`, and strict JSON float64 representability (`finite_float`).
- **Authoritative backends unchanged:**
  - `static_magnetic_field` snapshots validate and execute exclusively through `emfeeld.magnetic_probes` (V1 `magnetic_field`, V2 `magnetic_force`, V4 `wire_force_per_length`).
  - `static_electromagnetic_field` snapshots validate and execute exclusively through `emfeeld.magnetic_probes` (V3 `electromagnetic_force`, V1/V2 `magnetic_field`/`magnetic_force`, V4 `wire_force_per_length`) and `emfeeld.observations.run_packet` (`electric_field`).
  - `lorentz_motion` snapshots validate and execute exclusively through `emfeeld.lorentz_dynamics` and render recorded trajectories exclusively through `emfeeld.lorentz_presentation` + `emfeeld.lorentz_view` without re-integrating.
- **No gauge shifts or mixed coupling:**
  - `origin_m` is editable on `infinite_straight_wire` (a physical wire-axis point), never on electric `uniform` sources (and `reference_radius_m` is never editable on electric `line` sources).
  - Discontinuous electric `shell` and `plane` sources remain refused in `lorentz_motion` during import and structural edits, while remaining admitted for static-only `static_electromagnetic_field` models.
  - `static_magnetic_field` and `static_electromagnetic_field` models forbid test particles and trajectory analyses. `static_electromagnetic_field` snapshots must retain at least one magnetic source and at least one electric source.
- **Explicit ID binding at import:**
  - `static_magnetic_field` import (V1/V2/V4 source packets) requires `assignment.source_ids` to match the exact ordered source IDs of `sources` and `assignment.particle_ids == []`.
  - `static_electromagnetic_field` import (V3 source packets) requires `assignment.source_ids` to match `[sources ids] + [electric_sources ids]` and `assignment.particle_ids == []`.
  - `lorentz_motion` import requires `assignment.source_ids` to match `[magnetic_sources ids] + [electric_sources ids]` and `assignment.particle_ids` to match `[particles ids]`.

## Supported Operations

| Domain (`kind`) | Analysis Modes | Observations | Revisions | Bounded Sweeps (`python -m emfeeld.sweeps`) | Recorded View (`model view` / `model apply --render`) |
|---|---|---|---|---|---|
| `static_magnetic_field` | `static` | `magnetic_field` (`T`), `magnetic_force` (`N`, V2), `wire_force_per_length` (`N/m`, V4) | V1 property edits, V2 `add_source`/`remove_source`, V3 atomic edits (`model revise`; `model apply` is bounded to V1/V2) | Qualified for V1 admitted properties (`B_T` via `external_input`; `current_A`, `radius_m`, `center_m`, `axis_direction`, `start_m`, `end_m`, `normal`, and wire `origin_m` via `component_property`) | Unavailable (`render_ready: false`) |
| `static_electromagnetic_field` | `static` | `electromagnetic_force` (`N`, V3), `magnetic_field` (`T`), `electric_field` (`N/C`), `magnetic_force` (`N`), `wire_force_per_length` (`N/m`) | V1 property edits (magnetic + non-gauge electric), V2 `add_source`/`remove_source` (retaining ≥1 magnetic and ≥1 electric source), V3 atomic edits | Qualified for V1 admitted magnetic and non-gauge electric source properties | Unavailable (`render_ready: false`) |
| `lorentz_motion` | `trajectory` | `trajectory_sample` (`id`, `type`, `particle_id`, `quantity`, `sample_index`) | V1 property edits, V2 `add_source`/`remove_source`/`add_particle`/`remove_particle`, V3 atomic edits (`model revise`; `model apply` is bounded to V1/V2) | Qualified for V1 admitted magnetic source, non-gauge electric source, and particle properties (`mass_kg`/`charge_C` via `component_property`; `position_m`/`velocity_m_s` via `initial_condition`) | Supported via recorded `lorentz_view` honoring `bounds_m`, `entity_order`, `camera`, `replay_seconds` (no re-solve) |

`lorentz_motion` `trajectory_sample` quantities and SI units: `position` (`m`), `velocity` (`m/s`), `speed` (`m/s`), `kinetic_energy` (`J`), `potential_energy` (`J`), `total_energy` (`J`).

## Comparison & Integrity Semantics

- `inspect_run` verifies `integrity.json`, exact input hashes, exact `native/` file inventory, re-lowered `mapping.json` and native packet files (`native/packet.json` for single-packet runs, or `native/{em,magnetic,wire,electric}_packet.json` for multi-packet static magnetic/EM runs), exact `input_sha256`/constant/contribution/status bindings on every native result file, and exact correspondence between `native/observations.json` and the native result files (for V2/V3/V4 static magnetic/EM runs and `lorentz_motion`).
- For `lorentz_motion` and `static_electromagnetic_field`, `mapping.json` records group-qualified native indices (`sources.magnetic_sources`, `sources.electric_sources`) alongside `revision_source_order` and `particles`.
- `compare_runs` requires the same root model lineage, identical `kind`, and identical `investigation.observations`. Differences are signed `variant_minus_baseline` (`right - left`). Unavailable/error statuses and mismatched sample times are preserved explicitly and never coerced to zero.
- When structural edits alter an electric potential reference (`uniform.origin_m` or `line.reference_radius_m`) between two `lorentz_motion` scenarios, gauge-invariant observables (`position`, `velocity`, `speed`, `kinetic_energy`) continue to compare normally while gauge-dependent `potential_energy` and `total_energy` rows are marked `incompatible_potential_gauge` rather than subtracted.
- Global partial status is preserved when any probe fails, any trajectory fails, or any trajectory exceeds `analysis.checks.max_normalized_energy_drift`.

## Bounded Sweeps (V1)

- Bounded one-property `sweeps` (`python -m emfeeld.sweeps run` / `inspect`) explicitly enforce `SUPPORTED_KINDS` and `allowed_property_edits` during preflight before creating output or mutating the model store: gauge-shifting properties (`uniform.origin_m`, `line.reference_radius_m`), wrong categories, and unsupported model kinds are refused cleanly at preflight.
- Per-member physical rejections, bad probes, stale computed dependencies, trajectory/energy failures, and numerical comparison range errors are retained as `rejected`/`partial` members without altering the baseline or completed sibling members.
- `inspect_sweep` binds `baseline/` and every accepted `member-XX/run/` to the exact captured `inputs/{investigation,analysis,presentation}.json` settings and verifies that every accepted member revision matches `model_revisions.derive(base_revision, proposal, parent)`.

## Scope Boundaries (Out of Scope for V1)

- `model apply` (`emfeeld.model_cli.apply_revision`) remains bounded to V1 and V2 proposals across all supported kinds, matching the existing repository contract; use `model revise` + `model run` for V3 atomic proposals.
- Multi-property sweeps and V2/V3 structural sweeps remain out of scope for `emfeeld.sweeps` (bounded to single-property V1 proposals).
- `scenario_comparisons` and `scenario_ensembles` remain bounded to `electric` and `gravity` models in this slice.
- Dedicated conductor-domain image solvers (`grounded_conducting_plane`, `conducting_sphere`, `conducting_cavity`) remain standalone commands.
