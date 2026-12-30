# Declarative Explore Facade (`explore_version: 1`)

`emfeeld.explore` (`python -m emfeeld explore`) is a single-document declarative facade for LLMs and teachers authoring composable physics investigations. It compiles one strict `explore_version: 1` JSON document (or Python `dict`) onto `emfeeld`'s existing immutable native backends inside a fresh, tamper-evident sealed output directory.

It adds **no new physics laws, no second model store, no second solver, and no hidden assumptions**.

---

## CLI and Python API

```sh
# Validate schema, geometry, sweeps, and observation lowering without running physics
python -m emfeeld explore SPEC.json --validate-only

# Compile and run into a fresh sealed output directory
python -m emfeeld explore SPEC.json --output output/explore-001

# Cryptographically and semantically verify a sealed explore output directory
python -m emfeeld explore --inspect output/explore-001

# Open or render a recorded 3D view of a render-ready explore baseline (read-only; never re-solves)
python -m emfeeld view output/explore-001 [--screenshot frame.png] [--sample-index 5]
```

Python API (also re-exported from top-level `emfeeld`):

```python
from emfeeld import validate_explore, run_explore, inspect_explore

check = validate_explore(spec)
report = run_explore(spec, "output/explore-001")
verified = inspect_explore("output/explore-001")
```

Exit codes:
- `0`: `status == "complete"` (or `runnable == True` under `--validate-only`)
- `1`: `partial` / `rejected` / non-runnable (detailed structured report retained)
- `2`: schema, validation, path-safety, or I/O error (no partial output created)

---

## Supported Domains (`kind`)

### 1. Named-Model Domains
- `electric`
- `gravity`
- `static_magnetic_field`
- `static_electromagnetic_field`
- `lorentz_motion`

Each named-model exploration compiles into standard immutable artifacts:
- `inputs/explore.json` — exact authored specification bytes
- `compiled/` — compiled native `source.json`, `assignment.json`, `investigation.json`, `analysis.json`, `presentation.json`, `root.reference.json`, plus any `variants/*_proposal.json` and `sweeps/*_spec.json`
- `store/` — standard immutable `ModelStore` imported via `ModelStore.import_legacy`
- `baseline/` — standard sealed run executed via `model_runs.execute`
- `variants/<id>/` — each variant executed via `model_cli.apply_revision` (compiling 1-change property edits to V1, 1-change structural edits to V2, and 2–4-change edits to V3 atomic proposals) and compared to `baseline/` via `model_runs.compare_runs`
- `sweeps/<id>/` — each bounded sweep executed via `sweeps.run_sweep`
- `explore_report.json` — unified summary containing baseline observations, signed `variant_minus_baseline` variant/sweep comparisons, exact hashes, and explicit `defaults_applied`
- `integrity.json` — canonical SHA-256 inventory of the entire output directory

### 2. Analytic Conductor Image Domains
- `grounded_conducting_plane`
- `conducting_sphere`
- `conducting_cavity`

Conductor explorations declare probes, surface probes, and charge force observations inside `model` (matching their native V1 contracts) and compile directly onto `grounded_plane.evaluate`, `conducting_sphere.evaluate`, or `conducting_cavity.evaluate`:
- `inputs/explore.json`
- `compiled/packet.json`
- `native/result.json`
- `explore_report.json`
- `integrity.json`

Top-level `observations`, `analysis`, `presentation`, `variants`, and `sweeps` are explicitly rejected on conductor kinds so nothing is silently ignored.

---

## Scientific & Safety Guarantees

1. **Explicit provenance and interpretation:** `provenance` (`origin`, `reason`, `evidence`) and `interpretation` (`statement`, `assumptions`, `unresolved`, `scenario_intent`, optional `requirements`) are always required.
2. **Unresolved facts and unsupported laws never solve:** Any `unresolved` entry affecting the requested mode or any unsupported requirement causes `validate_explore` to report `runnable: false` and `run_explore` to record an explicit `status: "rejected"` without running physics.
3. **Every facade default is explicitly disclosed:** Omitting `analysis` (defaults to `{"mode": "static"}` for static kinds), trajectory `analysis.checks` (defaults to `emfeeld`'s standard DOP853 tolerances), `presentation.bounds_m` (display bounds `[-5, 5]^3` only; variant `presentation` overrides inherit top-level `bounds_m` when omitted), `interpretation.requirements`, or same-document root-pinned `expected_value`/`expected_source`/`expected_particle` lookups is recorded verbatim in `defaults_applied` and materialized in `compiled/`.
4. **No silent upgrade of partial or rejected results:** Baseline failures skip variants/sweeps (`skipped_baseline_incomplete`). Variant or sweep rejections, incomplete runs, or partial/gauge-incompatible comparisons downgrade the member/variant and global `status` to `"partial"` (CLI exit `1`).
5. **Output & tamper protection:** `run_explore` enforces `output_safety.protect_saved_evidence` (refusing existing directories, input overwrites, and paths inside sealed evidence or model stores) and cleans up any unsealed partial directory if an unexpected write error aborts execution before `integrity.json` is sealed. On Windows, deep output/inspect/view paths automatically use Win32 extended-length paths (`\\?\`) so long revision/sweep directories do not hit `MAX_PATH`. `inspect_explore` re-verifies `integrity.json`, exact compiled inputs, store inventory and lineage, derived variant and sweep revisions, rejection reasons, conductor evaluations, and exact report equality. Rendered Markdown summaries (`baseline.REPORT.md`, `REPORT.md`) are presentation-only companions included in `integrity.json`; authoritative numerical verification rests on the sealed JSON and NPZ artifacts.

---

## Schema & Enum Reference

All enum values are also emitted programmatically under `explore_facade` by `python -m emfeeld capabilities`.

### Required Top-Level Fields
- `explore_version`: integer `1`
- `id`: safe identifier (`[A-Za-z][A-Za-z0-9_-]*`, max 48 chars)
- `title`: nonempty string
- `kind`: one of `"electric"`, `"gravity"`, `"static_magnetic_field"`, `"static_electromagnetic_field"`, `"lorentz_motion"`, `"grounded_conducting_plane"`, `"conducting_sphere"`, `"conducting_cavity"`
- `provenance`: `{"origin": ..., "reason": "<nonempty string>", "evidence": "<nonempty string>"}`
  - Top-level `origin` must be a literal origin: `"supplied_fact"`, `"source_convention"`, `"adopted_assumption"`, `"unit_conversion"`, or `"illustrative_choice"` (`"unknown"` and `"computed_result"` are forbidden at top level).
- `interpretation`:
  - `statement`: nonempty string
  - `assumptions`: array of nonempty strings (may be `[]`)
  - `unresolved`: array of objects `{"description": "<nonempty string>", "affects": "all" | "static" | "trajectory"}` (use `[]` when fully specified)
  - `scenario_intent`: `"source_interpretation"`, `"source_correction"`, `"teacher_hypothesis"`, or `"illustrative_exploration"`
  - `requirements` *(optional)*: nonempty array of strings. Defaults to `["fixed_prescribed_sources", "independent_nonrelativistic_test_particles"]` (named models) or `["fixed_prescribed_sources", "ideal_static_conductor_image_boundary"]` (conductors). Adding any unsupported requirement cleanly marks the spec non-runnable (`status: "rejected"`, exit `1`).
- `model`: domain-specific object:
  - `electric` / `gravity`: `sources` *(required)*, `particles` *(optional)*
  - `static_magnetic_field`: `sources` *(required)*
  - `static_electromagnetic_field`: `magnetic_sources` *(required)*, `electric_sources` *(required)* *(note: differs from native V3 `sources`)*
  - `lorentz_motion`: `magnetic_sources` *(required)*, `particles` *(required)*, `electric_sources` *(optional)* *(put `duration_s` and `samples` in top-level `analysis`, not `model.time`)*
  - `grounded_conducting_plane` / `conducting_sphere` / `conducting_cavity`: native V1 conductor keys (`plane`/`sphere`/`cavity`, `free_charges`, plus at least one of `probes`, `surface_probes`, `charge_force_observations`)

### Optional Named-Model Sections
- `observations` *(required for named models)*: nonempty array of observation requests.
- `analysis`: `{"mode": "static"}` (default for static kinds) or `{"mode": "trajectory", "duration_s": ..., "samples": ..., "checks": {...}, "max_step_s": ...}` (required for `lorentz_motion`).
- `presentation`: optional `{"bounds_m": [xmin, xmax, ymin, ymax, zmin, zmax], "camera": ..., "replay_seconds": ..., "entity_order": [...]}`.
- `variants` *(1..8 items)*: each item has `id` (max 44 chars), `scenario_intent` (same 4 intents), `changes` (1..4 items), optional `provenance`, optional `presentation`.
  - `expected_role` is always `"source"` or `"particle"` (never `"magnetic_source"` or `"electric_source"`).
  - `operation: "replace_property"`: requires `category` in `["component_property", "initial_condition", "external_input"]`, `target_id`, `expected_role`, `property`, `value` (optional `expected_value`, `provenance`).
  - Structural operations (`"add_source"`, `"remove_source"`, `"add_particle"`, `"remove_particle"`): require `category: "structural_change"` and matching `expected_role` (`"source"` or `"particle"`). For `"add_source"` / `"add_particle"`, `source` / `particle` must **omit `"id"`** (the new ID is given by `target_id`).
- `sweeps` *(1..8 items)*: each item has `id` (max 39 chars), `target_id`, `expected_role` (`"source"` or `"particle"`), `category` (`"component_property"`, `"initial_condition"`, or `"external_input"`), `property`, `values` (1..16 distinct values excluding baseline), `scenario_intent` (`"teacher_hypothesis"` or `"illustrative_exploration"`), optional `expected_value`, optional `provenance` (`origin` in `["adopted_assumption", "illustrative_choice", "supplied_fact"]`).

---

## Minimal Copy-Pasteable Templates

### 1. Static Magnetic Field with Variant & Sweep
```json
{
  "explore_version": 1,
  "id": "wire_and_loop",
  "title": "Wire plus loop magnetic field comparison",
  "kind": "static_magnetic_field",
  "provenance": {
    "origin": "illustrative_choice",
    "reason": "Illustrative SI values chosen to inspect field superposition",
    "evidence": "Problem statement specifies symbolic current I and distance d"
  },
  "interpretation": {
    "statement": "Compare axial B when wire current is reversed and sweep loop radius.",
    "assumptions": ["Vacuum, steady ideal filaments"],
    "unresolved": [],
    "scenario_intent": "illustrative_exploration"
  },
  "model": {
    "sources": [
      {"id": "wire1", "type": "infinite_straight_wire", "origin_m": [-1.0, 0.0, 0.0], "axis_direction": [0.0, 1.0, 0.0], "current_A": 1.0},
      {"id": "loop1", "type": "circular_current_loop", "center_m": [0.0, 0.0, 0.0], "normal": [0.0, 0.0, 1.0], "radius_m": 0.5, "current_A": 1.0}
    ]
  },
  "observations": [
    {"id": "B_axis", "type": "magnetic_field", "position_m": [0.0, 0.0, 1.0]}
  ],
  "variants": [
    {
      "id": "reverse_wire",
      "scenario_intent": "teacher_hypothesis",
      "changes": [
        {
          "operation": "replace_property",
          "category": "component_property",
          "target_id": "wire1",
          "expected_role": "source",
          "property": "current_A",
          "value": -1.0
        }
      ]
    },
    {
      "id": "add_second_wire",
      "scenario_intent": "teacher_hypothesis",
      "changes": [
        {
          "operation": "add_source",
          "category": "structural_change",
          "target_id": "wire2",
          "expected_role": "source",
          "source": {"type": "infinite_straight_wire", "origin_m": [1.0, 0.0, 0.0], "axis_direction": [0.0, 1.0, 0.0], "current_A": -1.0}
        }
      ]
    }
  ],
  "sweeps": [
    {
      "id": "loop_radius",
      "target_id": "loop1",
      "expected_role": "source",
      "category": "component_property",
      "property": "radius_m",
      "values": [0.25, 0.75],
      "scenario_intent": "illustrative_exploration"
    }
  ]
}
```

### 2. Lorentz Trajectory (`lorentz_motion`)
```json
{
  "explore_version": 1,
  "id": "crossed_eb_ion",
  "title": "Crossed E and B trochoid trajectory",
  "kind": "lorentz_motion",
  "provenance": {
    "origin": "illustrative_choice",
    "reason": "Unit SI parameters for trochoid drift exploration",
    "evidence": "Symbolic E along +x, B along +z, released from rest at origin"
  },
  "interpretation": {
    "statement": "Simulate nonrelativistic ion motion in uniform crossed E and B fields.",
    "assumptions": ["Uniform full-space fields, no radiation or gravity"],
    "unresolved": [],
    "scenario_intent": "illustrative_exploration"
  },
  "model": {
    "magnetic_sources": [{"id": "B0", "type": "uniform_magnetic_field", "B_T": [0.0, 0.0, 1.0]}],
    "electric_sources": [{"id": "E0", "type": "uniform", "field_N_C": [1.0, 0.0, 0.0]}],
    "particles": [{"id": "ion", "mass_kg": 1.0, "charge_C": 1.0, "position_m": [0.0, 0.0, 0.0], "velocity_m_s": [0.0, 0.0, 0.0]}]
  },
  "analysis": {"mode": "trajectory", "duration_s": 6.283185307179586, "samples": 201},
  "observations": [
    {"id": "pos_half", "type": "trajectory_sample", "particle_id": "ion", "quantity": "position", "sample_index": 100}
  ]
}
```

### 3. Analytic Conductor Image Domain (`conducting_sphere`)
```json
{
  "explore_version": 1,
  "id": "neutral_sphere_image",
  "title": "External charge near an isolated neutral conducting sphere",
  "kind": "conducting_sphere",
  "provenance": {
    "origin": "illustrative_choice",
    "reason": "Illustrative q, l, R values for Kelvin image verification",
    "evidence": "Symbolic external point charge at distance l > R"
  },
  "interpretation": {
    "statement": "Evaluate sphere potential and induced surface charge density.",
    "assumptions": ["Ideal isolated neutral spherical conductor in vacuum"],
    "unresolved": [],
    "scenario_intent": "illustrative_exploration"
  },
  "model": {
    "sphere": {"center_m": [0.0, 0.0, 0.0], "radius_m": 0.5, "boundary": "isolated_neutral"},
    "free_charges": [{"id": "q1", "position_m": [2.0, 0.0, 0.0], "charge_C": 1e-6}],
    "probes": [{"id": "center", "position_m": [0.0, 0.0, 0.0]}],
    "surface_probes": [{"id": "near_pole", "position_m": [0.5, 0.0, 0.0]}],
    "charge_force_observations": [{"id": "f_q1", "charge_id": "q1"}]
  }
}
```

### 4. Honest Blocked Refusal (Unsupported Physics / Unresolved Givens)
```json
{
  "explore_version": 1,
  "id": "bounded_strip_refusal",
  "title": "Finite-width magnetic field strip (unsupported)",
  "kind": "lorentz_motion",
  "provenance": {
    "origin": "illustrative_choice",
    "reason": "Record unsupported bounded-region magnetic strip honestly",
    "evidence": "Problem specifies B=const only for 0 <= x <= l and B=0 outside"
  },
  "interpretation": {
    "statement": "Cannot simulate finite-width magnetic field strip with full-space uniform_magnetic_field.",
    "assumptions": [],
    "requirements": ["fixed_prescribed_sources", "piecewise_bounded_magnetic_field_strip"],
    "unresolved": [
      {"description": "Spatially bounded magnetic strip (0 <= x <= l) is not supported", "affects": "trajectory"}
    ],
    "scenario_intent": "source_interpretation"
  },
  "model": {
    "magnetic_sources": [{"id": "B_placeholder", "type": "uniform_magnetic_field", "B_T": [0.0, 0.0, 1.0]}],
    "particles": [{"id": "ion", "mass_kg": 1.0, "charge_C": 1.0, "position_m": [0.0, 0.0, 0.0], "velocity_m_s": [1.0, 0.0, 0.0]}]
  },
  "analysis": {"mode": "trajectory", "duration_s": 1.0, "samples": 11},
  "observations": [
    {"id": "pos_end", "type": "trajectory_sample", "particle_id": "ion", "quantity": "position", "sample_index": 10}
  ]
}
```
