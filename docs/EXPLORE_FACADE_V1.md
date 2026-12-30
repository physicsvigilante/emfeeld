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
5. **Output & tamper protection:** `run_explore` enforces `output_safety.protect_saved_evidence` (refusing existing directories, input overwrites, and paths inside sealed evidence or model stores). `inspect_explore` re-verifies `integrity.json`, exact compiled inputs, store inventory and lineage, derived variant and sweep revisions, rejection reasons, conductor evaluations, and exact report equality. Rendered Markdown summaries (`baseline.REPORT.md`, `REPORT.md`) are presentation-only companions included in `integrity.json`; authoritative numerical verification rests on the sealed JSON and NPZ artifacts.
