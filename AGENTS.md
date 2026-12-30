# Working on emfeeld

## Objective
A new arrangement of supported sources must be a model-authoring task, not a change to engine dispatch or a new apparatus profile. Build a small composable physics core with separate visualization and evidence. Teaching/exploration, not an exam-answer formatter, is the primary goal.

## Current source and historical records
The merged baseline through PR #90 includes named revisions, sweeps across electric, gravity, static magnetic, static electromagnetic and Lorentz models, sealed comparisons and ensembles, composable magnetic primitives (infinite wires, finite segments, circular loops, uniform B), V2/V3/V4 magnetic and crossed-field force observations (standalone and named), nonrelativistic Lorentz trajectories with recorded playback, composable analytic conductor image solvers (grounded plane, conducting sphere, conducting cavity), numerical conditioning hardening, and parallelized release-candidate CI. The [November 17 audit](docs/PROJECT_AUDIT_2026_11_17.md) records the state evaluated on that date; see [docs/README.md](docs/README.md) for active contracts versus historical records.

`docs/CHAT_WORKFLOW_DECISION.md` describes the original PR #1-only chat-review exception. It is a historical record, not standing permission to bypass independent R2 review. Dated validation reports preserve their original source, counts and caveats; never rewrite historical failures as successes. Current README and source contracts distinguish shipped capabilities from pending work.

## Source, review and release gates
Work on a feature branch. Record exact source head/tree and base, commands, environment, completed tests, failures, skips and unrun checks. Author tests are not independent review. Keep substantive source/evidence changes in a draft PR until appropriate independent review and owner integration direction; standing autonomous-development instructions do not waive scientific or release safeguards. Use exact-head guarded integration and verify the merged tree. Fresh actual-main Linux/Windows/viewer jobs and new original artifact audits are separate from pre-merge evidence. CI must cover relevant PRs and main pushes.

Do not install software on the user's computer, alter repository administration or choose a license without authorization. Existing declared dependencies may be used in an isolated audit environment; disclose unavailable graphics/dependencies rather than relabeling headless tests as real viewer qualification.

## Physics safeguards
Read README.md, docs/PHYSICS.md, docs/OBSERVATIONS.md, docs/ENERGY_BALANCE_V2.md and relevant feature contracts before changing physics or reporting capability. Preserve SI units, potential references, source assumptions and domain errors. Never add electric potential in V to gravitational potential in J/kg. Test-particle coupling is explicit; fixed sources have no backreaction and particles do not interact.

Do not model a polarizable conductor as a prescribed uniform sphere silently. Moving test charges are not full electrodynamics. Never infer forces from display grids or alter physical values for appearance. Markers and finite patches for infinite geometry are schematic. Add independent analytic expressions, unfamiliar compositions and negative tests; numerical agreement is not teacher certification or a global error proof.

## Evidence and output safety
Never overwrite source packets, existing attempts, accepted revisions or sealed evidence. Public writers must perform shared `output_safety.protect_saved_evidence` preflight before creating output or mutating model-store revisions. Existing fresh-output, alias and input-preservation checks remain required. Composition may write within its own unsealed in-progress workflow, but not a recognizable completed or sealed evidence root, frozen question lock or model store. Ordinary symlink aliases are resolved; this is not distributed ACID or a hostile concurrent-filesystem guarantee.

Unkeyed hashes detect source drift, not authenticated external authorship. Source implementation changes can correctly invalidate old recorded-study replay checks. Preserve historical originals; rerun their exact inputs into distinct fresh outputs for current-source qualification. Never edit old source hashes or numerical tolerances to force compatibility.

## Authoring and teaching outcomes
Read docs/AUTHORING_WORKFLOW.md, docs/CAPABILITIES.md and docs/TEACHING_STUDIES.md. Generate discovery with `python -m emfeeld capabilities`; validate each actual packet. Separate source givens, assumptions, illustrative choices, derived inputs and unresolved information. Explicit unsupported laws or unresolved facts must not become successful substitutes. Missing events, undefined fields and failed measurements are not fulfilled requests, even if a search process completed.

Report interpretation fidelity, physical/numerical correctness, simulation coverage, educational usefulness and textbook-answer completeness separately. The checked-in gravity demonstration is developer-authored; the NASA public-source exercise is non-blind because its key is public. Neither closes the genuinely independent question/withheld-judge trial. An ongoing source-aware author chat cannot manufacture judge independence by naming another folder or process “reviewer”.

## Reusable named model workflow
Read docs/MODEL_REVISIONS_IMPLEMENTATION.md, docs/STRUCTURAL_SOURCE_REVISIONS_V1.md, docs/PARTICLE_STRUCTURAL_REVISIONS_V1.md, docs/ATOMIC_SCENARIO_REVISIONS_V1.md and docs/NATIVE_MODEL_WORKFLOW.md. Accepted physical revisions are immutable; require exact parents and stable physical IDs, never implicit `latest` or positional retargeting. Investigation, settings and presentation are separate. Dependency changes invalidate stale derived-input receipts. A scenario revision is not a physical transition in time.

Use the existing native revise/run/present interfaces rather than another store or solver. Reuse captured settings only from an integrity-checked same-root run, never its numerical pass. Preserve rejected proposals and interrupted attempts. Study V1 changes only one source-strength scalar; structural/atomic workflows are distinct. `model apply` is bounded to V1/V2 proposals; native revision and ensemble APIs support V3. Do not auto-upgrade portable handoff stores.

Read the sweep, derived-observation, comparison and ensemble contracts before changing them. Signed right-minus-left comparisons, genuine unavailable/null results and global partial status must survive filters and presentation. A member called `baseline` is not the fresh baseline. Recorded view playback must not silently solve again. Review screenshots separately from automated render success; manual Windows mouse/keyboard and classroom usefulness need actual human evidence.
