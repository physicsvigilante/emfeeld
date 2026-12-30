# emfeeld Documentation Index

Use this index to separate **active guides and contracts** from **dated validation reports, audits, and historical records**. Do not treat historical validation snapshots as current feature status or standing permission to skip review.

---

## 1. Start Here & Authoring Workflows

| Document | Purpose |
|---|---|
| [AUTHORING_WORKFLOW.md](AUTHORING_WORKFLOW.md) | End-to-end question-to-packet authoring, replay, and evidence rules. |
| [CAPABILITIES.md](CAPABILITIES.md) | Machine-readable capability discovery (`python -m emfeeld capabilities`). |
| [EXPLORE_FACADE_V1.md](EXPLORE_FACADE_V1.md) | Single-document `explore_version: 1` LLM-first declarative facade (`emfeeld explore` / `emfeeld.run_explore`). |
| [LLM_DIRECTED_EXPLORATION.md](LLM_DIRECTED_EXPLORATION.md) | Guiding principle for LLM-assisted physical exploration over reusable models. |
| [QUESTION_FIRST_TRIAL_V1.md](QUESTION_FIRST_TRIAL_V1.md) | Question-first hash-lock protocol and strict measurement-coverage checks. |
| [TEACHING_STUDIES.md](TEACHING_STUDIES.md) | Bounded V1 two-configuration teaching study contract. |
| [RELEASE_CANDIDATE_PROTOCOL.md](RELEASE_CANDIDATE_PROTOCOL.md) | Clean-install release qualification rules and CI evidence expectations. |

---

## 2. Active Physics & Measurement Contracts

### Electrostatics, Gravitation & Dynamics
| Document | Purpose |
|---|---|
| [PHYSICS.md](PHYSICS.md) | Core SI laws, potential references, domain-error policies, and scope limits. |
| [OBSERVATIONS.md](OBSERVATIONS.md) | Static probe and packet observation contract ([observation_contract_v1.json](observation_contract_v1.json)). |
| [TRAJECTORY_OBSERVATIONS.md](TRAJECTORY_OBSERVATIONS.md) | Saved trajectory sample selector contract ([trajectory_sample_contract_v1.json](trajectory_sample_contract_v1.json)). |
| [ENERGY_BALANCE_V2.md](ENERGY_BALANCE_V2.md) | V2 kinetic/potential energy exchange diagnostics and limits. |
| [PLANE_EVENTS.md](PLANE_EVENTS.md) | Bounded plane-crossing event contract ([plane_event_contract_v1.json](plane_event_contract_v1.json)). |
| [RADIAL_EVENTS.md](RADIAL_EVENTS.md) | Bounded radial-crossing event contract ([radial_event_contract_v1.json](radial_event_contract_v1.json)). |
| [TURNING_EVENTS.md](TURNING_EVENTS.md) | Local radial turning-point event contract ([turning_event_contract_v1.json](turning_event_contract_v1.json)). |
| [REST_LAUNCH_TURNING.md](REST_LAUNCH_TURNING.md) | Explicit exact-rest launch turning-point policy ([rest_launch_turning_contract_v1.json](rest_launch_turning_contract_v1.json)). |

### Magnetostatics & Lorentz Motion
| Document | Purpose |
|---|---|
| [STATIC_MAGNETIC_FIELD_V1.md](STATIC_MAGNETIC_FIELD_V1.md) | Composable V1 static magnetic field probes (`infinite_straight_wire`, `uniform_magnetic_field`). |
| [FINITE_WIRE_SEGMENT_V1.md](FINITE_WIRE_SEGMENT_V1.md) | Composable `finite_straight_wire_segment` Biot–Savart primitive. |
| [CIRCULAR_LOOP_PRIMITIVE_V1.md](CIRCULAR_LOOP_PRIMITIVE_V1.md) | Composable off-axis/on-axis `circular_current_loop` primitive (elliptic integrals). |
| [MAGNETIC_FORCE_OBSERVATIONS_V2.md](MAGNETIC_FORCE_OBSERVATIONS_V2.md) | V2 instantaneous magnetic force $q(\mathbf{v}\times\mathbf{B})$ observations. |
| [CROSSED_FIELD_FORCES_V3.md](CROSSED_FIELD_FORCES_V3.md) | V3 crossed electric + magnetic force observations at shared probes. |
| [WIRE_FORCE_PER_LENGTH_V4.md](WIRE_FORCE_PER_LENGTH_V4.md) | V4 local magnetic force per unit length on named straight wires (excluding self-field). |
| [LORENTZ_MOTION_V1.md](LORENTZ_MOTION_V1.md) | Nonrelativistic Lorentz test-charge trajectories in static $\mathbf{B}$ and crossed $\mathbf{E}+\mathbf{B}$ fields + playback. |

### Analytic Conductors (Method of Images)
| Document | Purpose |
|---|---|
| [GROUNDED_PLANE_IMAGES_V1.md](GROUNDED_PLANE_IMAGES_V1.md) | Composable method-of-images solver for free charges above a grounded conducting plane. |
| [CONDUCTING_SPHERE_IMAGES_V1.md](CONDUCTING_SPHERE_IMAGES_V1.md) | Composable Kelvin method-of-images solver for free charges outside a conducting sphere. |
| [CONDUCTING_CAVITY_IMAGES_V1.md](CONDUCTING_CAVITY_IMAGES_V1.md) | Composable Kelvin exterior-image solver for free charges inside a spherical conducting cavity. |

---

## 3. Reusable Named Models & Investigation Contracts

| Document | Purpose |
|---|---|
| [MODEL_IDENTITY_REVISIONS_V1.md](MODEL_IDENTITY_REVISIONS_V1.md) | Core model-identity and immutable-revision design contract. |
| [MODEL_REVISIONS_IMPLEMENTATION.md](MODEL_REVISIONS_IMPLEMENTATION.md) | Implementation contract for immutable named stores and V1 property revisions. |
| [STRUCTURAL_SOURCE_REVISIONS_V1.md](STRUCTURAL_SOURCE_REVISIONS_V1.md) | V2 structural source add/remove revisions with stable IDs. |
| [PARTICLE_STRUCTURAL_REVISIONS_V1.md](PARTICLE_STRUCTURAL_REVISIONS_V1.md) | V2 structural test-particle add/remove revisions. |
| [ATOMIC_SCENARIO_REVISIONS_V1.md](ATOMIC_SCENARIO_REVISIONS_V1.md) | V3 bounded atomic multi-edit scenario revisions (2–4 changes). |
| [NATIVE_MODEL_WORKFLOW.md](NATIVE_MODEL_WORKFLOW.md) | Native `emfeeld model apply` compose/revise/run/present CLI contract. |
| [MAGNETIC_LORENTZ_NAMED_MODELS_V1.md](MAGNETIC_LORENTZ_NAMED_MODELS_V1.md) | Named-model revisions, observations, comparisons, and sweeps for static magnetic, static EM, and Lorentz models. |
| [INVESTIGATION_SWEEPS_V1.md](INVESTIGATION_SWEEPS_V1.md) | Bounded single-property investigation sweeps across all 5 supported named-model kinds. |
| [DERIVED_OBSERVATIONS_V1.md](DERIVED_OBSERVATIONS_V1.md) | Sealed post-processing ratios and synchronized body separations without re-solving. |
| [SEALED_CROSS_SCENARIO_COMPARISON_V1.md](SEALED_CROSS_SCENARIO_COMPARISON_V1.md) | Read-only signed cross-scenario comparisons over sealed runs. |
| [BOUNDED_SCENARIO_ENSEMBLE_V1.md](BOUNDED_SCENARIO_ENSEMBLE_V1.md) | Sibling scenario ensembles with fresh baseline and honest partial status. |
| [VERIFIED_ENSEMBLE_MEASUREMENT_READOUT_V1.md](VERIFIED_ENSEMBLE_MEASUREMENT_READOUT_V1.md) | Read-only JSON measurement projection from sealed ensembles. |
| [VERIFIED_ENSEMBLE_EVIDENCE_TABLE_V1.md](VERIFIED_ENSEMBLE_EVIDENCE_TABLE_V1.md) | Deterministic escaped Markdown evidence tables for sealed ensembles. |

---

## 4. Visualization & Teaching Lessons

| Document | Purpose |
|---|---|
| [RENDERER_NEUTRAL_VISUALIZATION_V1.md](RENDERER_NEUTRAL_VISUALIZATION_V1.md) | Renderer-neutral snapshot boundary separating SI physics data from PyVista/Three.js. |
| [PLAYBACK.md](PLAYBACK.md) | Recorded-trajectory playback controls and non-re-solving guarantees (also includes a dated 2026-11-13 PR #1 evidence log). |
| [PARTICLE_VISIBILITY.md](PARTICLE_VISIBILITY.md) | Slice-opacity and particle-visibility diagnostics (its 28 px point-marker spec was superseded by `POLYGONAL_PARTICLE_MARKERS.md`). |
| [POLYGONAL_PARTICLE_MARKERS.md](POLYGONAL_PARTICLE_MARKERS.md) | Polygonal sphere markers replacing backend-fragile point sprites. |
| [GAUSS_LAW_LESSON_V1.md](GAUSS_LAW_LESSON_V1.md) | Gauss 3D V1 lesson (signed cube flux, sampled sphere). |
| [GAUSS_LAW_LESSON_V2.md](GAUSS_LAW_LESSON_V2.md) | Gauss 3D V2 lesson separating prepared physics data from rendering ([GAUSS_V2_TRY_IT.md](GAUSS_V2_TRY_IT.md)). |
| [CONDUCTOR_CAVITY_LESSON_V1.md](CONDUCTOR_CAVITY_LESSON_V1.md) | Standalone single-charge conductor cavity 3D lesson. |
| [CAPACITOR_LESSON_V1.md](CAPACITOR_LESSON_V1.md) | Ideal parallel-plate capacitor 3D lesson ([CAPACITOR_V1_TRY_IT.md](CAPACITOR_V1_TRY_IT.md)). |
| [DIPOLE_LESSON_V1.md](DIPOLE_LESSON_V1.md) | Electric dipole in a uniform external field 3D lesson. |
| [WIRE_MAGNETISM_V1.md](WIRE_MAGNETISM_V1.md) | Infinite straight current wire 3D lesson ([WIRE_V1_TRY_IT.md](WIRE_V1_TRY_IT.md)). |
| [CIRCULAR_LOOP_MAGNETISM_V1.md](CIRCULAR_LOOP_MAGNETISM_V1.md) | On-axis circular current loop 3D lesson. |
| [RECTANGULAR_LOOP_TORQUE_V1.md](RECTANGULAR_LOOP_TORQUE_V1.md) | Held rectangular current loop torque and orientation energy 3D lesson. |
| [JEE_3D_PILOT_V1.md](JEE_3D_PILOT_V1.md) | Learner-facing JEE 3D walkthrough prompts ([JEE_3D_PILOT_FACILITATOR_V1.md](JEE_3D_PILOT_FACILITATOR_V1.md)). |

---

## 5. Historical Audits, Reviews & Dated Validation Records

These documents preserve dated snapshots, original caveats, and historical evidence. They are retained verbatim for auditability and are **not** standing specifications or overrides of current contracts:

- **Audits, Repair & Governance Records:** [PROJECT_AUDIT_2026_11_17.md](PROJECT_AUDIT_2026_11_17.md), [CHAT_WORKFLOW_DECISION.md](CHAT_WORKFLOW_DECISION.md), [CORRECTION_R1_R2.md](CORRECTION_R1_R2.md), [AUTHORING_REPAIR.md](AUTHORING_REPAIR.md) (2026-11-14 PR #1 defect-repair and validation report), [MODEL_IDENTITY_REVISIONS_V1_REVIEW.md](MODEL_IDENTITY_REVISIONS_V1_REVIEW.md), [INVESTIGATION_SWEEPS_V1_RELEASE_AUDIT.md](INVESTIGATION_SWEEPS_V1_RELEASE_AUDIT.md)
- **Historical Demonstrations & Non-Blind Rehearsals:** [PHYSICS_DEMONSTRATION_V1.md](PHYSICS_DEMONSTRATION_V1.md), [NASA_ION_PUBLIC_REHEARSAL_V0.md](NASA_ION_PUBLIC_REHEARSAL_V0.md), [TEACHER_TASK_EVIDENCE_TRANSFER_V1.md](TEACHER_TASK_EVIDENCE_TRANSFER_V1.md)
- **Dated Validation Reports & Snapshots:** [VALIDATION.md](VALIDATION.md), [CAPABILITIES_VALIDATION.md](CAPABILITIES_VALIDATION.md), [OBSERVATIONS_VALIDATION.md](OBSERVATIONS_VALIDATION.md), [TRAJECTORY_OBSERVATIONS_VALIDATION.md](TRAJECTORY_OBSERVATIONS_VALIDATION.md), [PLANE_EVENTS_VALIDATION.md](PLANE_EVENTS_VALIDATION.md), [RADIAL_EVENTS_VALIDATION.md](RADIAL_EVENTS_VALIDATION.md), [TURNING_EVENTS_VALIDATION.md](TURNING_EVENTS_VALIDATION.md), [REST_LAUNCH_TURNING_VALIDATION.md](REST_LAUNCH_TURNING_VALIDATION.md), [TEACHING_STUDIES_VALIDATION.md](TEACHING_STUDIES_VALIDATION.md), [MODEL_REVISIONS_VALIDATION.md](MODEL_REVISIONS_VALIDATION.md), [NATIVE_MODEL_WORKFLOW_VALIDATION.md](NATIVE_MODEL_WORKFLOW_VALIDATION.md), [PARTICLE_STRUCTURAL_REVISIONS_V1_VALIDATION.md](PARTICLE_STRUCTURAL_REVISIONS_V1_VALIDATION.md), [VIEWER_QUALIFICATION.md](VIEWER_QUALIFICATION.md) (2026-11-13 PR #1 PyVista qualification log, paired with [viewer_evidence_20261113.json](viewer_evidence_20261113.json))
