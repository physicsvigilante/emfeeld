# Nonrelativistic Lorentz test-charge trajectories (V1)

Run the [crossed-field trajectories example](../examples/magnetic/crossed_field_trajectories.json) with

```sh
python -m emfeeld lorentz-motion examples/magnetic/crossed_field_trajectories.json
```

Model version 1 uses kind `lorentz_motion` with exact top-level keys `model_version`, `kind`, `magnetic_sources`, `electric_sources`, `particles` and `time`.

- `magnetic_sources` is a nonempty array of supported static magnetic sources (`uniform_magnetic_field`, `infinite_straight_wire`, `finite_straight_wire_segment`, `circular_current_loop`), each with a unique `id`.
- `electric_sources` is a required (possibly empty) array of trajectory-safe static electric sources (`point`, `solid_sphere`, `line`, `uniform`), sharing the source ID namespace with `magnetic_sources`. Discontinuous `shell` and `plane` electric sources are conservatively refused.
- `particles` is a nonempty array of named independent test charges with exact keys `id`, `mass_kg` (> 0), `charge_C`, `position_m` (within ±1e5 m) and `velocity_m_s` (initial speed strictly below `c`).
- `time` requires `duration_s` (> 0) and integer `samples` (2..20001), with optional positive `rtol` (`>= 100 * eps`, ~`2.22e-14`, matching SciPy DOP853's float64 floor), `position_atol_m`, `velocity_atol_m_s` and `max_step_s` (defaulting to `1e-10`, `1e-9 m`, `1e-9 m/s` and `duration_s / 200`).

Each particle is integrated independently with SciPy `DOP853` under

$$m \frac{d\mathbf{v}}{dt} = q\big(\mathbf{E}(\mathbf{r}) + \mathbf{v} \times \mathbf{B}(\mathbf{r})\big)$$

in SI units. Sources remain fixed and prescribed; there is no backreaction, radiation reaction, particle–particle interaction, collision surface or relativistic dynamics. Static magnetic fields perform zero mechanical work and carry no scalar potential; potential energy is $U(\mathbf{r}) = q V_{\text{electric}}(\mathbf{r})$ (identically zero when `electric_sources` is empty). Each successful trajectory records `energy_balance` (version 2) and `max_speed_over_c`.

If a particle encounters a field singularity (`domain_error`), reaches or exceeds `c` (`nonrelativistic_error`) or fails numerically (`numerical_error`), that particle's row records the error status and reason while other independent particles remain reported; overall report status is `ok`, `partial` or `failed`. Exit codes (`0` ok, `1` partial/failed, `2` schema/IO error), input SHA-256 provenance, runtime SI constants, fresh-output protections and CLI discoverability (`python -m emfeeld capabilities`) follow `magnetic-field`.

## Optional 3D playback viewer

Inspect saved trajectories without re-solving:

```sh
python -m emfeeld lorentz-motion examples/magnetic/crossed_field_trajectories.json --output output/lorentz-report.json
python -m emfeeld.lorentz_view output/lorentz-report.json --model examples/magnetic/crossed_field_trajectories.json
```

When `--model` is supplied with a saved report, its raw-byte SHA-256 must match `report.input_sha256`. A model JSON may also be passed directly (`python -m emfeeld.lorentz_view examples/magnetic/crossed_field_trajectories.json`) for live one-shot evaluation and display. `--screenshot NEW.png` renders offscreen to a fresh, evidence-protected PNG path. Playback starts paused (**Space** play/pause, **Home** restart, **Left/Right** step saved samples, time slider seeks and pauses). Markers, curves, and infinite-wire/uniform-field cues are schematic only; display time is not physical time, and partial report status is preserved in the HUD.
