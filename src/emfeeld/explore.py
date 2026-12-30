"""LLM-first declarative facade over emfeeld's immutable native backends.

Compiles one strict `explore_version: 1` specification into standard immutable
native artifacts (`ModelStore`, `model_runs`, `model_cli`, `sweeps`, or the
analytic conductor image evaluators) inside a fresh sealed output directory.
Adds no new physical laws, solvers, or hidden assumptions.

CLI:
    python -m emfeeld explore SPEC.json --output NEW_DIR
    python -m emfeeld explore SPEC.json --validate-only
    python -m emfeeld explore --inspect EXPLORE_DIR
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from decimal import Decimal, localcontext
from fractions import Fraction
import json
from pathlib import Path
import re
import shutil
import sys
from typing import Any

from . import model_cli, model_runs, sweeps
from ._conductor_common import BOUND_M
from ._io import file_inventory as _inventory, windows_long_path
from ._model_verify import _exact_json_equal
from ._validation import (
    check_keys as _check_keys,
    number as _val_number,
    optional_records as _optional_records,
    records as _records,
    vec3 as _vec3,
)
from .model_revisions import (
    INTENTS,
    ORIGINS,
    REQUIREMENTS,
    ModelStore,
    RevisionError,
    decode,
    derive as derive_v1,
    encode,
    exact_keys,
    identifier,
    identity,
    put,
    sha256,
    text,
    validate_and_expand_particle,
    validate_and_expand_source,
)
from .observations import _number as _obs_number
from .output_safety import protect_saved_evidence
from .scene import scene_from_dict

EXPLORE_VERSION = 1
NAMED_MODEL_KINDS = (
    "electric",
    "gravity",
    "static_magnetic_field",
    "static_electromagnetic_field",
    "lorentz_motion",
)
CONDUCTOR_KINDS = (
    "grounded_conducting_plane",
    "conducting_sphere",
    "conducting_cavity",
)
SUPPORTED_KINDS = (*NAMED_MODEL_KINDS, *CONDUCTOR_KINDS)
MAX_VARIANTS = 8
MAX_SWEEPS = 8
DEFAULT_BOUNDS_M = [-5.0, 5.0, -5.0, 5.0, -5.0, 5.0]
DEFAULT_TRAJECTORY_CHECKS = {
    "position_atol_m": 1e-9,
    "velocity_atol_m_s": 1e-9,
    "rtol": 1e-10,
    "max_normalized_energy_drift": 1e-6,
}
CONDUCTOR_REQUIREMENTS = (
    "fixed_prescribed_sources",
    "ideal_static_conductor_image_boundary",
)
_VARIANT_OPERATIONS = (
    "replace_property",
    "add_source",
    "remove_source",
    "add_particle",
    "remove_particle",
)
_TOP_LEVEL_ORIGINS = tuple(o for o in ORIGINS if o not in ("unknown", "computed_result"))
_REPLACE_PROPERTY_CATEGORIES = ("component_property", "initial_condition", "external_input")
_ALLOWED_SWEEP_INTENTS = ("teacher_hypothesis", "illustrative_exploration")
_ALLOWED_SWEEP_ORIGINS = ("adopted_assumption", "illustrative_choice", "supplied_fact")
_SCOPE_NOTE = (
    "declarative facade over existing immutable native backends; "
    "variants and sweeps are distinct stationary configurations, not time evolution"
)
_VERIFICATION_NOTE = (
    "existing native numerical checks only; not independent review, "
    "teacher certification, or global error proof"
)


def _load_spec(spec: dict | bytes | bytearray | str | Path) -> tuple[dict, bytes, Path | None]:
    """Decode strict JSON spec and return (parsed_dict, raw_bytes, source_path_or_none)."""
    if isinstance(spec, (str, Path)):
        path = windows_long_path(spec)
        raw = path.read_bytes()
        parsed = decode(raw)
        if not isinstance(parsed, dict):
            raise ValueError("explore specification must be a JSON object")
        return parsed, raw, path
    if isinstance(spec, (bytes, bytearray)):
        raw = bytes(spec)
        parsed = decode(raw)
        if not isinstance(parsed, dict):
            raise ValueError("explore specification must be a JSON object")
        return parsed, raw, None
    if isinstance(spec, dict):
        raw = encode(spec)
        parsed = decode(raw)
        return parsed, raw, None
    raise TypeError("explore specification must be a dict, bytes, or file path")


def _validate_provenance(prov: Any, *, allow_unknown_or_computed: bool) -> dict:
    if not isinstance(prov, dict):
        raise ValueError("provenance must be an object")
    exact_keys(prov, ("origin", "reason", "evidence"))
    allowed = ORIGINS if allow_unknown_or_computed else _TOP_LEVEL_ORIGINS
    if prov["origin"] not in ORIGINS:
        raise ValueError(f"unknown provenance origin: {prov['origin']!r}; allowed values: {list(allowed)}")
    if not allow_unknown_or_computed and prov["origin"] in ("unknown", "computed_result"):
        raise ValueError(
            "top-level provenance origin must be an explicit literal origin "
            f"(not 'unknown' or 'computed_result'); allowed values: {list(_TOP_LEVEL_ORIGINS)}"
        )
    text(prov["reason"], "provenance.reason")
    text(prov["evidence"], "provenance.evidence")
    return deepcopy(prov)


def _validate_interpretation(interp: Any, kind: str) -> tuple[dict, bool]:
    if not isinstance(interp, dict):
        raise ValueError("interpretation must be an object")
    exact_keys(
        interp,
        ("statement", "assumptions", "unresolved", "scenario_intent"),
        ("requirements",),
    )
    text(interp["statement"], "interpretation.statement")
    if interp["scenario_intent"] not in INTENTS:
        raise ValueError(
            f"unknown interpretation scenario_intent: {interp['scenario_intent']!r}; "
            f"allowed values: {list(INTENTS)}"
        )
    if not isinstance(interp["assumptions"], list):
        raise ValueError("interpretation.assumptions must be an array")
    for item in interp["assumptions"]:
        text(item, "interpretation.assumptions[]")
    if not isinstance(interp["unresolved"], list):
        raise ValueError("interpretation.unresolved must be an array")
    for item in interp["unresolved"]:
        if not isinstance(item, dict):
            raise ValueError("interpretation.unresolved entries must be objects")
        exact_keys(item, ("description", "affects"))
        text(item["description"], "interpretation.unresolved[].description")
        if item["affects"] not in ("all", "static", "trajectory"):
            raise ValueError("interpretation.unresolved[].affects must be 'all', 'static', or 'trajectory'")
    used_default_reqs = "requirements" not in interp
    if used_default_reqs:
        reqs = list(REQUIREMENTS if kind in NAMED_MODEL_KINDS else CONDUCTOR_REQUIREMENTS)
    else:
        reqs = interp["requirements"]
        if not isinstance(reqs, list) or not reqs:
            raise ValueError("interpretation.requirements must be a nonempty array")
        for item in reqs:
            text(item, "interpretation.requirements[]")
        reqs = list(reqs)
    out = {
        "statement": interp["statement"],
        "assumptions": list(interp["assumptions"]),
        "requirements": reqs,
        "unresolved": deepcopy(interp["unresolved"]),
        "scenario_intent": interp["scenario_intent"],
    }
    return out, used_default_reqs


def _validate_conductor_model(kind: str, model: Any) -> dict:
    if not isinstance(model, dict):
        raise ValueError("model must be an object")
    if kind == "grounded_conducting_plane":
        from .grounded_plane import GroundedPlane

        exact_keys(
            model,
            ("plane", "free_charges"),
            ("probes", "surface_probes", "charge_force_observations"),
        )
        plane_rec = model["plane"]
        _check_keys(plane_rec, ("origin_m", "normal"), "plane")
        plane = GroundedPlane(origin_m=plane_rec["origin_m"], normal=plane_rec["normal"])
        charge_ids = set()
        for ident, rec in _records(model, "free_charges"):
            _check_keys(rec, ("id", "position_m", "charge_C"), ident)
            pos = _vec3(rec["position_m"], "position_m", BOUND_M)
            _val_number(rec["charge_C"], "charge_C")
            pos_frac = tuple(Fraction(x) for x in pos)
            if plane.signed_distance_dec(pos_frac) <= plane.plane_tolerance_dec(pos_frac):
                raise ValueError(
                    f"free charge {ident} must lie strictly in the physical vacuum half-space (s > 0)"
                )
            charge_ids.add(ident)
        probes = list(_optional_records(model, "probes"))
        for ident, rec in probes:
            _check_keys(rec, ("id", "position_m"), ident)
            _vec3(rec["position_m"], "position_m", BOUND_M)
        surfaces = list(_optional_records(model, "surface_probes"))
        for ident, rec in surfaces:
            _check_keys(rec, ("id", "position_m"), ident)
            pos = _vec3(rec["position_m"], "position_m", BOUND_M)
            p_frac = tuple(Fraction(x) for x in pos)
            s_dec = plane.signed_distance_dec(p_frac)
            if abs(s_dec) > plane.plane_membership_tolerance_dec(p_frac):
                raise ValueError(
                    f"surface_probe {ident} does not lie on the conducting plane (signed distance {float(s_dec):.3g} m)"
                )
        forces = list(_optional_records(model, "charge_force_observations"))
        for ident, rec in forces:
            _check_keys(rec, ("id", "charge_id"), ident)
            if not isinstance(rec["charge_id"], str) or rec["charge_id"] not in charge_ids:
                raise ValueError(f"charge_force_observation {ident} references unknown charge_id")
    elif kind == "conducting_sphere":
        from .conducting_sphere import ConductingSphere

        exact_keys(
            model,
            ("sphere", "free_charges"),
            ("probes", "surface_probes", "charge_force_observations"),
        )
        srec = model["sphere"]
        if not isinstance(srec, dict):
            raise ValueError("sphere must be an object")
        exact_keys(srec, ("center_m", "radius_m", "boundary"), ("net_charge_C",))
        if srec["boundary"] == "isolated_charged" and "net_charge_C" not in srec:
            raise ValueError("isolated_charged sphere requires net_charge_C")
        if srec["boundary"] != "isolated_charged" and "net_charge_C" in srec:
            raise ValueError(f"{srec['boundary']} sphere must not supply net_charge_C")
        sphere = ConductingSphere(
            center_m=srec["center_m"],
            radius_m=srec["radius_m"],
            boundary=srec["boundary"],
            net_charge_C=srec.get("net_charge_C"),
        )
        charge_ids = set()
        for ident, rec in _records(model, "free_charges"):
            _check_keys(rec, ("id", "position_m", "charge_C"), ident)
            pos = _vec3(rec["position_m"], "position_m", BOUND_M)
            _val_number(rec["charge_C"], "charge_C")
            pos_frac = tuple(Fraction(x) for x in pos)
            _, s_dec = sphere.signed_radial_distance_dec(pos_frac)
            if s_dec <= sphere.surface_tolerance_dec(pos_frac):
                raise ValueError(f"free charge {ident} must lie strictly outside the conducting sphere (r > R)")
            charge_ids.add(ident)
        probes = list(_optional_records(model, "probes"))
        for ident, rec in probes:
            _check_keys(rec, ("id", "position_m"), ident)
            _vec3(rec["position_m"], "position_m", BOUND_M)
        surfaces = list(_optional_records(model, "surface_probes"))
        for ident, rec in surfaces:
            _check_keys(rec, ("id", "position_m"), ident)
            pos = _vec3(rec["position_m"], "position_m", BOUND_M)
            p_frac = tuple(Fraction(x) for x in pos)
            _, s_dec = sphere.signed_radial_distance_dec(p_frac)
            if abs(s_dec) > sphere.surface_membership_tolerance_dec(p_frac):
                raise ValueError(
                    f"surface_probe {ident} does not lie on the conducting sphere (radial offset {float(s_dec):.3g} m)"
                )
        forces = list(_optional_records(model, "charge_force_observations"))
        for ident, rec in forces:
            _check_keys(rec, ("id", "charge_id"), ident)
            if not isinstance(rec["charge_id"], str) or rec["charge_id"] not in charge_ids:
                raise ValueError(f"charge_force_observation {ident} references unknown charge_id")
    else:
        from .conducting_cavity import ConductingCavityShell, SURFACES

        exact_keys(
            model,
            ("cavity", "free_charges"),
            ("probes", "surface_probes", "charge_force_observations"),
        )
        crec = model["cavity"]
        if not isinstance(crec, dict):
            raise ValueError("cavity must be an object")
        exact_keys(
            crec,
            ("center_m", "inner_radius_m", "outer_radius_m", "boundary"),
            ("net_conductor_charge_C",),
        )
        if crec["boundary"] == "isolated_charged" and "net_conductor_charge_C" not in crec:
            raise ValueError("isolated_charged cavity requires net_conductor_charge_C")
        if crec["boundary"] != "isolated_charged" and "net_conductor_charge_C" in crec:
            raise ValueError(f"{crec['boundary']} cavity must not supply net_conductor_charge_C")
        cavity = ConductingCavityShell(
            center_m=crec["center_m"],
            inner_radius_m=crec["inner_radius_m"],
            outer_radius_m=crec["outer_radius_m"],
            boundary=crec["boundary"],
            net_conductor_charge_C=crec.get("net_conductor_charge_C"),
        )
        charge_ids = set()
        for ident, rec in _records(model, "free_charges"):
            _check_keys(rec, ("id", "position_m", "charge_C"), ident)
            pos = _vec3(rec["position_m"], "position_m", BOUND_M)
            _val_number(rec["charge_C"], "charge_C")
            pos_frac = tuple(Fraction(x) for x in pos)
            _, r_dec = cavity.radial_distance_dec(pos_frac)
            with localcontext() as ctx:
                ctx.prec = 64
                s_in = r_dec - Decimal.from_float(cavity.inner_radius_m)
            if s_in >= -cavity.surface_exclusion_tolerance_dec(pos_frac, cavity.inner_radius_m):
                raise ValueError(
                    f"free charge {ident} must lie strictly inside the spherical cavity (r < inner_radius_m)"
                )
            charge_ids.add(ident)
        probes = list(_optional_records(model, "probes"))
        for ident, rec in probes:
            _check_keys(rec, ("id", "position_m"), ident)
            _vec3(rec["position_m"], "position_m", BOUND_M)
        surfaces = list(_optional_records(model, "surface_probes"))
        for ident, rec in surfaces:
            _check_keys(rec, ("id", "surface", "position_m"), ident)
            if rec["surface"] not in SURFACES:
                raise ValueError(f"surface_probe {ident} surface must be one of {SURFACES}")
            pos = _vec3(rec["position_m"], "position_m", BOUND_M)
            p_frac = tuple(Fraction(x) for x in pos)
            _, r_dec = cavity.radial_distance_dec(p_frac)
            target_r = cavity.inner_radius_m if rec["surface"] == "inner" else cavity.outer_radius_m
            with localcontext() as ctx:
                ctx.prec = 64
                s_dec = r_dec - Decimal.from_float(target_r)
            if abs(s_dec) > cavity.surface_membership_tolerance_dec(p_frac, target_r):
                raise ValueError(
                    f"surface_probe {ident} does not lie on the {rec['surface']} conducting surface "
                    f"(radial offset {float(s_dec):.3g} m)"
                )
        forces = list(_optional_records(model, "charge_force_observations"))
        for ident, rec in forces:
            _check_keys(rec, ("id", "charge_id"), ident)
            if not isinstance(rec["charge_id"], str) or rec["charge_id"] not in charge_ids:
                raise ValueError(f"charge_force_observation {ident} references unknown charge_id")

    if not probes and not surfaces and not forces:
        raise ValueError(
            "at least one of probes, surface_probes, or charge_force_observations must be nonempty"
        )
    return {"model_version": 1, "kind": kind, **deepcopy(model)}


def _extract_id_records(rows: Any, label: str, *, allow_empty: bool = False) -> tuple[list[str], list[dict]]:
    if not isinstance(rows, list) or (not allow_empty and not rows):
        raise ValueError(f"{label} must be a {'list' if allow_empty else 'nonempty list'}")
    ids: list[str] = []
    stripped: list[dict] = []
    for idx, item in enumerate(rows):
        if not isinstance(item, dict) or "id" not in item:
            raise ValueError(f"{label}[{idx}] must be an object with an 'id'")
        ident = identifier(item["id"])
        ids.append(ident)
        stripped.append({k: deepcopy(v) for k, v in item.items() if k != "id"})
    return ids, stripped


def _compile_analysis(kind: str, raw_analysis: Any) -> tuple[dict, dict]:
    defaults: dict[str, Any] = {}
    if raw_analysis is None:
        if kind == "lorentz_motion":
            raise ValueError(
                "lorentz_motion requires an explicit analysis block with mode='trajectory', duration_s, and samples"
            )
        defaults["analysis"] = {"mode": "static"}
        return {"analysis_version": 1, "id": "explore_analysis", "mode": "static"}, defaults

    if not isinstance(raw_analysis, dict):
        raise ValueError("analysis must be an object")
    optional = (
        ("duration_s", "samples", "checks", "max_step_s")
        if kind == "lorentz_motion"
        else ("duration_s", "samples", "checks")
    )
    exact_keys(raw_analysis, ("mode",), optional)
    mode = raw_analysis["mode"]
    if mode not in ("static", "trajectory"):
        raise ValueError("analysis.mode must be 'static' or 'trajectory'")
    if kind in ("static_magnetic_field", "static_electromagnetic_field") and mode != "static":
        raise RevisionError("unsupported_analysis", f"{kind} supports only static analysis")
    if kind == "lorentz_motion" and mode != "trajectory":
        raise RevisionError("unsupported_analysis", "lorentz_motion requires trajectory analysis")

    compiled: dict[str, Any] = {"analysis_version": 1, "id": "explore_analysis", "mode": mode}
    if mode == "static":
        if set(raw_analysis) != {"mode"}:
            raise ValueError("static analysis must not include duration_s, samples, checks, or max_step_s")
        return compiled, defaults

    if "duration_s" not in raw_analysis or "samples" not in raw_analysis:
        raise ValueError("trajectory analysis requires duration_s and samples")
    _obs_number(raw_analysis["duration_s"], "duration_s", positive=True)
    samples = raw_analysis["samples"]
    if type(samples) is not int or not 2 <= samples <= 100000:
        raise ValueError("samples must be an integer between 2 and 100000")
    compiled["duration_s"] = raw_analysis["duration_s"]
    compiled["samples"] = samples
    if "checks" in raw_analysis:
        checks = raw_analysis["checks"]
        if not isinstance(checks, dict):
            raise ValueError("analysis.checks must be an object")
        exact_keys(checks, ("position_atol_m", "velocity_atol_m_s", "rtol", "max_normalized_energy_drift"))
        for key, value in checks.items():
            _obs_number(value, key, positive=True)
        compiled["checks"] = deepcopy(checks)
    else:
        compiled["checks"] = deepcopy(DEFAULT_TRAJECTORY_CHECKS)
        defaults["analysis.checks"] = deepcopy(DEFAULT_TRAJECTORY_CHECKS)
    if "max_step_s" in raw_analysis:
        _obs_number(raw_analysis["max_step_s"], "max_step_s", positive=True)
        compiled["max_step_s"] = raw_analysis["max_step_s"]
    return compiled, defaults


def _compile_presentation(
    raw_pres: Any, pres_id: str, *, default_bounds: list[float] | None = None
) -> tuple[dict, bool]:
    fallback_bounds = list(DEFAULT_BOUNDS_M) if default_bounds is None else list(default_bounds)
    if raw_pres is None:
        return {
            "presentation_version": 1,
            "id": pres_id,
            "bounds_m": fallback_bounds,
        }, default_bounds is None
    if not isinstance(raw_pres, dict):
        raise ValueError("presentation must be an object")
    exact_keys(raw_pres, (), ("bounds_m", "camera", "replay_seconds", "entity_order"))
    compiled: dict[str, Any] = {
        "presentation_version": 1,
        "id": pres_id,
        "bounds_m": deepcopy(raw_pres["bounds_m"]) if "bounds_m" in raw_pres else fallback_bounds,
    }
    used_default_bounds = ("bounds_m" not in raw_pres) and (default_bounds is None)
    for key in ("camera", "replay_seconds", "entity_order"):
        if key in raw_pres:
            compiled[key] = deepcopy(raw_pres[key])
    return compiled, used_default_bounds


def _validate_presentation_geometry(pres: dict) -> None:
    """Validate presentation bounds/camera/replay_seconds without constraining entity_order yet."""
    probe = {k: v for k, v in pres.items() if k != "entity_order"}
    model_runs._presentation(probe, {"entities": {}})
    if "entity_order" in pres:
        order = pres["entity_order"]
        if (
            not isinstance(order, list)
            or any(not isinstance(k, str) for k in order)
            or len(order) != len(set(order))
        ):
            raise ValueError("presentation.entity_order must be a list of unique entity IDs")


def _validate_variant_change(change: Any) -> None:
    if not isinstance(change, dict):
        raise ValueError("variant change must be an object")
    op = change.get("operation")
    if op not in _VARIANT_OPERATIONS:
        raise ValueError(
            f"unsupported variant operation: {op!r}; allowed operations: {list(_VARIANT_OPERATIONS)}"
        )
    common = ("operation", "category", "target_id", "expected_role")
    if op == "replace_property":
        exact_keys(change, (*common, "property", "value"), ("expected_value", "provenance"))
    elif op == "add_source":
        exact_keys(change, (*common, "source"), ("provenance",))
    elif op == "remove_source":
        exact_keys(change, common, ("expected_source", "provenance"))
    elif op == "add_particle":
        exact_keys(change, (*common, "particle"), ("provenance",))
    else:
        exact_keys(change, common, ("expected_particle", "provenance"))
    identifier(change["target_id"])
    text(change["category"], "change.category")
    if change["expected_role"] not in ("source", "particle"):
        raise ValueError("change.expected_role must be 'source' or 'particle'")
    if op == "replace_property":
        text(change["property"], "change.property")
        if change["category"] not in _REPLACE_PROPERTY_CATEGORIES:
            raise ValueError(
                f"replace_property category must be one of {list(_REPLACE_PROPERTY_CATEGORIES)}, "
                f"got {change['category']!r}"
            )
    else:
        req_role = "source" if op.endswith("_source") else "particle"
        if change["category"] != "structural_change":
            raise ValueError(
                f"variant operation '{op}' requires category='structural_change', "
                f"got {change['category']!r}"
            )
        if change["expected_role"] != req_role:
            raise ValueError(
                f"variant operation '{op}' requires expected_role='{req_role}', "
                f"got {change['expected_role']!r}"
            )
        if op == "add_source":
            if not isinstance(change["source"], dict):
                raise ValueError("add_source requires 'source' to be an object")
            if "id" in change["source"]:
                raise ValueError(
                    "add_source.source must omit 'id' (the new source ID is specified by change.target_id)"
                )
        elif op == "add_particle":
            if not isinstance(change["particle"], dict):
                raise ValueError("add_particle requires 'particle' to be an object")
            if "id" in change["particle"]:
                raise ValueError(
                    "add_particle.particle must omit 'id' (the new particle ID is specified by change.target_id)"
                )
    if "provenance" in change:
        _validate_provenance(change["provenance"], allow_unknown_or_computed=True)


def _validate_variants_schema(raw_variants: Any, *, inherited_bounds: list[float]) -> list[dict]:
    if raw_variants is None:
        return []
    if not isinstance(raw_variants, list) or not 1 <= len(raw_variants) <= MAX_VARIANTS:
        raise ValueError(f"variants must be a list of 1..{MAX_VARIANTS} objects when provided")
    seen_ids: set[str] = set()
    seen_lower: set[str] = set()
    out = []
    for idx, var in enumerate(raw_variants):
        if not isinstance(var, dict):
            raise ValueError(f"variants[{idx}] must be an object")
        exact_keys(var, ("id", "scenario_intent", "changes"), ("provenance", "presentation"))
        vid = identifier(var["id"])
        if len(vid) > 44:
            raise ValueError(f"variant id '{vid}' must be at most 44 characters")
        if vid in seen_ids or vid.lower() in seen_lower:
            raise ValueError(f"duplicate or case-colliding variant id: {vid}")
        seen_ids.add(vid)
        seen_lower.add(vid.lower())
        if var["scenario_intent"] not in INTENTS:
            raise ValueError(
                f"variant '{vid}' has unknown scenario_intent: {var['scenario_intent']!r}; "
                f"allowed values: {list(INTENTS)}"
            )
        if "provenance" in var:
            _validate_provenance(var["provenance"], allow_unknown_or_computed=True)
        if "presentation" in var:
            if var["presentation"] is None:
                raise ValueError(f"variant '{vid}' presentation must be an object, not null")
            vpres, _ = _compile_presentation(
                var["presentation"], f"pres_{vid}", default_bounds=inherited_bounds
            )
            _validate_presentation_geometry(vpres)
        changes = var["changes"]
        if not isinstance(changes, list) or not 1 <= len(changes) <= 4:
            raise ValueError(f"variant '{vid}' requires 1..4 changes")
        for ch in changes:
            _validate_variant_change(ch)
        out.append(deepcopy(var))
    return out


def _validate_sweeps_schema(raw_sweeps: Any) -> list[dict]:
    if raw_sweeps is None:
        return []
    if not isinstance(raw_sweeps, list) or not 1 <= len(raw_sweeps) <= MAX_SWEEPS:
        raise ValueError(f"sweeps must be a list of 1..{MAX_SWEEPS} objects when provided")
    seen_ids: set[str] = set()
    seen_lower: set[str] = set()
    out = []
    for idx, sw in enumerate(raw_sweeps):
        if not isinstance(sw, dict):
            raise ValueError(f"sweeps[{idx}] must be an object")
        exact_keys(
            sw,
            ("id", "target_id", "expected_role", "category", "property", "values", "scenario_intent"),
            ("expected_value", "provenance"),
        )
        sid = identifier(sw["id"])
        if len(sid) > 39:
            raise ValueError(f"sweep id '{sid}' must be at most 39 characters")
        if sid in seen_ids or sid.lower() in seen_lower:
            raise ValueError(f"duplicate or case-colliding sweep id: {sid}")
        seen_ids.add(sid)
        seen_lower.add(sid.lower())
        identifier(sw["target_id"])
        if sw["expected_role"] not in ("source", "particle"):
            raise ValueError(f"sweep '{sid}' expected_role must be 'source' or 'particle'")
        if sw["scenario_intent"] not in _ALLOWED_SWEEP_INTENTS:
            raise ValueError(
                f"sweep '{sid}' requires hypothetical/illustrative scenario_intent; "
                f"allowed values: {list(_ALLOWED_SWEEP_INTENTS)}"
            )
        if not isinstance(sw["values"], list) or not 1 <= len(sw["values"]) <= sweeps.LIMIT:
            raise ValueError(f"sweep '{sid}' requires 1..{sweeps.LIMIT} values")
        if "provenance" in sw:
            prov = _validate_provenance(sw["provenance"], allow_unknown_or_computed=True)
            if prov["origin"] not in _ALLOWED_SWEEP_ORIGINS:
                raise ValueError(f"sweep '{sid}' provenance origin must be one of {_ALLOWED_SWEEP_ORIGINS}")
        out.append(deepcopy(sw))
    return out


def _preview_parent_snapshot(
    kind: str,
    exp_id: str,
    title: str,
    source_ids: list[str],
    source_props: list[dict],
    particle_ids: list[str],
    particle_props: list[dict],
    provenance: dict,
    interpretation: dict,
) -> dict:
    """Build an in-memory parent snapshot matching ModelStore.import_legacy expansion for preflight."""
    entities: dict[str, dict] = {}
    for sid, raw_p in zip(source_ids, source_props):
        props, prov = validate_and_expand_source(kind, raw_p, provenance)
        entities[sid] = {"role": "source", "properties": props, "provenance": prov}
    for pid, raw_p in zip(particle_ids, particle_props):
        props, prov = validate_and_expand_particle(kind, raw_p, provenance)
        entities[pid] = {"role": "particle", "properties": props, "provenance": prov}
    return {
        "model_format": 1,
        "model_id": exp_id,
        "revision_id": "root",
        "parent": None,
        "title": title,
        "kind": kind,
        "time_origin_s": 0.0,
        "entities": entities,
        "source_order": list(source_ids),
        "particle_order": list(particle_ids),
        "interpretation": deepcopy(interpretation),
        "operation": None,
        "stale_dependencies": [],
    }


def _compile_spec(parsed: dict) -> dict[str, Any]:
    """Validate and compile a decoded explore_version: 1 document in memory."""
    exact_keys(
        parsed,
        ("explore_version", "id", "title", "kind", "provenance", "interpretation", "model"),
        ("observations", "analysis", "presentation", "variants", "sweeps"),
    )
    ver = parsed["explore_version"]
    if type(ver) is not int or ver != EXPLORE_VERSION:
        raise ValueError("only explore_version 1 is supported")
    exp_id = identifier(parsed["id"])
    if len(exp_id) > 48:
        raise ValueError("explore id must be at most 48 characters")
    text(parsed["title"], "title")
    kind = parsed["kind"]
    if not isinstance(kind, str) or kind not in SUPPORTED_KINDS:
        raise ValueError(f"unsupported explore kind: {kind!r}; allowed kinds: {list(SUPPORTED_KINDS)}")

    provenance = _validate_provenance(
        parsed["provenance"],
        allow_unknown_or_computed=False,
    )
    interpretation, used_default_reqs = _validate_interpretation(parsed["interpretation"], kind)
    defaults_applied: dict[str, Any] = {}
    if used_default_reqs:
        defaults_applied["interpretation.requirements"] = list(interpretation["requirements"])

    if kind in CONDUCTOR_KINDS:
        forbidden = [k for k in ("observations", "analysis", "presentation", "variants", "sweeps") if k in parsed]
        if forbidden:
            raise ValueError(
                f"{kind} explore specifications declare probes/force observations inside 'model' "
                f"and do not accept top-level {forbidden}"
            )
        packet = _validate_conductor_model(kind, parsed["model"])
        blocking: list[str] = []
        unsupported_reqs = [r for r in interpretation["requirements"] if r not in CONDUCTOR_REQUIREMENTS]
        if unsupported_reqs:
            blocking.append(f"unsupported_physics: {unsupported_reqs}")
        unresolved = [x["description"] for x in interpretation["unresolved"] if x["affects"] in ("all", "static")]
        if unresolved:
            blocking.append(f"incomplete_physics: {unresolved}")
        return {
            "category": "conductor",
            "id": exp_id,
            "title": parsed["title"],
            "kind": kind,
            "provenance": provenance,
            "interpretation": interpretation,
            "defaults_applied": defaults_applied,
            "packet": packet,
            "blocking_reasons": blocking,
        }

    # Named-model kinds
    if "observations" not in parsed:
        raise ValueError(f"{kind} explore specification requires a nonempty 'observations' array")
    obs = parsed["observations"]
    if not isinstance(obs, list) or not obs:
        raise ValueError("observations must be a nonempty array")

    for opt_key in ("analysis", "presentation", "variants", "sweeps"):
        if opt_key in parsed and parsed[opt_key] is None:
            raise ValueError(f"'{opt_key}' must not be null; omit it to use defaults")

    analysis, analysis_defaults = _compile_analysis(kind, parsed.get("analysis"))
    defaults_applied.update(analysis_defaults)
    presentation, used_default_pres = _compile_presentation(parsed.get("presentation"), "explore_view")
    if used_default_pres:
        defaults_applied["presentation.bounds_m"] = list(presentation["bounds_m"])
    _validate_presentation_geometry(presentation)

    variants = _validate_variants_schema(
        parsed.get("variants"), inherited_bounds=presentation["bounds_m"]
    )
    sweep_specs = _validate_sweeps_schema(parsed.get("sweeps"))
    for sw in sweep_specs:
        sw_prov = sw.get("provenance", provenance)
        if sw_prov["origin"] not in _ALLOWED_SWEEP_ORIGINS:
            raise ValueError(
                f"sweep '{sw['id']}' effective provenance origin '{sw_prov['origin']}' "
                f"must be one of {_ALLOWED_SWEEP_ORIGINS}"
            )

    model = parsed["model"]
    if not isinstance(model, dict):
        raise ValueError("model must be an object")

    if kind in ("electric", "gravity"):
        exact_keys(model, ("sources",), ("particles",))
        source_ids, sources_stripped = _extract_id_records(model["sources"], "model.sources")
        particle_ids, particles_stripped = _extract_id_records(
            model.get("particles", []), "model.particles", allow_empty=True
        )
        all_ids = source_ids + particle_ids
        if len(all_ids) != len(set(all_ids)):
            raise RevisionError("duplicate_identity", "entity IDs must be unique across sources and particles")
        compiled_source: dict[str, Any] = {
            "schema_version": 1,
            "title": parsed["title"],
            "kind": kind,
            "sources": sources_stripped,
            "particles": particles_stripped,
            "bounds_m": list(presentation["bounds_m"]),
        }
        if particles_stripped:
            compiled_source["duration_s"] = analysis.get("duration_s", 1.0)
            compiled_source["samples"] = analysis.get("samples", 2)
        scene_from_dict(compiled_source)
        preview_sources, preview_particles = sources_stripped, particles_stripped
    elif kind == "static_magnetic_field":
        exact_keys(model, ("sources",))
        source_ids, sources_stripped = _extract_id_records(model["sources"], "model.sources")
        if len(source_ids) != len(set(source_ids)):
            raise RevisionError("duplicate_identity", "source IDs must be unique")
        particle_ids, particles_stripped = [], []
        compiled_source = {
            "model_version": 1,
            "kind": "static_magnetic_field",
            "sources": deepcopy(model["sources"]),
            "probes": [{"id": "p_import", "position_m": [0.0, 0.0, 0.0]}],
        }
        from .magnetic_probes import validate_packet as validate_magnetic_packet

        validate_magnetic_packet(compiled_source)
        preview_sources, preview_particles = sources_stripped, particles_stripped
    elif kind == "static_electromagnetic_field":
        exact_keys(model, ("magnetic_sources", "electric_sources"))
        mag_ids, mag_stripped = _extract_id_records(model["magnetic_sources"], "model.magnetic_sources")
        elec_ids, elec_stripped = _extract_id_records(model["electric_sources"], "model.electric_sources")
        source_ids = mag_ids + elec_ids
        if len(source_ids) != len(set(source_ids)):
            raise RevisionError("duplicate_identity", "source IDs must be unique across magnetic and electric sources")
        particle_ids, particles_stripped = [], []
        compiled_source = {
            "model_version": 3,
            "kind": "static_electromagnetic_field",
            "sources": deepcopy(model["magnetic_sources"]),
            "electric_sources": deepcopy(model["electric_sources"]),
            "probes": [{"id": "p_import", "position_m": [0.0, 0.0, 0.0]}],
            "force_observations": [
                {"id": "f_import", "probe_id": "p_import", "charge_C": 1.0, "velocity_m_s": [0.0, 0.0, 0.0]}
            ],
        }
        from .magnetic_probes import validate_packet as validate_magnetic_packet

        validate_magnetic_packet(compiled_source)
        preview_sources, preview_particles = mag_stripped + elec_stripped, particles_stripped
    else:  # lorentz_motion
        exact_keys(model, ("magnetic_sources", "particles"), ("electric_sources",))
        mag_ids, mag_stripped = _extract_id_records(model["magnetic_sources"], "model.magnetic_sources")
        elec_ids, elec_stripped = _extract_id_records(
            model.get("electric_sources", []), "model.electric_sources", allow_empty=True
        )
        particle_ids, particles_stripped = _extract_id_records(model["particles"], "model.particles")
        source_ids = mag_ids + elec_ids
        all_ids = source_ids + particle_ids
        if len(all_ids) != len(set(all_ids)):
            raise RevisionError("duplicate_identity", "entity IDs must be unique across sources and particles")
        compiled_source = {
            "model_version": 1,
            "kind": "lorentz_motion",
            "magnetic_sources": deepcopy(model["magnetic_sources"]),
            "electric_sources": deepcopy(model.get("electric_sources", [])),
            "particles": deepcopy(model["particles"]),
            "time": {
                "duration_s": analysis["duration_s"],
                "samples": analysis["samples"],
            },
        }
        from .lorentz_dynamics import validate_model as validate_lorentz_model

        validate_lorentz_model(compiled_source)
        preview_sources, preview_particles = mag_stripped + elec_stripped, particles_stripped

    compiled_source_bytes = encode(compiled_source)
    assignment = {
        "import_version": 1,
        "model_id": exp_id,
        "revision_id": "root",
        "source_sha256": sha256(compiled_source_bytes),
        "source_ids": source_ids,
        "particle_ids": particle_ids,
        "default_origin": provenance,
        "interpretation": interpretation,
    }
    investigation = {
        "investigation_version": 1,
        "id": "explore_inv",
        "model_id": exp_id,
        "observations": deepcopy(obs),
    }

    blocking = []
    unsupported_reqs = [r for r in interpretation["requirements"] if r not in REQUIREMENTS]
    if unsupported_reqs:
        blocking.append(f"unsupported_physics: {unsupported_reqs}")
    unresolved = [x["description"] for x in interpretation["unresolved"] if x["affects"] in ("all", analysis["mode"])]
    if unresolved:
        blocking.append(f"incomplete_physics: {unresolved}")

    # Preflight-validate baseline presentation, sweeps, and full observation/analysis lowering unconditionally.
    preview_parent = _preview_parent_snapshot(
        kind,
        exp_id,
        parsed["title"],
        source_ids,
        preview_sources,
        particle_ids,
        preview_particles,
        provenance,
        interpretation,
    )
    model_runs._presentation(presentation, preview_parent)
    dummy_ref = {"model_id": exp_id, "revision_id": "root", "sha256": "0" * 64}
    preview_sw_resolved: list[str] = []
    for sw in sweep_specs:
        sw_spec, sw_resolved = _compile_sweep_spec(sw, dummy_ref, preview_parent, provenance)
        sweeps.validate_spec(sw_spec, preview_parent)
        if sw_resolved:
            preview_sw_resolved.append(f"{sw['id']}:{sw['target_id']}.{sw['property']}")
    preview_var_resolved: list[str] = []
    for var in variants:
        var_prov = var.get("provenance", provenance)
        for ch in var["changes"]:
            c_prov = ch.get("provenance", var_prov)
            if ch["operation"] == "add_source":
                validate_and_expand_source(kind, ch["source"], c_prov)
            elif ch["operation"] == "add_particle":
                validate_and_expand_particle(kind, ch["particle"], c_prov)
        try:
            _, var_notes = _compile_variant_proposal(var, dummy_ref, preview_parent, provenance)
            preview_var_resolved.extend(var_notes)
        except RevisionError:
            pass
    # Sanitize only unresolved/requirements when preflight-checking observations & analysis schema.
    sanitized_parent = deepcopy(preview_parent)
    sanitized_parent["interpretation"]["requirements"] = list(REQUIREMENTS)
    sanitized_parent["interpretation"]["unresolved"] = []
    model_runs.lower(sanitized_parent, investigation, analysis, presentation)

    return {
        "category": "named_model",
        "id": exp_id,
        "title": parsed["title"],
        "kind": kind,
        "provenance": provenance,
        "interpretation": interpretation,
        "defaults_applied": defaults_applied,
        "preview_resolved_var_expected": preview_var_resolved,
        "preview_resolved_sw_expected": preview_sw_resolved,
        "source": compiled_source,
        "source_bytes": compiled_source_bytes,
        "assignment": assignment,
        "investigation": investigation,
        "analysis": analysis,
        "presentation": presentation,
        "variants": variants,
        "sweeps": sweep_specs,
        "blocking_reasons": blocking,
    }


def _resolve_expected_value(root_revision: dict, target_id: str, expected_role: str, prop: str) -> Any:
    ent = root_revision["entities"].get(target_id)
    if ent is None or ent["role"] != expected_role:
        raise RevisionError("wrong_role", f"target '{target_id}' is missing or does not have role '{expected_role}'")
    if prop not in ent["properties"]:
        raise RevisionError("unknown_property", f"target '{target_id}' has no property '{prop}'")
    return deepcopy(ent["properties"][prop])


def _resolve_expected_entity(root_revision: dict, target_id: str, expected_role: str) -> dict:
    ent = root_revision["entities"].get(target_id)
    if ent is None or ent["role"] != expected_role:
        raise RevisionError("wrong_role", f"target '{target_id}' is missing or does not have role '{expected_role}'")
    return deepcopy(ent["properties"])


def _compile_variant_proposal(
    variant: dict, root_ref: dict, root_revision: dict, default_prov: dict
) -> tuple[dict, list[str]]:
    vid = variant["id"]
    var_prov = variant.get("provenance", default_prov)
    changes = variant["changes"]
    resolved_notes: list[str] = []

    def _expand_change(ch: dict) -> dict:
        op = ch["operation"]
        tid = ch["target_id"]
        role = ch["expected_role"]
        c_prov = deepcopy(ch.get("provenance", var_prov))
        if op == "replace_property":
            if "expected_value" in ch:
                exp_val = deepcopy(ch["expected_value"])
            else:
                exp_val = _resolve_expected_value(root_revision, tid, role, ch["property"])
                resolved_notes.append(f"{vid}:{tid}.{ch['property']}")
            return {
                "operation": "replace_property",
                "category": ch["category"],
                "target_id": tid,
                "expected_role": role,
                "property": ch["property"],
                "expected_value": exp_val,
                "value": deepcopy(ch["value"]),
                "provenance": c_prov,
            }
        if op == "add_source":
            return {
                "operation": "add_source",
                "category": ch["category"],
                "target_id": tid,
                "expected_role": role,
                "source": deepcopy(ch["source"]),
                "provenance": c_prov,
            }
        if op == "remove_source":
            if "expected_source" in ch:
                exp_src = deepcopy(ch["expected_source"])
            else:
                exp_src = _resolve_expected_entity(root_revision, tid, role)
                resolved_notes.append(f"{vid}:{tid}")
            return {
                "operation": "remove_source",
                "category": ch["category"],
                "target_id": tid,
                "expected_role": role,
                "expected_source": exp_src,
                "provenance": c_prov,
            }
        if op == "add_particle":
            return {
                "operation": "add_particle",
                "category": ch["category"],
                "target_id": tid,
                "expected_role": role,
                "particle": deepcopy(ch["particle"]),
                "provenance": c_prov,
            }
        # remove_particle
        if "expected_particle" in ch:
            exp_part = deepcopy(ch["expected_particle"])
        else:
            exp_part = _resolve_expected_entity(root_revision, tid, role)
            resolved_notes.append(f"{vid}:{tid}")
        return {
            "operation": "remove_particle",
            "category": ch["category"],
            "target_id": tid,
            "expected_role": role,
            "expected_particle": exp_part,
            "provenance": c_prov,
        }

    expanded = [_expand_change(ch) for ch in changes]
    pid = f"var-{vid}"
    rid = f"var-{vid}"
    if len(expanded) == 1:
        only = expanded[0]
        if only["operation"] == "replace_property":
            proposal = {
                "proposal_version": 1,
                "proposal_id": pid,
                "revision_id": rid,
                "parent": deepcopy(root_ref),
                "category": only["category"],
                "target_id": only["target_id"],
                "expected_role": only["expected_role"],
                "property": only["property"],
                "expected_value": only["expected_value"],
                "value": only["value"],
                "scenario_intent": variant["scenario_intent"],
                "provenance": only["provenance"],
            }
        else:
            proposal = {
                "proposal_version": 2,
                "proposal_id": pid,
                "revision_id": rid,
                "parent": deepcopy(root_ref),
                "category": only["category"],
                "operation": only["operation"],
                "target_id": only["target_id"],
                "expected_role": only["expected_role"],
                "scenario_intent": variant["scenario_intent"],
                "provenance": only["provenance"],
            }
            for key in ("source", "expected_source", "particle", "expected_particle"):
                if key in only:
                    proposal[key] = only[key]
    else:
        proposal = {
            "proposal_version": 3,
            "proposal_id": pid,
            "revision_id": rid,
            "parent": deepcopy(root_ref),
            "category": "atomic_change",
            "scenario_intent": variant["scenario_intent"],
            "changes": expanded,
        }
    return proposal, resolved_notes


def _derive_expected_variant(
    root_revision: dict, proposal: dict, root_ref: dict, known_ids: set[str]
) -> dict:
    """Recompute the exact expected descendant revision for a V1, V2, or V3 proposal."""
    pver = proposal["proposal_version"]
    if pver == 1:
        return derive_v1(root_revision, proposal, root_ref)
    if pver == 2:
        if (
            proposal.get("expected_role") == "particle"
            and proposal.get("operation") in ("add_particle", "remove_particle")
        ):
            from .particle_revisions import _candidate as derive_v2
        else:
            from .structural_revisions import _candidate as derive_v2
        return derive_v2(root_revision, proposal, root_ref, set(known_ids))
    from .atomic_revisions import _candidate as derive_v3

    return derive_v3(root_revision, proposal, root_ref, set(known_ids))


def _compile_sweep_spec(
    sw: dict, root_ref: dict, root_revision: dict, default_prov: dict
) -> tuple[dict, bool]:
    resolved_expected = "expected_value" not in sw
    exp_val = (
        _resolve_expected_value(root_revision, sw["target_id"], sw["expected_role"], sw["property"])
        if resolved_expected
        else deepcopy(sw["expected_value"])
    )
    spec = {
        "sweep_version": 1,
        "id": sw["id"],
        "parent": deepcopy(root_ref),
        "target_id": sw["target_id"],
        "expected_role": sw["expected_role"],
        "category": sw["category"],
        "property": sw["property"],
        "expected_value": exp_val,
        "values": deepcopy(sw["values"]),
        "scenario_intent": sw["scenario_intent"],
        "provenance": deepcopy(sw.get("provenance", default_prov)),
    }
    return spec, resolved_expected


def _extract_run_observations(run_dir: Path, revision: dict, inspected_val: Any) -> list[dict]:
    if inspected_val is None:
        return []
    kind = revision["kind"]
    if kind in ("static_magnetic_field", "static_electromagnetic_field"):
        mapping = decode((run_dir / "mapping.json").read_bytes())
        if "native_packets" in mapping:
            return deepcopy(inspected_val.get("results", []))
        return deepcopy(model_runs._magnetic_observation_rows(inspected_val).get("results", []))
    if kind == "lorentz_motion":
        obs_doc = decode((run_dir / "native/observations.json").read_bytes())
        return deepcopy(obs_doc.get("results", []))
    return deepcopy(inspected_val.get("results", []))


def _evaluate_conductor(kind: str, packet_bytes: bytes) -> dict:
    if kind == "grounded_conducting_plane":
        from .grounded_plane import evaluate
    elif kind == "conducting_sphere":
        from .conducting_sphere import evaluate
    else:
        from .conducting_cavity import evaluate
    return evaluate(packet_bytes)


def _implementation_hashes() -> dict[str, str]:
    return {p.name: sha256(p.read_bytes()) for p in sorted(Path(__file__).parent.glob("*.py"))}


_ADMITTED_COMPARISONS = ("variant_minus_baseline", "separate_event_states_not_equal_times")


def _is_complete_comparison(cmp_doc: dict, requested_ids: list[str]) -> bool:
    measurements = cmp_doc.get("measurements")
    return (
        cmp_doc.get("status") == "complete"
        and isinstance(measurements, list)
        and [m.get("id") for m in measurements] == requested_ids
        and all(m.get("comparison") in _ADMITTED_COMPARISONS for m in measurements)
    )


_EXPECTED_EVALUATION = {
    "interpretation_fidelity": "author recorded; not automatically certified",
    "physical_correctness": "see native diagnostics and applicable reference checks",
    "simulation_coverage": "explicit per-analysis and per-request outcomes",
    "educational_usefulness": "awaiting teacher task feedback",
    "textbook_answer_completeness": "optional; not graded",
}
_REJECTED_RUN_ENTRIES = {
    "analysis.json",
    "integrity.json",
    "investigation.json",
    "presentation.json",
    "reference.json",
    "revision.json",
    "run.json",
    "summary.json",
}
_EXECUTED_RUN_ENTRIES = _REJECTED_RUN_ENTRIES | {"mapping.json", "native"}


def _expected_pending(proposal_id: str, prop_bytes: bytes) -> dict[str, Any]:
    return {
        "proposal_id": proposal_id,
        "proposal_sha256": sha256(prop_bytes),
        "status": "pending",
        "numerical_work": "not_run",
    }


def _expected_decision(
    proposal_id: str,
    prop_bytes: bytes,
    *,
    accepted_ref: dict | None = None,
    exc: Exception | None = None,
) -> dict[str, Any]:
    base = {
        "proposal_id": proposal_id,
        "proposal_sha256": sha256(prop_bytes),
        "numerical_work": "not_run",
    }
    if accepted_ref is not None:
        return {
            **base,
            "status": "accepted",
            "reference": accepted_ref,
            "qualification": "construction_only",
            "plan": "rebuild_existing_source_assembly; revalidate_each_analysis; fresh_numerical_results",
        }
    return {
        **base,
        "status": "no_op" if getattr(exc, "code", "") == "no_op" else "rejected",
        "code": getattr(exc, "code", "invalid_proposal"),
        "reason": str(exc),
    }


def _verify_run_dir_and_summary(
    run_dir: Path, revision: dict, inv: dict, ana: dict, pres: dict, summary: dict
) -> None:
    """Enforce exact run directory inventory and strict summary keys/status semantics."""
    status = summary.get("status")
    if status == "rejected":
        if {p.name for p in run_dir.iterdir()} != _REJECTED_RUN_ENTRIES:
            raise RevisionError("explore_integrity", f"rejected run '{run_dir.name}' has unexpected top-level files")
        if (
            set(summary) != {"status", "execution_complete", "request_statuses", "evaluation", "code", "reason"}
            or summary.get("execution_complete") is not False
            or summary.get("request_statuses") != {}
            or not _exact_json_equal(summary.get("evaluation"), _EXPECTED_EVALUATION)
        ):
            raise RevisionError("explore_integrity", "rejected run summary.json has unexpected keys or values")
        try:
            model_runs.lower(revision, inv, ana, pres)
        except (RevisionError, ValueError) as exc:
            exp_code = getattr(exc, "code", "invalid_analysis")
            if summary.get("code") != exp_code or summary.get("reason") != str(exc):
                raise RevisionError(
                    "explore_integrity",
                    f"rejected run code/reason disagrees with native lowering ({exp_code}: {exc})",
                ) from exc
        else:
            raise RevisionError("explore_integrity", "run recorded as rejected actually passes native lowering")
    else:
        if {p.name for p in run_dir.iterdir()} != _EXECUTED_RUN_ENTRIES:
            raise RevisionError("explore_integrity", f"executed run '{run_dir.name}' has unexpected top-level files")
        if "code" in summary or "reason" in summary:
            raise RevisionError("explore_integrity", f"non-rejected run '{run_dir.name}' must not carry code or reason")


def _expected_apply_report_bytes(outcome: dict) -> bytes:
    lines = [
        "# Native revision-and-view attempt",
        "",
        f"Status: **{outcome['status']}**",
        "",
        "The exact proposal and reused settings are retained in inputs/.",
        "A native accepted revision is construction-valid, not a numerical certification.",
        "No source facts, launch conditions, tolerances or requested measurements were silently changed.",
        "",
    ]
    decision = outcome.get("decision", {})
    lines += [f"Revision decision: {decision.get('status', 'not available')}"]
    if decision.get("reference"):
        lines += [
            f"Model: {decision['reference']['model_id']}",
            f"Revision: {decision['reference']['revision_id']}",
        ]
    calculation = outcome.get("calculation", {})
    if calculation:
        lines += [
            "",
            f"Calculation: {calculation['status']}",
            f"Unfulfilled requests: {calculation.get('unfulfilled_requests', {})}",
            "Full numerical evidence is in run/; that directory remains sealed.",
        ]
    presentation = outcome.get("presentation", {})
    lines += ["", f"Presentation: {presentation.get('status', 'not_requested')}"]
    if presentation.get("reason"):
        lines += [str(presentation["reason"])]
    lines += [
        "",
        "A scenario change is not a physical transition in time.",
        "Interpretation fidelity, numerical checks, coverage and teacher usefulness remain separate.",
        "Textbook-answer completeness is optional. This run is not independent review.",
        "",
    ]
    return "\n".join(lines).encode("utf-8")


def _verify_apply_artifacts(
    apply_dir: Path,
    vid: str,
    exp_prop_bytes: bytes,
    exp_vpres_bytes: bytes,
    expected_compiled_bytes: dict[str, bytes],
    base_dir: Path,
    root_ref: dict,
    has_pres_override: bool,
    decision: dict,
    outcome: dict,
    child_sum: dict | None,
) -> None:
    """Verify exact apply/ directory inventory and auxiliary records against native bindings."""
    inputs_dir = apply_dir / "inputs"
    expected_inputs = {"proposal.json", "investigation.json", "analysis.json", "presentation.json", "template.json"}
    if not inputs_dir.is_dir() or {p.name for p in inputs_dir.iterdir()} != expected_inputs:
        raise RevisionError("explore_integrity", f"variant '{vid}' apply/inputs/ has unexpected files")

    if decision.get("status") == "accepted":
        expected_apply_entries = {
            "inputs",
            "started.json",
            "decision.json",
            "reference.json",
            "run",
            "run.REPORT.md",
            "calculation.json",
            "outcome.json",
            "REPORT.md",
        }
    else:
        expected_apply_entries = {"inputs", "started.json", "decision.json", "outcome.json", "REPORT.md"}
    if {p.name for p in apply_dir.iterdir()} != expected_apply_entries:
        raise RevisionError("explore_integrity", f"variant '{vid}' apply/ has unexpected files")

    template = decode((inputs_dir / "template.json").read_bytes())
    if not isinstance(template, dict):
        raise RevisionError("explore_integrity", f"variant '{vid}' template.json must be an object")
    expected_tpl_keys = {"run_id", "reference", "root_reference", "integrity_sha256", "settings_sha256", "reuse"}
    if has_pres_override:
        expected_tpl_keys.add("explicit_overrides")
    if set(template) != expected_tpl_keys:
        raise RevisionError("explore_integrity", f"variant '{vid}' template.json has unexpected keys")
    expected_settings_sha = {
        k: sha256(expected_compiled_bytes[k]) for k in ("investigation.json", "analysis.json", "presentation.json")
    }
    if (
        template["run_id"] != "baseline"
        or template["reference"] != root_ref
        or template["root_reference"] != root_ref
        or template["integrity_sha256"] != sha256((base_dir / "integrity.json").read_bytes())
        or template["settings_sha256"] != expected_settings_sha
        or template["reuse"] != "settings only; fresh calculations, no inherited numerical pass"
    ):
        raise RevisionError("explore_integrity", f"variant '{vid}' template.json disagrees with baseline settings")
    if has_pres_override:
        ov = template["explicit_overrides"]
        if (
            not isinstance(ov, dict)
            or set(ov) != {"presentation.json"}
            or not isinstance(ov["presentation.json"], dict)
            or set(ov["presentation.json"]) != {"source", "sha256", "replaces_sha256"}
            or not isinstance(ov["presentation.json"]["source"], str)
            or ov["presentation.json"]["sha256"] != sha256(exp_vpres_bytes)
            or ov["presentation.json"]["replaces_sha256"] != expected_settings_sha["presentation.json"]
        ):
            raise RevisionError("explore_integrity", f"variant '{vid}' template explicit_overrides disagrees")

    started = decode((apply_dir / "started.json").read_bytes())
    expected_input_hashes = {p.name: sha256(p.read_bytes()) for p in sorted(inputs_dir.iterdir())}
    expected_started = {
        "workflow_version": 1,
        "status": "started",
        "run_id": f"var-{vid}",
        "input_sha256": expected_input_hashes,
        "view_requested": False,
        "render_requested": False,
        "sample_index": 0,
        "meaning": "Only outcome.json completes this attempt; never infer success from accepted revision alone.",
    }
    if not _exact_json_equal(started, expected_started):
        raise RevisionError("explore_integrity", f"variant '{vid}' started.json disagrees with apply inputs")

    expected_outcome_keys = {
        "workflow_version",
        "status",
        "output",
        "decision",
        "presentation",
        "settings_from",
        "verification",
    }
    if decision.get("status") == "accepted":
        expected_outcome_keys |= {"calculation", "recorded_run"}
    if not isinstance(outcome, dict) or set(outcome) != expected_outcome_keys:
        raise RevisionError("explore_integrity", f"variant '{vid}' outcome.json has unexpected keys")
    if (
        type(outcome["workflow_version"]) is not int
        or outcome["workflow_version"] != 1
        or not isinstance(outcome["output"], str)
        or not outcome["output"].strip()
        or not _exact_json_equal(outcome["presentation"], {"status": "not_requested"})
        or not _exact_json_equal(outcome["settings_from"], template)
        or outcome["verification"] != "native checks, not independent source/correctness review"
    ):
        raise RevisionError("explore_integrity", f"variant '{vid}' outcome.json metadata disagrees with apply record")

    if decision.get("status") == "accepted":
        if decode((apply_dir / "reference.json").read_bytes()) != decision["reference"]:
            raise RevisionError("explore_integrity", f"variant '{vid}' apply/reference.json disagrees with decision")
        calc_doc = decode((apply_dir / "calculation.json").read_bytes())
        if (
            child_sum is None
            or not isinstance(outcome["recorded_run"], str)
            or not outcome["recorded_run"].strip()
            or not _exact_json_equal(calc_doc, child_sum)
            or not _exact_json_equal(outcome["calculation"], child_sum)
        ):
            raise RevisionError("explore_integrity", f"variant '{vid}' calculation.json disagrees with child run summary")

    if (apply_dir / "REPORT.md").read_bytes() != _expected_apply_report_bytes(outcome):
        raise RevisionError("explore_integrity", f"variant '{vid}' apply/REPORT.md disagrees with outcome")


def validate_explore(spec: dict | bytes | bytearray | str | Path) -> dict[str, Any]:
    """Validate an explore_version: 1 document without writing files or running physics."""
    parsed, raw, _ = _load_spec(spec)
    compiled = _compile_spec(parsed)
    defaults = deepcopy(compiled["defaults_applied"])
    if not compiled["blocking_reasons"]:
        if compiled.get("preview_resolved_var_expected"):
            defaults["variant_expected_values"] = list(compiled["preview_resolved_var_expected"])
        if compiled.get("preview_resolved_sw_expected"):
            defaults["sweep_expected_values"] = list(compiled["preview_resolved_sw_expected"])
    return {
        "valid_schema": True,
        "explore_version": EXPLORE_VERSION,
        "id": compiled["id"],
        "kind": compiled["kind"],
        "category": compiled["category"],
        "input_sha256": sha256(raw),
        "runnable": not compiled["blocking_reasons"],
        "blocking_reasons": list(compiled["blocking_reasons"]),
        "defaults_applied": defaults,
        "variant_count": len(compiled.get("variants", [])),
        "sweep_count": len(compiled.get("sweeps", [])),
    }


def run_explore(spec: dict | bytes | bytearray | str | Path, output: str | Path) -> dict[str, Any]:
    """Compile and execute an explore_version: 1 specification into a fresh sealed directory."""
    parsed, raw, source_path = _load_spec(spec)
    output_dir = windows_long_path(output)
    if source_path is not None:
        norm_out = windows_long_path(output_dir, threshold=0).resolve()
        norm_src = windows_long_path(source_path, threshold=0).resolve()
        if (
            norm_out == norm_src
            or norm_src.is_relative_to(norm_out)
            or (output_dir.exists() and source_path.exists() and source_path.samefile(output_dir))
        ):
            raise ValueError("output must not overwrite or enclose the input specification")
    protect_saved_evidence(output_dir, new_directory=True)
    compiled = _compile_spec(parsed)

    # Create fresh sealed workspace; remove any unsealed partial directory on unexpected failure.
    created_output = False
    try:
        output_dir.mkdir(parents=True, exist_ok=False)
        created_output = True
        return _execute_compiled_explore(compiled, raw, output_dir)
    except BaseException:
        if created_output:
            shutil.rmtree(output_dir, ignore_errors=True)
        raise


def _execute_compiled_explore(compiled: dict[str, Any], raw: bytes, output_dir: Path) -> dict[str, Any]:
    inputs_dir = output_dir / "inputs"
    inputs_dir.mkdir()
    put(inputs_dir / "explore.json", raw)
    compiled_dir = output_dir / "compiled"
    compiled_dir.mkdir()

    input_digest = sha256(raw)

    if compiled["category"] == "conductor":
        packet_bytes = encode(compiled["packet"])
        put(compiled_dir / "packet.json", packet_bytes)
        pkt_sha = sha256(packet_bytes)
        if compiled["blocking_reasons"]:
            report: dict[str, Any] = {
                "explore_version": EXPLORE_VERSION,
                "id": compiled["id"],
                "title": compiled["title"],
                "kind": compiled["kind"],
                "category": "conductor",
                "status": "rejected",
                "input_sha256": input_digest,
                "defaults_applied": compiled["defaults_applied"],
                "packet_path": "compiled/packet.json",
                "packet_sha256": pkt_sha,
                "blocking_reasons": list(compiled["blocking_reasons"]),
                "conductor_report": None,
                "scope": _SCOPE_NOTE,
                "verification": _VERIFICATION_NOTE,
                "implementation_sha256": _implementation_hashes(),
            }
        else:
            native_dir = output_dir / "native"
            native_dir.mkdir()
            cond_report = _evaluate_conductor(compiled["kind"], packet_bytes)
            put(native_dir / "result.json", encode(cond_report))
            status = "complete" if cond_report.get("status") == "ok" else "partial"
            report = {
                "explore_version": EXPLORE_VERSION,
                "id": compiled["id"],
                "title": compiled["title"],
                "kind": compiled["kind"],
                "category": "conductor",
                "status": status,
                "input_sha256": input_digest,
                "defaults_applied": compiled["defaults_applied"],
                "packet_path": "compiled/packet.json",
                "packet_sha256": pkt_sha,
                "result_path": "native/result.json",
                "conductor_report": cond_report,
                "scope": _SCOPE_NOTE,
                "verification": _VERIFICATION_NOTE,
                "implementation_sha256": _implementation_hashes(),
            }
        put(output_dir / "explore_report.json", encode(report))
        put(output_dir / "integrity.json", encode({"files": _inventory(output_dir)}))
        return report

    # Named-model compilation & execution
    src_path = compiled_dir / "source.json"
    assign_path = compiled_dir / "assignment.json"
    inv_path = compiled_dir / "investigation.json"
    ana_path = compiled_dir / "analysis.json"
    pres_path = compiled_dir / "presentation.json"
    put(src_path, compiled["source_bytes"])
    put(assign_path, encode(compiled["assignment"]))
    put(inv_path, encode(compiled["investigation"]))
    put(ana_path, encode(compiled["analysis"]))
    put(pres_path, encode(compiled["presentation"]))

    store_dir = output_dir / "store"
    store, root_ref = ModelStore.import_legacy(src_path, assign_path, store_dir)
    root_revision, _ = store.read(root_ref)
    ref_path = compiled_dir / "root.reference.json"
    put(ref_path, encode(root_ref))

    defaults_applied = deepcopy(compiled["defaults_applied"])
    base_dir = output_dir / "baseline"
    model_runs.execute(
        store.path, ref_path, inv_path, ana_path, pres_path, base_dir, run_id="baseline"
    )
    _, base_rev, base_inspected_sum, base_val = model_runs.inspect_run(
        base_dir, expected_reference=root_ref
    )
    base_observations = _extract_run_observations(base_dir, base_rev, base_val)
    baseline_entry: dict[str, Any] = {
        "status": base_inspected_sum["status"],
        "execution_complete": base_inspected_sum["execution_complete"],
        "render_ready": bool(base_inspected_sum.get("render_ready", False)),
        "run_path": "baseline",
        "observations": base_observations,
    }
    if "code" in base_inspected_sum:
        baseline_entry["code"] = base_inspected_sum["code"]
    if "reason" in base_inspected_sum:
        baseline_entry["reason"] = base_inspected_sum["reason"]

    variant_reports: list[dict[str, Any]] = []
    sweep_reports: list[dict[str, Any]] = []
    resolved_var_expected: list[str] = []
    resolved_sw_expected: list[str] = []

    if base_inspected_sum["execution_complete"]:
        if compiled["variants"]:
            comp_var_dir = compiled_dir / "variants"
            variants_root = output_dir / "variants"
            for var in compiled["variants"]:
                vid = var["id"]
                try:
                    proposal, var_notes = _compile_variant_proposal(
                        var, root_ref, root_revision, compiled["provenance"]
                    )
                except RevisionError as exc:
                    variant_reports.append(
                        {
                            "id": vid,
                            "status": "rejected",
                            "decision_status": "rejected",
                            "code": exc.code,
                            "reason": str(exc),
                            "reference": None,
                        }
                    )
                    continue
                comp_var_dir.mkdir(exist_ok=True)
                variants_root.mkdir(exist_ok=True)
                var_dir = variants_root / vid
                var_dir.mkdir()
                resolved_var_expected.extend(var_notes)
                prop_path = comp_var_dir / f"{vid}_proposal.json"
                put(prop_path, encode(proposal))
                var_pres_path = None
                if "presentation" in var:
                    var_pres, _ = _compile_presentation(
                        var["presentation"], f"pres_{vid}", default_bounds=compiled["presentation"]["bounds_m"]
                    )
                    var_pres_path = comp_var_dir / f"{vid}_presentation.json"
                    put(var_pres_path, encode(var_pres))
                apply_dir = var_dir / "apply"
                outcome = model_cli.apply_revision(
                    prop_path,
                    store_path=store.path,
                    using=base_dir,
                    output=apply_dir,
                    run_id=f"var-{vid}",
                    presentation_path=var_pres_path,
                )
                vrow: dict[str, Any] = {
                    "id": vid,
                    "proposal_version": proposal["proposal_version"],
                    "proposal_path": prop_path.relative_to(output_dir).as_posix(),
                    "apply_path": apply_dir.relative_to(output_dir).as_posix(),
                    "status": outcome["status"],
                    "decision_status": outcome["decision"]["status"],
                    "reference": outcome["decision"].get("reference"),
                }
                if outcome["status"] == "complete":
                    cmp = model_runs.compare_runs(base_dir, apply_dir / "run")
                    cmp_path = var_dir / "comparison.json"
                    put(cmp_path, encode(cmp))
                    vrow["comparison_path"] = cmp_path.relative_to(output_dir).as_posix()
                    vrow["comparison_status"] = cmp["status"]
                    vrow["measurements"] = cmp["measurements"]
                    requested_ids = [o["id"] for o in compiled["investigation"]["observations"]]
                    if not _is_complete_comparison(cmp, requested_ids):
                        vrow["status"] = "partial"
                        vrow["reason"] = "native comparison unavailable for at least one observation"
                else:
                    reason = outcome["decision"].get("reason")
                    if not reason and "calculation" in outcome:
                        reason = outcome["calculation"].get("reason")
                    if reason:
                        vrow["reason"] = reason
                variant_reports.append(vrow)

        if compiled["sweeps"]:
            comp_sw_dir = compiled_dir / "sweeps"
            comp_sw_dir.mkdir()
            sweeps_root = output_dir / "sweeps"
            sweeps_root.mkdir()
            for sw in compiled["sweeps"]:
                sid = sw["id"]
                sw_spec, sw_resolved = _compile_sweep_spec(
                    sw, root_ref, root_revision, compiled["provenance"]
                )
                if sw_resolved:
                    resolved_sw_expected.append(f"{sid}:{sw['target_id']}.{sw['property']}")
                sw_spec_path = comp_sw_dir / f"{sid}_spec.json"
                put(sw_spec_path, encode(sw_spec))
                sw_dir = sweeps_root / sid
                sw_report = sweeps.run_sweep(
                    sw_spec_path, store_path=store.path, using=base_dir, output=sw_dir
                )
                members_summary = []
                for m in sw_report["members"]:
                    mrow: dict[str, Any] = {
                        "index": m["index"],
                        "value": m["value"],
                        "revision_id": m["revision_id"],
                        "decision": m["decision"],
                        "status": m["status"],
                        "reference": m.get("reference"),
                    }
                    if "comparison_path" in m:
                        cmp_file = sw_dir / m["comparison_path"]
                        cmp_doc = decode(cmp_file.read_bytes())
                        mrow["comparison_path"] = cmp_file.relative_to(output_dir).as_posix()
                        mrow["comparison_status"] = cmp_doc["status"]
                        mrow["measurements"] = cmp_doc["measurements"]
                    if "reason" in m:
                        mrow["reason"] = m["reason"]
                    members_summary.append(mrow)
                sweep_reports.append(
                    {
                        "id": sid,
                        "spec_path": sw_spec_path.relative_to(output_dir).as_posix(),
                        "sweep_path": sw_dir.relative_to(output_dir).as_posix(),
                        "target_id": sw["target_id"],
                        "property": sw["property"],
                        "expected_value": sw_spec["expected_value"],
                        "status": sw_report["status"],
                        "members": members_summary,
                    }
                )
    else:
        for var in compiled["variants"]:
            variant_reports.append(
                {
                    "id": var["id"],
                    "status": "skipped_baseline_incomplete",
                    "decision_status": "not_attempted",
                    "reference": None,
                    "reason": "baseline run did not complete; variant not executed",
                }
            )
        for sw in compiled["sweeps"]:
            sweep_reports.append(
                {
                    "id": sw["id"],
                    "target_id": sw["target_id"],
                    "property": sw["property"],
                    "status": "skipped_baseline_incomplete",
                    "members": [],
                    "reason": "baseline run did not complete; sweep not executed",
                }
            )

    if resolved_var_expected:
        defaults_applied["variant_expected_values"] = resolved_var_expected
    if resolved_sw_expected:
        defaults_applied["sweep_expected_values"] = resolved_sw_expected

    if not base_inspected_sum["execution_complete"]:
        agg_status = "rejected" if base_inspected_sum["status"] == "rejected" else "partial"
    elif all(v["status"] == "complete" for v in variant_reports) and all(
        s["status"] == "complete" for s in sweep_reports
    ):
        agg_status = "complete"
    else:
        agg_status = "partial"

    report = {
        "explore_version": EXPLORE_VERSION,
        "id": compiled["id"],
        "title": compiled["title"],
        "kind": compiled["kind"],
        "category": "named_model",
        "status": agg_status,
        "input_sha256": input_digest,
        "defaults_applied": defaults_applied,
        "root_reference": root_ref,
        "baseline": baseline_entry,
        "variants": variant_reports,
        "sweeps": sweep_reports,
        "scope": _SCOPE_NOTE,
        "verification": _VERIFICATION_NOTE,
        "implementation_sha256": _implementation_hashes(),
    }
    put(output_dir / "explore_report.json", encode(report))
    put(output_dir / "integrity.json", encode({"files": _inventory(output_dir)}))
    return report


def inspect_explore(output: str | Path) -> dict[str, Any]:
    """Verify cryptographic and semantic integrity of a sealed explore directory."""
    root = windows_long_path(output)
    integrity_path = root / "integrity.json"
    if not integrity_path.is_file():
        raise RevisionError("explore_integrity", "missing integrity.json in explore directory")
    integrity = decode(integrity_path.read_bytes())
    if not isinstance(integrity, dict) or set(integrity) != {"files"}:
        raise RevisionError("explore_integrity", "malformed integrity.json")
    actual_inv = _inventory(root)
    if integrity["files"] != actual_inv:
        raise RevisionError("explore_integrity", "explore file inventory disagrees with integrity.json")

    inputs_dir = root / "inputs"
    explore_input_path = inputs_dir / "explore.json"
    if not explore_input_path.is_file() or {p.name for p in inputs_dir.iterdir()} != {"explore.json"}:
        raise RevisionError("explore_integrity", "inputs/ must contain exactly explore.json")
    raw_input = explore_input_path.read_bytes()
    input_digest = sha256(raw_input)
    parsed = decode(raw_input)
    if not isinstance(parsed, dict):
        raise RevisionError("explore_integrity", "captured inputs/explore.json is not a JSON object")
    compiled = _compile_spec(parsed)

    report = decode((root / "explore_report.json").read_bytes())
    if not isinstance(report, dict):
        raise RevisionError("explore_integrity", "explore_report.json must be a JSON object")
    if type(report.get("explore_version")) is not int or report["explore_version"] != EXPLORE_VERSION:
        raise RevisionError("explore_integrity", "explore_report.json has invalid explore_version")
    if report.get("input_sha256") != input_digest:
        raise RevisionError("explore_integrity", "explore_report.json input_sha256 disagrees with inputs/explore.json")
    if (
        report.get("id") != compiled["id"]
        or report.get("title") != compiled["title"]
        or report.get("kind") != compiled["kind"]
        or report.get("category") != compiled["category"]
    ):
        raise RevisionError("explore_integrity", "explore_report.json identity disagrees with inputs/explore.json")

    impl_hashes = report.get("implementation_sha256")
    if not isinstance(impl_hashes, dict) or not impl_hashes or any(
        not isinstance(k, str)
        or not k.endswith(".py")
        or not isinstance(v, str)
        or re.fullmatch(r"[0-9a-f]{64}", v) is None
        for k, v in impl_hashes.items()
    ):
        raise RevisionError("explore_integrity", "explore_report.json has malformed implementation_sha256")

    if compiled["category"] == "conductor":
        expected_pkt_bytes = encode(compiled["packet"])
        pkt_path = root / "compiled/packet.json"
        if not pkt_path.is_file() or pkt_path.read_bytes() != expected_pkt_bytes:
            raise RevisionError("explore_integrity", "compiled/packet.json disagrees with inputs/explore.json")
        if {p.name for p in (root / "compiled").iterdir()} != {"packet.json"}:
            raise RevisionError("explore_integrity", "unexpected files in compiled/")
        if compiled["blocking_reasons"]:
            expected_top = {"inputs", "compiled", "explore_report.json", "integrity.json"}
            if {p.name for p in root.iterdir()} != expected_top:
                raise RevisionError("explore_integrity", "unexpected top-level entries for rejected conductor explore")
            expected_report = {
                "explore_version": EXPLORE_VERSION,
                "id": compiled["id"],
                "title": compiled["title"],
                "kind": compiled["kind"],
                "category": "conductor",
                "status": "rejected",
                "input_sha256": input_digest,
                "defaults_applied": compiled["defaults_applied"],
                "packet_path": "compiled/packet.json",
                "packet_sha256": sha256(expected_pkt_bytes),
                "blocking_reasons": list(compiled["blocking_reasons"]),
                "conductor_report": None,
                "scope": _SCOPE_NOTE,
                "verification": _VERIFICATION_NOTE,
                "implementation_sha256": impl_hashes,
            }
        else:
            expected_top = {"inputs", "compiled", "native", "explore_report.json", "integrity.json"}
            if {p.name for p in root.iterdir()} != expected_top:
                raise RevisionError("explore_integrity", "unexpected top-level entries for conductor explore")
            if {p.name for p in (root / "native").iterdir()} != {"result.json"}:
                raise RevisionError("explore_integrity", "native/ must contain exactly result.json")
            stored_cond = decode((root / "native/result.json").read_bytes())
            recomputed_cond = _evaluate_conductor(compiled["kind"], expected_pkt_bytes)
            if not _exact_json_equal(stored_cond, recomputed_cond):
                raise RevisionError("explore_integrity", "native/result.json disagrees with conductor evaluation")
            expected_status = "complete" if recomputed_cond.get("status") == "ok" else "partial"
            expected_report = {
                "explore_version": EXPLORE_VERSION,
                "id": compiled["id"],
                "title": compiled["title"],
                "kind": compiled["kind"],
                "category": "conductor",
                "status": expected_status,
                "input_sha256": input_digest,
                "defaults_applied": compiled["defaults_applied"],
                "packet_path": "compiled/packet.json",
                "packet_sha256": sha256(expected_pkt_bytes),
                "result_path": "native/result.json",
                "conductor_report": recomputed_cond,
                "scope": _SCOPE_NOTE,
                "verification": _VERIFICATION_NOTE,
                "implementation_sha256": impl_hashes,
            }
        if not _exact_json_equal(report, expected_report):
            raise RevisionError("explore_integrity", "explore_report.json disagrees with verified conductor artifacts")
        return report

    # Named-model verification
    compiled_dir = root / "compiled"
    expected_compiled_bytes = {
        "source.json": compiled["source_bytes"],
        "assignment.json": encode(compiled["assignment"]),
        "investigation.json": encode(compiled["investigation"]),
        "analysis.json": encode(compiled["analysis"]),
        "presentation.json": encode(compiled["presentation"]),
    }
    for fname, exp_bytes in expected_compiled_bytes.items():
        fpath = compiled_dir / fname
        if not fpath.is_file() or fpath.read_bytes() != exp_bytes:
            raise RevisionError("explore_integrity", f"compiled/{fname} disagrees with inputs/explore.json")

    store_dir = root / "store"
    store = ModelStore(store_dir)
    root_ref = store.info["root"]
    expected_store_info = {
        "model_id": compiled["id"],
        "root": root_ref,
        "source_sha256": sha256(expected_compiled_bytes["source.json"]),
        "import_sha256": sha256(expected_compiled_bytes["assignment.json"]),
    }
    if (
        not _exact_json_equal(store.info, expected_store_info)
        or not (store_dir / "original.json").is_file()
        or (store_dir / "original.json").read_bytes() != expected_compiled_bytes["source.json"]
        or not (store_dir / "import.json").is_file()
        or (store_dir / "import.json").read_bytes() != expected_compiled_bytes["assignment.json"]
    ):
        raise RevisionError("explore_integrity", "store model.json/original.json/import.json disagrees with compiled source/assignment")
    if (compiled_dir / "root.reference.json").read_bytes() != encode(root_ref):
        raise RevisionError("explore_integrity", "compiled/root.reference.json disagrees with store root")
    root_revision, _ = store.read(root_ref)
    if root_revision["model_id"] != compiled["id"] or root_revision["revision_id"] != "root":
        raise RevisionError("explore_integrity", "store root revision identity disagrees with explore input")

    base_dir = root / "baseline"
    base_run, base_rev, base_sum, base_val = model_runs.inspect_run(base_dir, expected_reference=root_ref)
    if base_run.get("run_id") != "baseline":
        raise RevisionError("explore_integrity", "baseline run_id disagrees with expected 'baseline'")
    for fname in ("investigation.json", "analysis.json", "presentation.json"):
        if (base_dir / fname).read_bytes() != expected_compiled_bytes[fname]:
            raise RevisionError("explore_integrity", f"baseline/{fname} disagrees with compiled/{fname}")
    _verify_run_dir_and_summary(
        base_dir,
        root_revision,
        compiled["investigation"],
        compiled["analysis"],
        compiled["presentation"],
        base_sum,
    )
    base_obs = _extract_run_observations(base_dir, base_rev, base_val)
    expected_baseline: dict[str, Any] = {
        "status": base_sum["status"],
        "execution_complete": base_sum["execution_complete"],
        "render_ready": bool(base_sum.get("render_ready", False)),
        "run_path": "baseline",
        "observations": base_obs,
    }
    if "code" in base_sum:
        expected_baseline["code"] = base_sum["code"]
    if "reason" in base_sum:
        expected_baseline["reason"] = base_sum["reason"]

    expected_top = {
        "inputs",
        "compiled",
        "store",
        "baseline",
        "baseline.REPORT.md",
        "explore_report.json",
        "integrity.json",
    }
    expected_compiled_entries = {
        "source.json",
        "assignment.json",
        "investigation.json",
        "analysis.json",
        "presentation.json",
        "root.reference.json",
    }
    expected_revision_dirs = {sha256(b"root")}
    expected_proposal_dirs: set[str] = set()
    requested_ids = [o["id"] for o in compiled["investigation"]["observations"]]
    expected_defaults = deepcopy(compiled["defaults_applied"])
    expected_variants: list[dict[str, Any]] = []
    expected_sweeps: list[dict[str, Any]] = []
    resolved_var_expected: list[str] = []
    resolved_sw_expected: list[str] = []

    if base_sum["execution_complete"]:
        known_ids = set(root_revision["entities"])
        if compiled["variants"]:
            expected_comp_var_files: set[str] = set()
            expected_var_dirs: set[str] = set()
            for var in compiled["variants"]:
                vid = var["id"]
                var_dir = root / "variants" / vid
                try:
                    exp_prop, var_notes = _compile_variant_proposal(
                        var, root_ref, root_revision, compiled["provenance"]
                    )
                except RevisionError as exc:
                    if var_dir.exists():
                        raise RevisionError("explore_integrity", f"unexpected directory for pre-compile rejected variant '{vid}'")
                    expected_variants.append(
                        {
                            "id": vid,
                            "status": "rejected",
                            "decision_status": "rejected",
                            "code": exc.code,
                            "reason": str(exc),
                            "reference": None,
                        }
                    )
                    continue
                expected_var_dirs.add(vid)
                resolved_var_expected.extend(var_notes)
                prop_name = f"{vid}_proposal.json"
                expected_comp_var_files.add(prop_name)
                prop_path = compiled_dir / "variants" / prop_name
                exp_prop_bytes = encode(exp_prop)
                if not prop_path.is_file() or prop_path.read_bytes() != exp_prop_bytes:
                    raise RevisionError("explore_integrity", f"compiled proposal for variant '{vid}' disagrees with input")
                apply_dir = var_dir / "apply"
                if (apply_dir / "inputs/proposal.json").read_bytes() != exp_prop_bytes:
                    raise RevisionError("explore_integrity", f"variant '{vid}' apply input proposal disagrees with compiled proposal")
                has_pres_override = "presentation" in var
                if has_pres_override:
                    pres_name = f"{vid}_presentation.json"
                    expected_comp_var_files.add(pres_name)
                    exp_vpres, _ = _compile_presentation(
                        var["presentation"], f"pres_{vid}", default_bounds=compiled["presentation"]["bounds_m"]
                    )
                    exp_vpres_bytes = encode(exp_vpres)
                    vpres_path = compiled_dir / "variants" / pres_name
                    if not vpres_path.is_file() or vpres_path.read_bytes() != exp_vpres_bytes:
                        raise RevisionError("explore_integrity", f"compiled presentation for variant '{vid}' disagrees")
                else:
                    exp_vpres = compiled["presentation"]
                    exp_vpres_bytes = expected_compiled_bytes["presentation.json"]
                if (apply_dir / "inputs/presentation.json").read_bytes() != exp_vpres_bytes:
                    raise RevisionError("explore_integrity", f"variant '{vid}' apply presentation disagrees")
                for fname in ("investigation.json", "analysis.json"):
                    if (apply_dir / "inputs" / fname).read_bytes() != expected_compiled_bytes[fname]:
                        raise RevisionError("explore_integrity", f"variant '{vid}' apply {fname} disagrees")

                outcome = decode((apply_dir / "outcome.json").read_bytes())
                decision = decode((apply_dir / "decision.json").read_bytes())
                if not _exact_json_equal(outcome.get("decision"), decision):
                    raise RevisionError("explore_integrity", f"variant '{vid}' outcome decision disagrees with decision.json")
                prop_id = f"var-{vid}"
                prop_hash = sha256(prop_id.encode())
                expected_proposal_dirs.add(prop_hash)
                store_prop_dir = store_dir / "proposals" / prop_hash
                if (
                    not (store_prop_dir / "proposal.json").is_file()
                    or (store_prop_dir / "proposal.json").read_bytes() != exp_prop_bytes
                    or not (store_prop_dir / "pending.json").is_file()
                    or not _exact_json_equal(
                        decode((store_prop_dir / "pending.json").read_bytes()),
                        _expected_pending(prop_id, exp_prop_bytes),
                    )
                    or not _exact_json_equal(decode((store_prop_dir / "decision.json").read_bytes()), decision)
                ):
                    raise RevisionError("explore_integrity", f"variant '{vid}' apply decision disagrees with store proposal record")

                # Re-derive exact expected descendant revision against current known entity IDs.
                expected_child = None
                expected_child_ref = None
                derive_exc: Exception | None = None
                try:
                    expected_child = _derive_expected_variant(root_revision, exp_prop, root_ref, known_ids)
                    expected_child_ref = identity(expected_child, encode(expected_child))
                except (ValueError, RevisionError) as exc:
                    expected_child = None
                    derive_exc = exc

                child_sum: dict | None = None
                if expected_child is not None:
                    exp_decision = _expected_decision(prop_id, exp_prop_bytes, accepted_ref=expected_child_ref)
                    if not _exact_json_equal(decision, exp_decision):
                        raise RevisionError("explore_integrity", f"variant '{vid}' decision disagrees with derived revision")
                    expected_revision_dirs.add(prop_hash)
                    stored_child, _ = store.read(expected_child_ref)
                    if not _exact_json_equal(stored_child, expected_child):
                        raise RevisionError("explore_integrity", f"store revision for variant '{vid}' disagrees with derived revision")
                    known_ids |= set(expected_child["entities"])
                    child_run_dir = apply_dir / "run"
                    child_run, child_rev, child_sum, _ = model_runs.inspect_run(
                        child_run_dir, expected_reference=expected_child_ref
                    )
                    if child_run.get("run_id") != prop_id or not _exact_json_equal(child_rev, expected_child):
                        raise RevisionError("explore_integrity", f"variant '{vid}' executed revision disagrees with proposal")
                    for fname, exp_b in (
                        ("investigation.json", expected_compiled_bytes["investigation.json"]),
                        ("analysis.json", expected_compiled_bytes["analysis.json"]),
                        ("presentation.json", exp_vpres_bytes),
                    ):
                        if (child_run_dir / fname).read_bytes() != exp_b:
                            raise RevisionError("explore_integrity", f"variant '{vid}' run/{fname} disagrees with apply inputs")
                    _verify_run_dir_and_summary(
                        child_run_dir,
                        expected_child,
                        compiled["investigation"],
                        compiled["analysis"],
                        exp_vpres,
                        child_sum,
                    )
                    expected_outcome_status = "complete" if child_sum["execution_complete"] else "incomplete"
                    if outcome.get("status") != expected_outcome_status:
                        raise RevisionError("explore_integrity", f"variant '{vid}' outcome status disagrees with child run")
                else:
                    exp_decision = _expected_decision(prop_id, exp_prop_bytes, exc=derive_exc)
                    if not _exact_json_equal(decision, exp_decision):
                        raise RevisionError("explore_integrity", f"variant '{vid}' rejection decision disagrees with native revision rules")
                    if outcome.get("status") != exp_decision["status"] or (apply_dir / "run").exists():
                        raise RevisionError("explore_integrity", f"rejected variant '{vid}' has unexpected run or outcome status")

                _verify_apply_artifacts(
                    apply_dir,
                    vid,
                    exp_prop_bytes,
                    exp_vpres_bytes,
                    expected_compiled_bytes,
                    base_dir,
                    root_ref,
                    has_pres_override,
                    decision,
                    outcome,
                    child_sum,
                )

                vrow: dict[str, Any] = {
                    "id": vid,
                    "proposal_version": exp_prop["proposal_version"],
                    "proposal_path": prop_path.relative_to(root).as_posix(),
                    "apply_path": apply_dir.relative_to(root).as_posix(),
                    "status": outcome["status"],
                    "decision_status": decision["status"],
                    "reference": decision.get("reference"),
                }
                if outcome["status"] == "complete":
                    if {p.name for p in var_dir.iterdir()} != {"apply", "comparison.json"}:
                        raise RevisionError("explore_integrity", f"unexpected files in variant '{vid}'")
                    recomputed_cmp = model_runs.compare_runs(base_dir, apply_dir / "run")
                    stored_cmp = decode((var_dir / "comparison.json").read_bytes())
                    if not _exact_json_equal(stored_cmp, recomputed_cmp):
                        raise RevisionError("explore_integrity", f"variant '{vid}' comparison.json disagrees with native compare")
                    vrow["comparison_path"] = (var_dir / "comparison.json").relative_to(root).as_posix()
                    vrow["comparison_status"] = recomputed_cmp["status"]
                    vrow["measurements"] = recomputed_cmp["measurements"]
                    if not _is_complete_comparison(recomputed_cmp, requested_ids):
                        vrow["status"] = "partial"
                        vrow["reason"] = "native comparison unavailable for at least one observation"
                else:
                    if {p.name for p in var_dir.iterdir()} != {"apply"}:
                        raise RevisionError("explore_integrity", f"unexpected files in non-complete variant '{vid}'")
                    reason = decision.get("reason")
                    if not reason and child_sum is not None:
                        reason = child_sum.get("reason")
                    if reason:
                        vrow["reason"] = reason
                expected_variants.append(vrow)
            if expected_var_dirs:
                expected_top.add("variants")
                expected_compiled_entries.add("variants")
                if {p.name for p in (compiled_dir / "variants").iterdir()} != expected_comp_var_files:
                    raise RevisionError("explore_integrity", "unexpected files in compiled/variants/")
                if {p.name for p in (root / "variants").iterdir()} != expected_var_dirs:
                    raise RevisionError("explore_integrity", "unexpected directories in variants/")

        if compiled["sweeps"]:
            expected_top.add("sweeps")
            expected_compiled_entries.add("sweeps")
            expected_comp_sw_files: set[str] = set()
            expected_sw_dirs: set[str] = set()
            for sw in compiled["sweeps"]:
                sid = sw["id"]
                expected_sw_dirs.add(sid)
                exp_sw_spec, sw_resolved = _compile_sweep_spec(
                    sw, root_ref, root_revision, compiled["provenance"]
                )
                if sw_resolved:
                    resolved_sw_expected.append(f"{sid}:{sw['target_id']}.{sw['property']}")
                spec_name = f"{sid}_spec.json"
                expected_comp_sw_files.add(spec_name)
                spec_path = compiled_dir / "sweeps" / spec_name
                exp_sw_bytes = encode(exp_sw_spec)
                if not spec_path.is_file() or spec_path.read_bytes() != exp_sw_bytes:
                    raise RevisionError("explore_integrity", f"compiled sweep spec for '{sid}' disagrees with input")
                sw_dir = root / "sweeps" / sid
                if {p.name for p in (sw_dir / "inputs").iterdir()} != {
                    "sweep.json",
                    "template.json",
                    "investigation.json",
                    "analysis.json",
                    "presentation.json",
                }:
                    raise RevisionError("explore_integrity", f"sweep '{sid}' inputs/ has unexpected files")
                if (sw_dir / "inputs/sweep.json").read_bytes() != exp_sw_bytes:
                    raise RevisionError("explore_integrity", f"sweep '{sid}' input spec disagrees with compiled spec")
                for fname in ("investigation.json", "analysis.json", "presentation.json"):
                    if (sw_dir / "inputs" / fname).read_bytes() != expected_compiled_bytes[fname]:
                        raise RevisionError("explore_integrity", f"sweep '{sid}' inputs/{fname} disagrees with compiled settings")
                expected_sw_top = {
                    "inputs",
                    "started.json",
                    "parent.reference.json",
                    "baseline",
                    "baseline.REPORT.md",
                    "summary.json",
                    "REPORT.md",
                    "integrity.json",
                    *(f"member-{i:02d}" for i in range(1, len(sw["values"]) + 1)),
                }
                if {p.name for p in sw_dir.iterdir()} != expected_sw_top:
                    raise RevisionError("explore_integrity", f"sweep '{sid}' has unexpected top-level entries")
                sw_report = sweeps.inspect_sweep(sw_dir)
                expected_sw_template = {
                    "run_id": "baseline",
                    "reference": root_ref,
                    "root_reference": root_ref,
                    "integrity_sha256": sha256((base_dir / "integrity.json").read_bytes()),
                    "settings_sha256": {
                        k: sha256(expected_compiled_bytes[k])
                        for k in ("investigation.json", "analysis.json", "presentation.json")
                    },
                    "reuse": "settings only; fresh calculations, no inherited numerical pass",
                }
                if not _exact_json_equal(decode((sw_dir / "inputs/template.json").read_bytes()), expected_sw_template):
                    raise RevisionError("explore_integrity", f"sweep '{sid}' inputs/template.json disagrees with baseline settings")
                expected_sw_started = {
                    "status": "started",
                    "sweep_version": 1,
                    "input_sha256": {p.name: sha256(p.read_bytes()) for p in (sw_dir / "inputs").iterdir()},
                    "meaning": "A completed summary and inventory, not this started marker, establishes completion.",
                }
                if not _exact_json_equal(decode((sw_dir / "started.json").read_bytes()), expected_sw_started):
                    raise RevisionError("explore_integrity", f"sweep '{sid}' started.json disagrees with sweep inputs")
                if (
                    type(sw_report.get("sweep_version")) is not int
                    or sw_report["sweep_version"] != 1
                    or sw_report.get("parent") != root_ref
                    or sw_report.get("id") != sid
                    or not _exact_json_equal(sw_report.get("template"), expected_sw_template)
                    or sw_report.get("scope") != "separate stationary prescribed scenarios, not time evolution between variants"
                    or sw_report.get("verification") != "existing native numerical checks; no independent review or classroom claim"
                ):
                    raise RevisionError("explore_integrity", f"sweep '{sid}' summary metadata disagrees with explore root")
                if sw_report.get("baseline", {}).get("status") != "complete":
                    raise RevisionError("explore_integrity", f"sweep '{sid}' baseline disagrees with complete explore baseline")
                _, _, sw_base_sum, _ = model_runs.inspect_run(sw_dir / "baseline", expected_reference=root_ref)
                _verify_run_dir_and_summary(
                    sw_dir / "baseline",
                    root_revision,
                    compiled["investigation"],
                    compiled["analysis"],
                    compiled["presentation"],
                    sw_base_sum,
                )
                members_summary = []
                for m in sw_report["members"]:
                    idx = m["index"]
                    ident = sweeps._member_id(sid, idx)
                    m_dir = sw_dir / f"member-{idx:02d}"
                    m_prop_bytes = (m_dir / "proposal.json").read_bytes()
                    m_prop = decode(m_prop_bytes)
                    m_dec = decode((m_dir / "decision.json").read_bytes())
                    m_hash = sha256(ident.encode())
                    expected_proposal_dirs.add(m_hash)
                    m_store_prop = store_dir / "proposals" / m_hash
                    if (
                        not (m_store_prop / "proposal.json").is_file()
                        or (m_store_prop / "proposal.json").read_bytes() != m_prop_bytes
                        or not (m_store_prop / "pending.json").is_file()
                        or not _exact_json_equal(
                            decode((m_store_prop / "pending.json").read_bytes()),
                            _expected_pending(ident, m_prop_bytes),
                        )
                        or not _exact_json_equal(decode((m_store_prop / "decision.json").read_bytes()), m_dec)
                    ):
                        raise RevisionError("explore_integrity", f"sweep '{sid}' member-{idx:02d} disagrees with store proposal record")

                    exp_m_child = None
                    exp_m_ref = None
                    m_derive_exc: Exception | None = None
                    try:
                        exp_m_child = derive_v1(root_revision, m_prop, root_ref)
                        exp_m_ref = identity(exp_m_child, encode(exp_m_child))
                    except (ValueError, RevisionError) as exc:
                        m_derive_exc = exc

                    expected_m_reason: str | None = None
                    cmp_doc: dict | None = None
                    if exp_m_child is not None:
                        exp_m_dec = _expected_decision(ident, m_prop_bytes, accepted_ref=exp_m_ref)
                        if not _exact_json_equal(m_dec, exp_m_dec):
                            raise RevisionError("explore_integrity", f"sweep '{sid}' member-{idx:02d} decision disagrees with derived revision")
                        expected_revision_dirs.add(m_hash)
                        m_stored_rev, _ = store.read(exp_m_ref)
                        if not _exact_json_equal(m_stored_rev, exp_m_child):
                            raise RevisionError("explore_integrity", f"sweep '{sid}' member-{idx:02d} store revision disagrees")
                        _, _, m_child_sum, _ = model_runs.inspect_run(m_dir / "run", expected_reference=exp_m_ref)
                        _verify_run_dir_and_summary(
                            m_dir / "run",
                            exp_m_child,
                            compiled["investigation"],
                            compiled["analysis"],
                            compiled["presentation"],
                            m_child_sum,
                        )
                        exp_m_entries = {"proposal.json", "decision.json", "reference.json", "run", "run.REPORT.md"}
                        if m_child_sum["execution_complete"]:
                            exp_m_entries.add("comparison.json")
                            cmp_doc = decode((m_dir / "comparison.json").read_bytes())
                            if not _is_complete_comparison(cmp_doc, requested_ids):
                                expected_m_reason = "native comparison unavailable for at least one observation"
                        if {p.name for p in m_dir.iterdir()} != exp_m_entries:
                            raise RevisionError("explore_integrity", f"sweep '{sid}' member-{idx:02d} has unexpected files")
                    else:
                        exp_m_dec = _expected_decision(ident, m_prop_bytes, exc=m_derive_exc)
                        if not _exact_json_equal(m_dec, exp_m_dec):
                            raise RevisionError("explore_integrity", f"sweep '{sid}' member-{idx:02d} rejection disagrees with native derivation")
                        expected_m_reason = exp_m_dec["reason"]
                        if {p.name for p in m_dir.iterdir()} != {"proposal.json", "decision.json"}:
                            raise RevisionError("explore_integrity", f"rejected sweep '{sid}' member-{idx:02d} has unexpected files")

                    if expected_m_reason is None:
                        if "reason" in m:
                            raise RevisionError("explore_integrity", f"sweep '{sid}' member-{idx:02d} has unexpected reason")
                    else:
                        if m.get("reason") != expected_m_reason:
                            raise RevisionError("explore_integrity", f"sweep '{sid}' member-{idx:02d} reason disagrees with verified state")

                    mrow: dict[str, Any] = {
                        "index": idx,
                        "value": m["value"],
                        "revision_id": m["revision_id"],
                        "decision": m["decision"],
                        "status": m["status"],
                        "reference": m.get("reference"),
                    }
                    if "comparison_path" in m:
                        cmp_file = sw_dir / m["comparison_path"]
                        cmp_doc = decode(cmp_file.read_bytes()) if cmp_doc is None else cmp_doc
                        mrow["comparison_path"] = cmp_file.relative_to(root).as_posix()
                        mrow["comparison_status"] = cmp_doc["status"]
                        mrow["measurements"] = cmp_doc["measurements"]
                    if expected_m_reason is not None:
                        mrow["reason"] = expected_m_reason
                    members_summary.append(mrow)
                expected_sweeps.append(
                    {
                        "id": sid,
                        "spec_path": spec_path.relative_to(root).as_posix(),
                        "sweep_path": sw_dir.relative_to(root).as_posix(),
                        "target_id": sw["target_id"],
                        "property": sw["property"],
                        "expected_value": exp_sw_spec["expected_value"],
                        "status": sw_report["status"],
                        "members": members_summary,
                    }
                )
            if {p.name for p in (compiled_dir / "sweeps").iterdir()} != expected_comp_sw_files:
                raise RevisionError("explore_integrity", "unexpected files in compiled/sweeps/")
            if {p.name for p in (root / "sweeps").iterdir()} != expected_sw_dirs:
                raise RevisionError("explore_integrity", "unexpected directories in sweeps/")
    else:
        for var in compiled["variants"]:
            expected_variants.append(
                {
                    "id": var["id"],
                    "status": "skipped_baseline_incomplete",
                    "decision_status": "not_attempted",
                    "reference": None,
                    "reason": "baseline run did not complete; variant not executed",
                }
            )
        for sw in compiled["sweeps"]:
            expected_sweeps.append(
                {
                    "id": sw["id"],
                    "target_id": sw["target_id"],
                    "property": sw["property"],
                    "status": "skipped_baseline_incomplete",
                    "members": [],
                    "reason": "baseline run did not complete; sweep not executed",
                }
            )

    # Verify exact store/ inventory and every revision/proposal directory inside store/
    if {p.name for p in store_dir.iterdir()} != {"model.json", "original.json", "import.json", "revisions", "proposals"}:
        raise RevisionError("explore_integrity", "unexpected top-level entries in store/")
    if {p.name for p in (store_dir / "revisions").iterdir()} != expected_revision_dirs:
        raise RevisionError("explore_integrity", "unexpected revision directories in store/revisions/")
    for rdir_name in expected_revision_dirs:
        if {p.name for p in (store_dir / "revisions" / rdir_name).iterdir()} != {"revision.json", "reference.json"}:
            raise RevisionError("explore_integrity", f"unexpected files in store/revisions/{rdir_name}")
    if {p.name for p in (store_dir / "proposals").iterdir()} != expected_proposal_dirs:
        raise RevisionError("explore_integrity", "unexpected proposal directories in store/proposals/")
    for pdir_name in expected_proposal_dirs:
        if {p.name for p in (store_dir / "proposals" / pdir_name).iterdir()} != {
            "proposal.json",
            "pending.json",
            "decision.json",
        }:
            raise RevisionError("explore_integrity", f"unexpected files in store/proposals/{pdir_name}")

    if {p.name for p in root.iterdir()} != expected_top:
        raise RevisionError("explore_integrity", "unexpected top-level entries in explore directory")
    if {p.name for p in compiled_dir.iterdir()} != expected_compiled_entries:
        raise RevisionError("explore_integrity", "unexpected entries in compiled/")

    if resolved_var_expected:
        expected_defaults["variant_expected_values"] = resolved_var_expected
    if resolved_sw_expected:
        expected_defaults["sweep_expected_values"] = resolved_sw_expected

    if not base_sum["execution_complete"]:
        expected_status = "rejected" if base_sum["status"] == "rejected" else "partial"
    elif all(v["status"] == "complete" for v in expected_variants) and all(
        s["status"] == "complete" for s in expected_sweeps
    ):
        expected_status = "complete"
    else:
        expected_status = "partial"

    expected_report = {
        "explore_version": EXPLORE_VERSION,
        "id": compiled["id"],
        "title": compiled["title"],
        "kind": compiled["kind"],
        "category": "named_model",
        "status": expected_status,
        "input_sha256": input_digest,
        "defaults_applied": expected_defaults,
        "root_reference": root_ref,
        "baseline": expected_baseline,
        "variants": expected_variants,
        "sweeps": expected_sweeps,
        "scope": _SCOPE_NOTE,
        "verification": _VERIFICATION_NOTE,
        "implementation_sha256": impl_hashes,
    }
    if not _exact_json_equal(report, expected_report):
        raise RevisionError("explore_integrity", "explore_report.json disagrees with verified native runs")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m emfeeld explore",
        description="Validate, run, or inspect an explore_version: 1 declarative specification.",
    )
    parser.add_argument("spec", type=Path, nargs="?", help="explore_version: 1 JSON file")
    parser.add_argument("--output", type=Path, help="fresh output directory for sealed exploration artifacts")
    parser.add_argument("--validate-only", action="store_true", help="validate specification without running physics")
    parser.add_argument("--inspect", type=Path, help="verify integrity of an existing sealed explore directory")
    args = parser.parse_args(argv)

    try:
        if args.inspect is not None:
            if args.spec is not None or args.output is not None or args.validate_only:
                parser.error("--inspect cannot be combined with spec, --output, or --validate-only")
            result = inspect_explore(args.inspect)
            print(json.dumps(result, indent=2, allow_nan=False))
            return 0 if result["status"] == "complete" else 1
        if args.spec is None:
            parser.error("a specification file is required unless --inspect is used")
        if args.validate_only:
            if args.output is not None:
                parser.error("--validate-only cannot be combined with --output")
            result = validate_explore(args.spec)
            print(json.dumps(result, indent=2, allow_nan=False))
            return 0 if result["runnable"] else 1
        if args.output is None:
            parser.error("--output NEW_DIR is required to execute an explore specification")
        result = run_explore(args.spec, args.output)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0 if result["status"] == "complete" else 1
    except (FileExistsError, OSError, RevisionError, ValueError, TypeError) as exc:
        print(f"emfeeld explore: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
