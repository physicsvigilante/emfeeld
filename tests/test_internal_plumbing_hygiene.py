"""Architectural hygiene and behavioral parity tests for shared internal plumbing.

Locks in the decoupling achieved by `_validation`, `_precision`,
`_conductor_common`, and `_io`:
  - No cross-domain conductor -> magnetostatics or sibling-conductor imports.
  - No circular import between `wire_magnetism` and `circular_loop_source`.
  - No PyVista/VTK import pulled in by shared internal modules.
  - Exact behavioral parity for strict JSON validation, exact-radical summation,
    and canonical file inventories/JSON writers.
"""
from __future__ import annotations

import ast
from decimal import Decimal, localcontext
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from emfeeld import _conductor_common, _io, _precision, _validation

SRC = Path(__file__).resolve().parents[1] / "src" / "emfeeld"


def _local_imports(module_name: str) -> set[str]:
    tree = ast.parse((SRC / f"{module_name}.py").read_text(encoding="utf-8"))
    deps: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
            deps.add(node.module)
    return deps


def test_conductor_modules_do_not_import_magnetostatics_or_siblings():
    forbidden = {
        "magnetic_probes",
        "wire_magnetism",
        "wire_segment",
        "circular_loop_source",
        "lorentz_dynamics",
        "grounded_plane",
        "conducting_sphere",
        "conducting_cavity",
    }
    for mod in ("grounded_plane", "conducting_sphere", "conducting_cavity"):
        deps = _local_imports(mod)
        assert deps.isdisjoint(forbidden), f"{mod} has forbidden imports: {deps & forbidden}"
        assert {"_conductor_common", "_validation"}.issubset(deps)


def test_magnetic_primitives_have_no_circular_imports():
    assert "circular_loop_source" not in _local_imports("wire_magnetism")
    assert "wire_segment" not in _local_imports("wire_magnetism")
    assert "circular_loop_source" not in _local_imports("wire_segment")
    assert "wire_magnetism" not in _local_imports("lorentz_presentation")


def test_shared_plumbing_imports_no_pyvista_or_vtk():
    code = (
        "import sys; "
        "import emfeeld._validation, emfeeld._precision, emfeeld._conductor_common, emfeeld._io; "
        "assert not any(m.startswith(('pyvista', 'vtk')) for m in sys.modules)"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_validation_strict_json_and_record_helpers():
    assert _validation.float_token("1.25") == 1.25
    assert _validation.float_token("0.0") == 0.0
    for bad in ("NaN", "Infinity", "-Infinity", "1e-400", "1e400"):
        with pytest.raises(ValueError):
            _validation.float_token(bad)

    with pytest.raises(ValueError, match="duplicate JSON key"):
        json.loads('{"a": 1, "a": 2}', object_pairs_hook=_validation.no_duplicate_pairs)

    assert _validation.contains_raw_bool(True) is True
    assert _validation.contains_raw_bool([1, False, 3]) is True
    assert _validation.contains_raw_bool(np.array([True, False])) is True
    assert _validation.contains_raw_bool([1.0, 2.0, 3.0]) is False

    for bad_num in (True, "1.0", None, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            _validation.number(bad_num, "x")
    assert _validation.vec3([1, 2.5, -3], "p", 10.0) == (1.0, 2.5, -3.0)
    with pytest.raises(ValueError):
        _validation.vec3([1, 2, 11], "p", 10.0)

    _validation.check_keys({"a": 1, "b": 2}, ("a", "b"), "item")
    with pytest.raises(ValueError):
        _validation.check_keys({"a": 1}, ("a", "b"), "item")

    assert list(_validation.optional_records({}, "probes")) == []
    with pytest.raises(ValueError):
        list(_validation.records({"probes": []}, "probes"))
    with pytest.raises(ValueError, match="duplicate"):
        list(_validation.records({"probes": [{"id": "p1"}, {"id": "p1"}]}, "probes"))


def test_precision_and_conductor_common_exact_cancellation():
    assert _precision.exact_sqrt_ratio(Fraction(9, 4), Fraction(1, 1)) == Fraction(3, 2)
    assert _precision.exact_sqrt_ratio(Fraction(2, 1), Fraction(1, 1)) is None

    # Exact Besicovitch cancellation: 2/sqrt(4) - 1/sqrt(1) == 0 exactly.
    (total,) = _precision.sum_sqrt_terms_exact(
        ([(Fraction(2), Fraction(4)), (Fraction(-1), Fraction(1))],),
        "exact_zero_test",
    )
    assert total == Fraction(0)

    with pytest.raises(OverflowError):
        _precision.dec_to_float_checked(Decimal("1e400"), "E_N_C")
    with pytest.raises(ValueError):
        _precision.dec_to_float_magnetic(Decimal("1e400"))

    with localcontext() as ctx:
        ctx.prec = 64
        k = float(_conductor_common.coulomb_k_dec())
    assert abs(k - 8.9875517923e9) / 8.9875517923e9 < 1e-8


def test_io_inventory_and_write_json(tmp_path):
    (tmp_path / "b.txt").write_bytes(b"hello")
    sub = tmp_path / "nested"
    sub.mkdir()
    (sub / "a.txt").write_bytes(b"world")
    (tmp_path / "integrity.json").write_text("{}", encoding="utf-8")

    inv = _io.file_inventory(tmp_path)
    assert list(inv.keys()) == ["b.txt", "nested/a.txt"]
    assert inv["b.txt"] == _io.sha256_bytes(b"hello")
    assert "integrity.json" not in inv

    out_sorted = tmp_path / "sorted.json"
    _io.write_json(out_sorted, {"z": 1, "a": 2}, sort_keys=True)
    assert out_sorted.read_text(encoding="utf-8") == '{\n  "a": 2,\n  "z": 1\n}\n'

    out_unsorted = tmp_path / "unsorted.json"
    _io.write_json(out_unsorted, {"z": 1, "a": 2}, sort_keys=False)
    assert out_unsorted.read_text(encoding="utf-8") == '{\n  "z": 1,\n  "a": 2\n}\n'

    with pytest.raises(ValueError):
        _io.write_json(tmp_path / "nan.json", {"x": float("nan")})


def test_lesson_snapshot_code_hashes_include_shared_plumbing(tmp_path):
    from emfeeld import (
        capacitor_lesson,
        capacitor_view,
        circular_loop_magnetism,
        circular_loop_view,
        rectangular_loop_torque,
        rectangular_loop_view,
        wire_magnetism,
        wire_view,
    )

    cap_rep = capacitor_view.save_snapshot(capacitor_lesson.CapacitorState(), tmp_path / "cap")
    assert "_io.py" in cap_rep["code_sha256"]
    assert cap_rep["code_sha256"]["_io.py"] == _io.sha256_bytes((SRC / "_io.py").read_bytes())

    circ_rep = circular_loop_view.save_snapshot(
        circular_loop_magnetism.CircularLoopState(), tmp_path / "circ"
    )
    for name in (
        "circular_loop_magnetism.py",
        "circular_loop_presentation.py",
        "circular_loop_source.py",
        "circular_loop_view.py",
        "wire_magnetism.py",
        "_io.py",
        "_precision.py",
        "_validation.py",
    ):
        assert name in circ_rep["source_code_sha256"]
        assert circ_rep["source_code_sha256"][name] == _io.sha256_bytes((SRC / name).read_bytes())

    rect_rep = rectangular_loop_view.save_snapshot(
        rectangular_loop_torque.RectangularLoopState(), tmp_path / "rect"
    )
    assert "_io.py" in rect_rep["source_code_sha256"]
    assert rect_rep["source_code_sha256"]["_io.py"] == _io.sha256_bytes((SRC / "_io.py").read_bytes())

    wire_rep = wire_view.save_snapshot(wire_magnetism.WireState(), tmp_path / "wire")
    for name in ("_io.py", "_validation.py", "_precision.py"):
        assert name in wire_rep["source_code_sha256"]
        assert wire_rep["source_code_sha256"][name] == _io.sha256_bytes((SRC / name).read_bytes())
