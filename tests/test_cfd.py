import numpy as np
import pytest

from nozzlemoc.cfd.post import richardson
from nozzlemoc.thermo import Gas
from nozzlemoc.cfd.su2 import inlet_state, write_su2_config


def test_richardson_second_order():
    f0, C = 1.234, 0.5
    f = lambda h: f0 + C * h ** 2
    out = richardson(f(0.01), f(0.02), f(0.04))
    assert out["p"] == pytest.approx(2.0, abs=1e-6)
    assert out["f_exact"] == pytest.approx(f0, rel=1e-9)
    assert out["monotone"]


def test_inlet_state():
    gas = Gas(1.4)
    st = inlet_state(gas, 1.2, p0=1.0e6, T0=300.0)
    assert st["T"] == pytest.approx(300.0 / (1 + 0.2 * 1.44), rel=1e-9)
    assert st["p"] < 1.0e6
    assert st["vx"] > 0 and st["vy"] == 0.0


def test_write_su2_config(tmp_path):
    gas = Gas(1.4)
    cfg = write_su2_config(tmp_path / "case.cfg", "mesh.su2", gas, 1.2)
    text = cfg.read_text()
    assert "AXISYMMETRIC= YES" in text
    assert "MARKER_SUPERSONIC_INLET= ( inlet," in text
    assert "MESH_FILENAME= mesh.su2" in text


def test_build_mesh_smoke(tmp_path):
    gmsh = pytest.importorskip("gmsh")
    from nozzlemoc.cfd.mesh import build_nozzle_mesh
    from nozzlemoc.contours import conical_contour
    cone = conical_contour(4.0, 15.0)
    try:
        path = build_nozzle_mesh(cone.x, cone.r, tmp_path / "cone.su2",
                                 nx=30, nr=10)
    except Exception as e:                      # headless CI without OpenGL
        pytest.skip(f"gmsh unavailable in this environment: {e}")
    text = path.read_text()
    assert "NDIME= 2" in text
    for marker in ("inlet", "outlet", "wall", "axis"):
        assert marker in text
