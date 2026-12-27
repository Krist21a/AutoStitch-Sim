import json

import pytest

from simulation.smoke import XML, mj, np
from simulation.sources import PORTABLE, RAW, ROOT, B, asset, baseline, records, sha


@pytest.mark.skipif(
    PORTABLE, reason="Independent comparison requires the original source bundle"
)
def test_layout():
    assert not (RAW / "reference/quarantine").exists()
    for r in records:
        if not r["logical_path"].startswith("reference/quarantine/"):
            assert sha(RAW / r["logical_path"]) == r["sha256"]
    assert not baseline()["real_calibration"]
    for model in ["ur5", "ur5e"]:
        asset("assets/ur_description/" + model + ".urdf")
    for name in [
        "reference/quarantine/test",
        "../bad",
        "/etc/passwd",
        "reference/autostitch/VisionCycle/report/two7/truth.csv",
    ]:
        with pytest.raises(ValueError):
            asset(name)


def test_model():
    m = mj.MjModel.from_xml_string(XML)
    d = mj.MjData(m)
    mj.mj_step(m, d, nstep=100)
    assert np.isclose(d.time, 100 * m.opt.timestep)


@pytest.mark.skipif(
    PORTABLE, reason="Independent comparison requires the original source bundle"
)
def test_mesh():
    actual = json.loads((ROOT / "runs/s0/verify_assets.json").read_text())
    ref = json.loads((B / "reports/mesh_validation.json").read_text())
    assert set(actual["mesh_warnings"]) == set(ref["mesh_warnings"])
    for k in [
        "formats",
        "cad_triangles",
        "logical_sources",
        "unique_sources",
        "readable_meshes",
    ]:
        assert actual[k] == ref[k]
