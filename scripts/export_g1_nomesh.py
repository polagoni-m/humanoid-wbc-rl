"""Export a mesh-free copy of the Playground G1 (feet-only collision) scene.

Visual mesh geoms carry no collision (contype=conaffinity=0) and the bodies
have explicit <inertial> elements, so removing them keeps the dynamics. The
script checks that masses, inertias and joint ranges are unchanged. The
result (assets/g1/g1_nomesh.xml) lets the CPU unit tests and CI load the real
G1 kinematics without downloading MuJoCo Menagerie meshes.
"""
from __future__ import annotations

import re
from pathlib import Path

import mujoco
import numpy as np
from mujoco_playground import registry


def main():
    env = registry.load("G1JoystickFlatTerrain")
    ref = env.mj_model
    spec = mujoco.MjSpec.from_file(env.xml_path, assets=env._model_assets)
    for g in list(spec.geoms):
        if g.type == mujoco.mjtGeom.mjGEOM_MESH:
            spec.delete(g)
    for mesh in list(spec.meshes):
        spec.delete(mesh)
    for g in spec.geoms:
        g.material = ""
    for s in spec.sites:
        s.material = ""
    for mat in list(spec.materials):
        spec.delete(mat)
    for tex in list(spec.textures):
        spec.delete(tex)
    for hf in list(spec.hfields):
        spec.delete(hf)
    m = spec.compile()
    np.testing.assert_allclose(m.body_mass, ref.body_mass)
    np.testing.assert_allclose(m.body_inertia, ref.body_inertia)
    np.testing.assert_allclose(m.jnt_range, ref.jnt_range)
    assert m.nq == ref.nq and m.nu == ref.nu and m.nsensor == ref.nsensor
    # Default classes may still name materials; drop all material references.
    xml = re.sub(r'\s(material|texture)="[^"]*"', "", spec.to_xml())
    m2 = mujoco.MjModel.from_xml_string(xml)
    np.testing.assert_allclose(m2.body_mass, ref.body_mass)
    np.testing.assert_allclose(m2.jnt_range, ref.jnt_range)
    out = Path("assets/g1/g1_nomesh.xml")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(xml)
    print("wrote", out, len(xml), "bytes; geoms", ref.ngeom, "->", m.ngeom)


if __name__ == "__main__":
    main()
