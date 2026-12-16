"""Minimal ASF/AMC (CMU motion capture) parser and forward kinematics.

ASF holds the skeleton (bone directions, lengths, local axes, DoF order).
AMC holds per-frame joint angles in degrees. FK follows the ASF convention:

    L_bone   = C @ R(dof angles) @ C^-1
    M_bone   = M_parent @ L_bone
    p_bone   = p_parent + length * M_bone @ direction

Positions are returned in metres in a Z-up world frame (CMU data is Y-up).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

INCH = 0.0254

# CMU frame is Y-up. Map (x, y, z)_cmu -> (z, x, y)_world so the world is Z-up.
# This is a cyclic permutation, i.e. a proper rotation (det = +1).
CMU_TO_ZUP = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def rot_x(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def euler_xyz(ax: float, ay: float, az: float) -> np.ndarray:
    """Static-axis XYZ Euler (radians): rotate about x, then y, then z."""
    return rot_z(az) @ rot_y(ay) @ rot_x(ax)


@dataclass
class Bone:
    name: str
    direction: np.ndarray = field(default_factory=lambda: np.zeros(3))
    length: float = 0.0
    axis: np.ndarray = field(default_factory=lambda: np.zeros(3))  # degrees
    dof: list[str] = field(default_factory=list)
    parent: str | None = None
    children: list[str] = field(default_factory=list)

    @property
    def C(self) -> np.ndarray:
        return euler_xyz(*np.deg2rad(self.axis))


@dataclass
class Skeleton:
    bones: dict[str, Bone]
    length_scale: float  # ASF units -> metres
    root_order: list[str]

    def topo_order(self) -> list[str]:
        out, queue = [], ["root"]
        while queue:
            b = queue.pop(0)
            out.append(b)
            queue.extend(self.bones[b].children)
        return out


def parse_asf(text: str) -> Skeleton:
    lines = [ln.strip() for ln in text.splitlines()]
    bones: dict[str, Bone] = {"root": Bone("root")}
    length_unit = 1.0
    root_order = ["TX", "TY", "TZ", "RX", "RY", "RZ"]
    section = None
    cur: Bone | None = None
    for ln in lines:
        if not ln or ln.startswith("#"):
            continue
        if ln.startswith(":"):
            section = ln.split()[0][1:]
            continue
        parts = ln.split()
        if section == "units" and parts[0] == "length":
            length_unit = float(parts[1])
        elif section == "root" and parts[0] == "order":
            root_order = [p.upper() for p in parts[1:]]
        elif section == "bonedata":
            if parts[0] == "begin":
                cur = Bone("")
            elif parts[0] == "end" and cur is not None:
                bones[cur.name] = cur
                cur = None
            elif cur is not None:
                if parts[0] == "name":
                    cur.name = parts[1]
                elif parts[0] == "direction":
                    cur.direction = np.array([float(v) for v in parts[1:4]])
                elif parts[0] == "length":
                    cur.length = float(parts[1])
                elif parts[0] == "axis":
                    cur.axis = np.array([float(v) for v in parts[1:4]])
                elif parts[0] == "dof":
                    cur.dof = [p.lower() for p in parts[1:]]
        elif section == "hierarchy":
            if parts[0] in ("begin", "end"):
                continue
            parent = parts[0]
            for child in parts[1:]:
                bones[child].parent = parent
                bones[parent].children.append(child)
    # ASF convention: value / length_unit = inches.
    return Skeleton(bones=bones, length_scale=INCH / length_unit, root_order=root_order)


def parse_amc(text: str) -> list[dict[str, np.ndarray]]:
    frames: list[dict[str, np.ndarray]] = []
    cur: dict[str, np.ndarray] | None = None
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#") or ln.startswith(":"):
            continue
        if ln.isdigit():
            cur = {}
            frames.append(cur)
            continue
        parts = ln.split()
        if cur is not None:
            cur[parts[0]] = np.array([float(v) for v in parts[1:]])
    return frames


def forward_kinematics(skel: Skeleton, frame: dict[str, np.ndarray]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return {bone: (end_position_m, world_rotation)} in the Z-up world frame.

    For the root the position is the root translation. For other bones it is
    the bone's distal end (the joint where its children start).
    """
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    vals = dict(zip(skel.root_order, frame.get("root", np.zeros(6))))
    p_root = np.array([vals.get("TX", 0.0), vals.get("TY", 0.0), vals.get("TZ", 0.0)]) * skel.length_scale
    r_root = euler_xyz(*np.deg2rad([vals.get("RX", 0.0), vals.get("RY", 0.0), vals.get("RZ", 0.0)]))
    out["root"] = (p_root, r_root)
    for name in skel.topo_order()[1:]:
        b = skel.bones[name]
        p_par, m_par = out[b.parent]
        ang = {"rx": 0.0, "ry": 0.0, "rz": 0.0}
        if name in frame:
            for d, v in zip(b.dof, frame[name]):
                ang[d] = np.deg2rad(v)
        C = b.C
        m = m_par @ (C @ euler_xyz(ang["rx"], ang["ry"], ang["rz"]) @ C.T)
        p = p_par + b.length * skel.length_scale * (m @ b.direction)
        out[name] = (p, m)
    return {k: (CMU_TO_ZUP @ p, CMU_TO_ZUP @ m @ CMU_TO_ZUP.T) for k, (p, m) in out.items()}


def clip_positions(skel: Skeleton, frames: list[dict[str, np.ndarray]], names: list[str]) -> np.ndarray:
    """Return (T, len(names), 3) joint positions in metres."""
    out = np.zeros((len(frames), len(names), 3))
    for t, fr in enumerate(frames):
        fk = forward_kinematics(skel, fr)
        for j, n in enumerate(names):
            out[t, j] = fk[n][0]
    return out


def clip_root_rotations(skel: Skeleton, frames: list[dict[str, np.ndarray]]) -> np.ndarray:
    """Return (T, 3, 3) world rotations of the root (pelvis) frame."""
    return np.stack([forward_kinematics(skel, fr)["root"][1] for fr in frames])
