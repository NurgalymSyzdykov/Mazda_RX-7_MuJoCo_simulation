"""The visual body: conversion of the user-supplied RX-7 model, and the MJCF that uses it.

The model in ``assets/rx7_body/source`` is a glTF export (three files: body, one wheel,
pop-up headlights) with y up and z forward.  ``convert`` turns it into what MuJoCo needs:

* metres, x forward, y left, z up, origin on the ground under the middle of the wheelbase
* one OBJ per material, with texture coordinates, so each can take its own texture
* the wheel split out and re-centred on its axle (tyre, rim, brake disc, caliper), with a
  mirrored copy for the right-hand side, and narrowed to the car's real tyre width
* textures copied as RGB PNG

Blender is not installed on this machine, so the conversion is done with trimesh instead.
The model is about 26 000 triangles in total, so nothing is decimated.

The mesh is visual only; masses and inertias are set explicitly in ``mjcf``.  Without the
converted files the car falls back to a procedural body.

The model is third-party work under CC BY-NC-SA 4.0 ("2002 Mazda RX-7 Spirit-R" by OUTPISTON, in the
version prepared for the rx7sim project); credits and terms are in ``assets/rx7_body/LICENSE.md``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .specs import CarSpec

BODY_DIR = Path(__file__).resolve().parents[2] / "assets" / "rx7_body"
MANIFEST = BODY_DIR / "manifest.json"

# position of things in the source model (its own axes: x left, y up, z forward) [m]
SRC_REAR_AXLE_Z = -1.116
SRC_WHEEL_CENTRE = (0.6965, 0.319, -1.116)
SRC_TYRE_WIDTH = 0.315

# how each source material is shown: (specular, shininess, rgba override or None)
LOOK = {
    "ext": (0.7, 0.9, None), "cab": (0.1, 0.2, None), "chassis": (0.1, 0.2, None), "lights": (0.6, 0.8, None),
    "misc": (0.3, 0.4, None), "badges": (0.5, 0.6, None), "windows": (0.9, 0.95, (0.06, 0.08, 0.10, 0.72)),
    "tyre": (0.05, 0.1, None), "wheel": (0.8, 0.9, None), "rotor": (0.5, 0.6, None),
}


def available() -> bool:
    return MANIFEST.exists()


def _short(material_name: str) -> str:
    return material_name.split("_mm_")[-1].split(".")[0]


def _write_obj(path: Path, v: np.ndarray, uv: np.ndarray | None, n: np.ndarray, f: np.ndarray) -> None:
    lines = [f"# {path.stem}"]
    lines += [f"v {a:.6f} {b:.6f} {c:.6f}" for a, b, c in v]
    if uv is not None:
        lines += [f"vt {a:.6f} {b:.6f}" for a, b in uv]
    lines += [f"vn {a:.4f} {b:.4f} {c:.4f}" for a, b, c in n]
    if uv is not None:
        lines += [f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}" for a, b, c in f + 1]
    else:
        lines += [f"f {a}//{a} {b}//{b} {c}//{c}" for a, b, c in f + 1]
    path.write_text("\n".join(lines) + "\n")


def _gather(scene) -> dict[str, dict]:
    """World-space geometry of a glTF scene, merged per material."""
    import trimesh

    out: dict[str, dict] = {}
    for node in scene.graph.nodes_geometry:
        T, gname = scene.graph[node]
        g = scene.geometry[gname]
        mat = g.visual.material
        key = _short(mat.name)
        v = trimesh.transform_points(g.vertices, T)
        n = g.vertex_normals @ T[:3, :3].T
        uv = np.asarray(g.visual.uv) if getattr(g.visual, "uv", None) is not None else np.zeros((len(v), 2))
        d = out.setdefault(key, dict(v=[], n=[], uv=[], f=[], count=0, material=mat))
        d["f"].append(np.asarray(g.faces) + d["count"])
        d["v"].append(v)
        d["n"].append(n)
        d["uv"].append(uv)
        d["count"] += len(v)
    return {k: dict(v=np.vstack(d["v"]), n=np.vstack(d["n"]), uv=np.vstack(d["uv"]), f=np.vstack(d["f"]),
                    material=d["material"]) for k, d in out.items()}


def _to_car(p: np.ndarray, origin_src: np.ndarray | None = None) -> np.ndarray:
    """Source axes (x left, y up, z forward) -> car axes (x forward, y left, z up)."""
    q = p if origin_src is None else p - origin_src
    return np.column_stack([q[:, 2], q[:, 0], q[:, 1]])


def convert(src: Path | None = None, out: Path | None = None, spec: CarSpec | None = None) -> dict:
    """Convert the supplied glTF model; returns (and writes) the manifest."""
    import trimesh
    from PIL import Image

    src, out, spec = Path(src or BODY_DIR / "source"), Path(out or BODY_DIR), spec or CarSpec()
    out.mkdir(parents=True, exist_ok=True)
    manifest = dict(source=str(src.name), parts=[], wheel=[], triangles=0)

    def texture(mat, key: str) -> str | None:
        img = getattr(mat, "baseColorTexture", None)
        if img is None:
            return None
        name = f"tex_{key}.png"
        Image.fromarray(np.asarray(img.convert("RGB"))).save(out / name)
        return name

    # ---- body: origin on the ground under the middle of the wheelbase
    body = _gather(trimesh.load(src / "rx7" / "rx7.gltf", force="scene"))
    mid = np.array([0.0, 0.0, SRC_REAR_AXLE_Z + 0.5 * spec.wheelbase])
    for key, d in sorted(body.items()):
        v = _to_car(d["v"], mid)
        _write_obj(out / f"body_{key}.obj", v, d["uv"], _to_car(d["n"]), d["f"])
        manifest["parts"].append(dict(name=f"body_{key}", key=key, file=f"body_{key}.obj", texture=texture(d["material"], key),
                                      triangles=int(len(d["f"]))))
        manifest["triangles"] += int(len(d["f"]))
    ext = _to_car(body["ext"]["v"], mid)
    manifest["bounds"] = dict(min=[float(x) for x in ext.min(0)], max=[float(x) for x in ext.max(0)])

    # ---- wheel: re-centred on the axle, narrowed to the real tyre width, plus a mirrored copy
    wheel = _gather(trimesh.load(src / "rx7_wheels" / "rx7_wheels.gltf", force="scene"))
    centre = np.array(SRC_WHEEL_CENTRE)
    squeeze = np.array([1.0, spec.tyre.width / SRC_TYRE_WIDTH, 1.0])
    for key, d in sorted(wheel.items()):
        v = _to_car(d["v"], centre) * squeeze
        n = _to_car(d["n"])
        tex = texture(d["material"], f"wheel_{key}")
        role = "caliper" if key == "misc" else "rotating"
        for side, sgn in (("L", 1.0), ("R", -1.0)):
            m = np.array([1.0, sgn, 1.0])
            f = d["f"] if sgn > 0 else d["f"][:, ::-1]
            name = f"wheel_{key}_{side}"
            _write_obj(out / f"{name}.obj", v * m, d["uv"], n * m, f)
            manifest["wheel"].append(dict(name=name, key=key, side=side, role=role, file=f"{name}.obj", texture=tex,
                                          triangles=int(len(f))))
        manifest["triangles"] += int(len(d["f"]))
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def body_xml(origin: np.ndarray) -> dict:
    """MJCF pieces for the converted mesh: assets, body geoms, and wheel/caliper geoms per side."""
    man = json.loads(MANIFEST.read_text())
    assets, body, wheels = [], [], {"L": {"rotating": [], "caliper": []}, "R": {"rotating": [], "caliper": []}}
    textures = set()

    def material(key: str, tex: str | None) -> str:
        spec_, shin, rgba = LOOK.get(key, (0.3, 0.4, None))
        name = f"m_{tex[4:-4] if tex else key}"
        if name in textures:
            return name
        textures.add(name)
        if tex:
            assets.append(f'<texture name="{name}" type="2d" file="{BODY_DIR / tex}"/>')
            assets.append(f'<material name="{name}" texture="{name}" specular="{spec_}" shininess="{shin}"/>')
        else:
            r = rgba or (0.5, 0.5, 0.5, 1.0)
            assets.append(f'<material name="{name}" rgba="{r[0]} {r[1]} {r[2]} {r[3]}" specular="{spec_}" shininess="{shin}"/>')
        return name

    pos = " ".join(f"{-x:.6g}" for x in origin)
    for p in man["parts"]:
        mat = material(p["key"], p["texture"])
        assets.append(f'<mesh name="{p["name"]}" file="{BODY_DIR / p["file"]}"/>')
        body.append(f'<geom type="mesh" mesh="{p["name"]}" material="{mat}" pos="{pos}" group="1"/>')
    for p in man["wheel"]:
        mat = material(p["key"], p["texture"])
        assets.append(f'<mesh name="{p["name"]}" file="{BODY_DIR / p["file"]}"/>')
        wheels[p["side"]][p["role"]].append(f'<geom type="mesh" mesh="{p["name"]}" material="{mat}" group="1"/>')
    return dict(assets="\n    ".join(assets), body="\n      ".join(body), wheels=wheels, triangles=man["triangles"])
