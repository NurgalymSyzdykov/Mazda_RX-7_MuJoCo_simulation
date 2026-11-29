"""Convert the supplied RX-7 body model (glTF) into the OBJ meshes and textures MuJoCo uses.

    uv run python -I stage2_vehicle/scripts/convert_body.py [source_dir] [output_dir]

Defaults: stage2_vehicle/assets/rx7_body/source -> stage2_vehicle/assets/rx7_body.
The model is third-party work under CC BY-NC-SA 4.0; see stage2_vehicle/assets/rx7_body/LICENSE.md.
"""

import sys

from rx7_vehicle import bodymesh

if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else None
    out = sys.argv[2] if len(sys.argv) > 2 else None
    man = bodymesh.convert(src, out)
    print(f"{man['triangles']} triangles in total (no decimation needed)")
    for part in man["parts"] + [w for w in man["wheel"] if w["side"] == "L"]:
        print(f"  {part['name']:18s} {part['triangles']:6d} triangles   texture: {part['texture']}")
    print("body bounds (x forward, y left, z up) [m]:", [round(x, 3) for x in man["bounds"]["min"]],
          [round(x, 3) for x in man["bounds"]["max"]])
