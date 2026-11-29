# Licence of the files in this directory

The RX-7 body model is based on ["2002 Mazda RX-7 Spirit-R"](https://sketchfab.com/3d-models/2002-mazda-rx-7-spirit-r-277e2569280d4c9fa3bc3a85bbc627f1)
by [OUTPISTON](https://sketchfab.com/outpiston), licensed under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The files used here are the
version prepared for the [rx7sim](https://www.aaroncendan.me/rx7sim) project (body, wheel and
headlights as three glTF files), which is shared under the same licence.

What is here:

* `source/`: the three glTF files with their textures, unchanged.
* everything else: made from them by `scripts/convert_body.py`. Changes: converted to OBJ, one mesh per
  material; axes changed to x forward, y left, z up, with the origin on the ground under the middle of
  the wheelbase; the wheel re-centred on its axle, narrowed to a 225 mm tyre and mirrored for the
  right-hand side; textures re-saved as RGB PNG. The headlight model is not used.

These files, the originals and the converted ones, are shared under the
[Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License](https://creativecommons.org/licenses/by-nc-sa/4.0/).
In short: credit the authors as above, no commercial use, and anything made from these files must be
shared under the same licence.

This licence covers this directory (and the renders in `outputs/videos_body_model/`). It does not
cover the rest of the repository, which does not derive from the model.
