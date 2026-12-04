# FSRCNNX

`FSRCNNX_x2_8-0-4-1.glsl` and `FSRCNNX_x2_16-0-4-1.glsl` are by igv (Copyright (C) 2017-2021 igv), published as mpv
user shaders in the release assets of https://github.com/igv/FSRCNN-TensorFlow (release 1.1). They are here exactly
as published.

They are licensed under the GNU Lesser General Public License, version 3.0 or (at your option) any later version:
see `COPYING.LESSER`, and `COPYING` for the GNU General Public License it builds on. The rest of this extension is
not under these licences.

The `.json` files next to them are generated from the `.glsl` files by `tools/mpv-to-ir.mjs` (same weights, a
different layout) and are under the same licence. To use a changed network, replace the `.glsl` and run:

    node tools/mpv-to-ir.mjs third_party/fsrcnnx/<file>.glsl
