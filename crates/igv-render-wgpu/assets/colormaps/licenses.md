# Bundled colour maps

The nine 256x1 PNG files in this directory are copied unmodified from F3D's `resources/colormaps` directory
(https://github.com/f3d-app/f3d). They are embedded in the igv binary (`crates/igv-render-wgpu/src/colormap.rs`).

F3D is distributed under the BSD 3-Clause licence reproduced below. The colour map data itself comes from the
upstream projects listed in the per-map table (matplotlib and others), under the licences named there.

## F3D licence (BSD-3-Clause)

BSD 3-Clause License

- Copyright 2019-2021 Kitware SAS
- Copyright 2021-2025 Michael Migliore, Mathieu Westphal
- Copyright 2025 F3D-APP Foundation

All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

- Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

- Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

- Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

## Per-map authors and licences

| Name       | Author                                               | License      |
| ---------- | ---------------------------------------------------- | ------------ |
| cividis    | Jamie Nunez                                          | BSD-3-Clause |
| cubehelix  | Dave Green                                           | BSD-2-Clause |
| gist_earth | David Munro                                          | BSD-3-Clause |
| hot        | <Unknown>                                            | PSF          |
| inferno    | Nathaniel J. Smith, Stefan van der Walt              | CC0          |
| magma      | Nathaniel J. Smith, Stefan van der Walt              | CC0          |
| plasma     | Nathaniel J. Smith, Stefan van der Walt              | CC0          |
| seismic    | <Unknown>                                            | PSF          |
| viridis    | Nathaniel J. Smith, Stefan van der Walt, Eric Firing | CC0          |
