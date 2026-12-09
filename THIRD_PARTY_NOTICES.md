# Third-party notices

This crate ports or embeds the following MIT-licensed work. Full licence texts
for the embedded files are shipped in `models/src/`.

| Component | Used as | Copyright | Licence |
|---|---|---|---|
| [Anime4K](https://github.com/bloc97/Anime4K) | GLSL shaders embedded and interpreted (`anime4k`) | (c) 2019 bloc97 | MIT, `models/src/Anime4K_LICENSE` |
| [ACNetGLSL](https://github.com/TianZerL/ACNetGLSL) | GLSL shader embedded and interpreted (`acnet`) | (c) 2020 TianZer | MIT, `models/src/ACNetGLSL_LICENSE` |
| [ArtCNN](https://github.com/Artoriuz/ArtCNN) | C4F16 / C4F32 weights converted from ONNX (`artcnn`) | (c) 2024 João Chrisóstomo | MIT, `models/src/ArtCNN_LICENSE` |
| [NVIDIA Image Scaling SDK](https://github.com/NVIDIAGameWorks/NVIDIAImageScaling) | NVScaler ported to Rust, coefficient tables copied (`nis`) | (c) 2022 NVIDIA CORPORATION & AFFILIATES | MIT, `models/src/NIS_LICENSE.txt` |
| [AMD FidelityFX CAS](https://github.com/GPUOpen-Effects/FidelityFX-CAS) | `ffx_cas.h` ported to Rust (`cas`) | (c) 2017-2019 Advanced Micro Devices, Inc. | MIT (below) |
| [AMD FidelityFX FSR 1](https://github.com/GPUOpen-Effects/FidelityFX-FSR) | `ffx_fsr1.h` EASU/RCAS ported to Rust (`fsr1`, `rcas`) | (c) 2021 Advanced Micro Devices, Inc. | MIT (below) |

Copyleft algorithms (CuNNy, RAVU, xBRZ) are **not** part of this crate. They
are only pulled in through the optional `lgpl` / `gpl` features, from the
separately licensed crates `image-upscale-lgpl` (LGPL-3.0-or-later) and
`image-upscale-gpl` (GPL-3.0-only); their notices are in
`crates/*/NOTICE.md`.

## AMD FidelityFX (CAS, FSR 1)

```text
Copyright (c) 2017-2021 Advanced Micro Devices, Inc. All rights reserved.
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files(the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and / or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions :
The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```
