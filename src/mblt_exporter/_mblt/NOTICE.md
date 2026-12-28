# Mobilint Model Exporter

## Proprietary Software Notice

Copyright (c) 2026 Mobilint, Inc. All rights reserved.

Except for third-party components and materials expressly identified as being provided under a separate license, Mobilint Model Exporter, its documentation, and accompanying materials are proprietary to Mobilint, Inc. ("Mobilint") and are made available only to customers and users authorized by Mobilint.

Use of the software is governed by the applicable license agreement or separate written agreement with Mobilint (the "Agreement"). Except as expressly permitted under the Agreement, and except to the extent permitted by applicable law and not capable of contractual waiver, you may not copy, modify, translate, adapt, reverse engineer, decompile, disassemble, analyze, distribute, publish, disclose, transfer, sublicense, sell, rent, lease, lend, host, provide as a service, or otherwise make the software available to an unauthorized third party.

This notice does not itself grant any license and does not replace, amend, or modify the Agreement. Questions regarding authorization or licensing may be sent to tech-support@mobilint.com.

## Third-Party Software Notices

This section covers the third-party software included in the `mblt-exporter` wheel. Each component remains subject to its own license. To the extent the Agreement conflicts with an applicable third-party license, the third-party license controls solely with respect to the affected component and solely to the extent of the conflict.

### DLPack v1.3

- **Upstream**: https://github.com/dmlc/dlpack/tree/84d107bf416c6bab9ae68ad285876600d230490d
- **License**: Apache-2.0 (full text in [DLPACK-LICENSE](DLPACK-LICENSE))
- **Copyright**: Copyright 2017 by Contributors
- **Included**: Unmodified `include/dlpack/dlpack.h`, compiled into the `_core` extension

### pybind11 v3.1.0

- **Upstream**: https://github.com/pybind/pybind11/tree/v3.1.0
- **License**: BSD-3-Clause (full text in [PYBIND11-LICENSE](PYBIND11-LICENSE))
- **Copyright**: Copyright (c) 2016 Wenzel Jakob <wenzel.jakob@epfl.ch>
- **Included**: Headers compiled into the `_core` and `_passes` extensions

### Non-Bundled Python Dependencies

The wheel uses dependencies that are normally obtained by pip from third-party package indexes and are not redistributed inside the wheel, including numpy, torch, torchvision, onnx, tensorflow, keras, and tflite. Those separately installed packages are governed by their own licenses. Pretrained weights downloaded by the example scripts are governed by the terms of their original source.
