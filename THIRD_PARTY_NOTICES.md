# Third-party notices

This repository does not vendor third-party source code. All dependencies are
installed from package indexes at install time. The projects below are either
required at runtime or provided the foundation for the methods used here.

## Segmentation stack

- **gluoncv** 0.10.0 — Apache License 2.0.
  <https://github.com/dmlc/gluon-cv>
  Provides the DeepLabV3 model and Cityscapes weights used by
  `src/segmentation/seg_index.py`. The weights come from the gluoncv model
  store entry `deeplab_resnet101_citys` (network class `DeepLabV3`).
- **Apache MXNet** 1.9.x — Apache License 2.0. An archived, end-of-life project.
  <https://github.com/apache/mxnet>
  Deep learning framework used for inference.
- **DeepLabV3** (Chen et al., Google) — the reference implementation is
  released under the Apache License 2.0. This repository uses the ResNet-101
  DeepLabV3 network, not DeepLabV3+. The pretrained Cityscapes weights are
  distributed by the gluoncv model zoo and downloaded at runtime rather than
  bundled.
- **Cityscapes dataset** (Cordts et al.) — non-commercial research licence.
  <https://www.cityscapes-dataset.com/>
  The dataset is not redistributed here. Any use must follow its licence terms.

## Core Python stack

- **numpy** — BSD 3-Clause License. The segmentation extra pins
  `numpy<1.24`; the core install is unbounded.
- **pandas** — BSD 3-Clause License.
- **Pillow** — MIT-CMU License.

## Not included

The street-view image crawler, proxy pool and related network tooling that
originally accompanied this method are **not** part of this repository, and no
data collected with them is included either.
