# Third-party notices

This repository does not vendor third-party source code. All dependencies are
installed from package indexes at install time. The projects below are either
required at runtime or provided the foundation for the methods used here.

## Segmentation stack

- **gluoncv** — Apache License 2.0.
  <https://github.com/dmlc/gluon-cv>
  Provides the DeepLabV3+ model zoo entry used by
  `src/segmentation/seg_index.py`.
- **Apache MXNet** — Apache License 2.0. An archived, end-of-life project.
  <https://github.com/apache/mxnet>
  Deep learning framework used for inference.
- **DeepLabV3+** (Chen et al., Google) — the reference implementation is
  released under the Apache License 2.0. The pretrained Cityscapes weights are
  distributed by the gluoncv model zoo, and this repository downloads them at
  runtime rather than bundling them.
- **Cityscapes dataset** (Cordts et al.) — non-commercial research licence.
  <https://www.cityscapes-dataset.com/>
  The dataset is not redistributed here. Any use must follow its licence terms.

## Scientific Python stack

- **scikit-learn** — BSD 3-Clause License.
- **numpy** — BSD 3-Clause License.
- **pandas** — BSD 3-Clause License.
- **matplotlib** — PSF-based licence (Matplotlib licence).
- **Pillow** — HPND licence.

## Not included

The street-view image crawler, proxy pool and related network tooling that
originally accompanied this method are **not** part of this repository, and no
data collected with them is included either.
