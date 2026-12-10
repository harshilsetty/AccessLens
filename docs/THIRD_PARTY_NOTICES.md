# AccessLens — Third-Party Notices

**Purpose:** Phase 5 release-candidate inventory of the original project, runtime
packages, model sources, and unresolved distribution terms. The exact validated
Windows environment is recorded in [`../requirements-lock.txt`](../requirements-lock.txt).
This notice does not replace the original MIT license or the licenses shipped
with installed dependencies and downloaded model artifacts.

## 1. AccessLens original repository

- **Component:** AssistedVision repository foundation
- **Copyright:** Copyright (c) 2025 Lakshminarayan Shrivas
- **License:** MIT
- **Source:** <https://github.com/LNSHRIVAS/AssistedVision>
- **Requirement:** Preserve copyright and permission notice in copies/substantial portions.

## 2. Ultralytics YOLO

- **Package:** `ultralytics==8.4.230`
- **License:** AGPL-3.0 for the open-source package under Ultralytics' published licensing terms unless a separate Enterprise License is held.
- **Attribution:** Ultralytics YOLOv8/YOLO ecosystem.
- **Source:** <https://github.com/ultralytics/ultralytics>
- **Model downloaded:** `yolov8n.pt`, approximately 6.2 MB.
- **License status:** **IMPORTANT — verify deployment terms.** The repository is MIT but the Ultralytics package is not MIT. AGPL-3.0 may require corresponding source disclosure for derivative applications and hosted deployments. An Enterprise License may be required for closed/proprietary distribution.
- **Model-specific status:** Verify pretrained YOLO checkpoint redistribution terms separately; do not assume the original MIT repository notice covers the weights.

## 3. MiDaS

- **Architecture/checkpoint:** Intel ISL MiDaS Small. Phase 1 uses a locally pinned source checkout; the original project used Torch Hub's GitHub resolver.
- **Source license:** MIT, verified upstream.
- **Copyright:** Copyright (c) 2019 Intel ISL (Intel Intelligent Systems Lab).
- **Source:** <https://github.com/isl-org/MiDaS>
- **License text:** MIT.
- **Pinned source revision used by Phase 1:** `454597711a62eabcbf7d1e89f3fb9f569051ac9b`.
- **Checkpoint downloaded:** `midas_v21_small_256.pt` from the upstream `v2_1` GitHub release.
- **Observed checkpoint SHA-256:** `70d6b9c891758c67f974a6097fb0c608c7ee67fb81ac3e5588847d5596d56fca`.
- **Checkpoint status:** **License/redistribution terms for the precise checkpoint require verification.** The repository source license does not by itself establish dataset or checkpoint terms. The hash verifies the downloaded file matches the Phase 1 pinned bytes, not its legal terms.
- **Training data status:** MiDaS documentation references multiple datasets. Dataset terms must be reviewed before commercial or redistributed-model use.
- **Loading method:** Phase 1 uses a local source checkout pinned to the revision above and downloads the official checkpoint directly; this avoids Torch Hub's GitHub API validation/trust prompt. Source and checkpoint are cached under the ignored project `.cache/` directory.

## 4. EfficientNet implementation used by MiDaS Small

- **Repository:** `rwightman/gen-efficientnet-pytorch`
- **License:** Apache-2.0; preserve its license and copyright notice when redistributing its source or derivative source.
- **Pinned source revision used by Phase 1:** `771ce082b2ce6d033f55b3d47c1f77389ad3c180`.
- **Source:** <https://github.com/rwightman/gen-efficientnet-pytorch>
- **Use:** MiDaS Small imports this code to construct its EfficientNet-Lite3 encoder. The full MiDaS checkpoint supplies the encoder weights; a separate ImageNet encoder checkpoint is not required by the stabilized loader.

## 5. timm

- **Package:** `timm==0.9.12`
- **License:** Apache-2.0.
- **Source:** <https://github.com/huggingface/pytorch-image-models>
- **Use:** Required by the pinned MiDaS source. Upstream MiDaS's older `timm==0.6.12` environment pin failed under this Python 3.11 environment; 0.9.12 was tested successfully.

## 6. PyTorch and Torchvision

- **Packages:** `torch==2.15.0+cpu`, `torchvision==0.29.2+cpu`
- **License:** BSD-style PyTorch license family; verify exact wheel and ecosystem notices for release/distribution.
- **Source:** <https://pytorch.org/>
- **NVIDIA status:** CPU wheel was intentionally used. NVIDIA CUDA components were not part of the baseline installation.
- **Attribution:** Preserve PyTorch/Torchvision copyright and license notices in binary distributions where required.

## 7. OpenCV

- **Package:** `opencv-python==5.1.0.95`
- **License:** Apache 2.0 for the OpenCV project; bundled binary/native dependencies may carry separate notices.
- **Status:** The installed wheel includes `LICENSE.txt` and
  `LICENSE-3RD-PARTY.txt`; retain both wheel notices for redistribution.
- **Source:** <https://opencv.org/>

## 8. NumPy

- **Package:** `numpy==2.4.6`
- **License:** BSD-3-Clause lineage; retain the installed distribution notice.
- **Source:** <https://numpy.org/>

## 9. SciPy

- **Package:** `scipy==1.17.1`
- **License:** BSD-3-Clause; bundled dependencies may introduce additional notices.
- **Source:** <https://scipy.org/>

## 10. Matplotlib

- **Package:** `matplotlib==3.11.2`
- **License:** Matplotlib License (PSF-based permissive license); third-party bundled components may differ.
- **Source:** <https://matplotlib.org/>

## 11. pyttsx3

- **Package:** `pyttsx3==2.99`
- **License:** Mozilla Public License 2.0, verified from the installed wheel's
  `licenses/LICENSE`; include the MPL notice if distributing this package.
- **Use/status:** Windows currently uses PowerShell `System.Speech`; pyttsx3 is
  the retained non-Windows speech backend and was not selected for Windows
  playback validation.
- **Windows components:** `pywin32==312` reports the PSF license classifier.
  `pypiwin32==223` and `comtypes==1.5.0` have no verified license notice in the
  installed metadata and remain to be checked if redistributed.

## 12. WebSockets

- **Package:** `websockets==17.4`
- **License:** BSD 3-Clause, verified from the installed wheel's `licenses/LICENSE`.
- **Source:** <https://github.com/python-websockets/websockets>

## 13. Streamlit dashboard

- **Package:** `streamlit==1.68.0`.
- **License:** Not verified from the installed wheel metadata during Phase 5;
  verify the upstream package license and preserve its notice before
  redistribution.
- **Use:** Local dashboard only; no cloud inference is used.

## 14. Other dashboard/runtime dependencies

The exact package versions, including Streamlit's transitive dependencies,
are pinned in `requirements-lock.txt`. Their individual licenses and any
native/bundled third-party notices must be retained for binary redistribution.
Notices were not individually copied into this repository for every
transitive package. Relevant direct runtime dependencies include:

- `timm==0.9.12` — Apache-2.0.
- `pandas==3.1.2` — BSD-3-Clause.
- `Pillow==13.0.0` — HPND-style permissive license; retain upstream notice.
- `pyarrow==26.0.1` — Apache-2.0.
- `protobuf==7.36.2` — BSD-3-Clause.
- `PyYAML==6.0.4` — MIT.
- `requests==2.34.2` — Apache-2.0.
- `psutil==7.2.2` — BSD-3-Clause.
- Python packaging/native dependencies may bundle further components and
  license files; inspect the exact locked wheel notices before redistribution.

## 15. Python pytest

- **Package:** `pytest==9.2.0`
- **License:** MIT.
- **Use:** Development/testing only in the baseline environment.
- **Source:** <https://pytest.org/>

## 16. Mobile browser components

- **Component:** `mobile.html` and browser APIs.
- **Third-party status:** No external JavaScript package is bundled. Browser vendor APIs and Web Speech API behavior remain browser/vendor dependent.
- **Legal/safety status:** no separate licenses were identified for the HTML file itself beyond the repository MIT notice.

## 17. Items marked for verification

- Ultralytics AGPL/Enterprise implications for the complete AccessLens application.
- YOLOv8n checkpoint license and redistribution terms.
- MiDaS checkpoint/license and all training-dataset terms.
- Upstream license terms for MiDaS-associated pretrained weights, including whether the MiDaS checkpoint's embedded EfficientNet weights have additional restrictions.
- Streamlit's exact installed-package license and notice.
- `pypiwin32`, `comtypes`, and any package/native notices needed by optional
  Windows speech paths.
- All license texts and bundled notices for locked transitive wheels before a
  binary or container distribution.
- Any CUDA, cuDNN, TensorRT, Windows, or NVIDIA redistributable terms if GPU
  execution is later enabled.
- IP Webcam, Android/iOS browser, gyroscope, haptic, and Web Speech API terms for the mobile integration.

## 18. Distribution recommendation

Before any public release or deployment:

1. Retain the original AssistedVision MIT license and copyright notice.
2. Decide whether AccessLens can comply with Ultralytics AGPL-3.0 or requires a commercial Enterprise License.
3. Use the exact lock for this Windows environment and collect complete
   package license/notice metadata before distribution.
4. Avoid claiming checkpoint ownership or unrestricted model redistribution without separate verification.
5. Add this notice and all applicable upstream notices to source and binary distributions.
