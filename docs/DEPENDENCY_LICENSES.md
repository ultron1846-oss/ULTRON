# Transitive dependency license inventory

**Scope:** Python trees from `requirements-ai.txt` + `requirements-test.txt` as
installed in the review environment, and the npm tree from `package-lock.json`.
`requirements-seed.txt` is listed separately (optional tooling, not installed).
Bootstrap packages (`pip`, `setuptools`, `wheel`) and review tooling
(`pip-audit`) are excluded by design.

**Purpose:** evidence for the Phase 14 owner gate item 'transitive dependency
license/SBOM review'. This document does not choose the project license and
makes no distribution or release claim.

**Regenerate:** `python tools/dependency_licenses.py` (check mode: `--check`).
Use a clean venv created only from `requirements-ai.txt` and
`requirements-test.txt` so review tooling stays out of the inventory.

## Python distributions (33)

| Distribution | Version | License |
| --- | --- | --- |
| cuda-bindings | 13.5.0 | Apache-2.0 |
| cuda-pathfinder | 1.9.1 | Apache-2.0 |
| cuda-toolkit | 13.2.2 | UNKNOWN |
| filelock | 4.3.2 | MIT |
| fsspec | 2026.9.0 | BSD-3-Clause |
| iniconfig | 2.3.1 | MIT |
| Jinja2 | 3.1.6 | BSD License |
| MarkupSafe | 3.0.4 | BSD-3-Clause |
| mpmath | 1.3.0 | BSD |
| networkx | 3.6.1 | BSD-3-Clause |
| nvidia-cublas | 13.4.1.3 | LicenseRef-NVIDIA-Proprietary |
| nvidia-cuda-cccl | 13.3.5.0.6 | LicenseRef-NVIDIA-Proprietary |
| nvidia-cuda-cupti | 13.2.86 | LicenseRef-NVIDIA-Proprietary |
| nvidia-cuda-nvrtc | 13.2.86 | LicenseRef-NVIDIA-Proprietary |
| nvidia-cuda-runtime | 13.2.86 | LicenseRef-NVIDIA-Proprietary |
| nvidia-cudnn-cu13 | 9.26.0.51 | LicenseRef-NVIDIA-Proprietary |
| nvidia-cufft | 12.2.0.57 | LicenseRef-NVIDIA-Proprietary |
| nvidia-cufile | 1.17.1.22 | LicenseRef-NVIDIA-Proprietary |
| nvidia-cusolver | 12.2.0.11 | LicenseRef-NVIDIA-Proprietary |
| nvidia-cusparse | 12.7.10.12 | LicenseRef-NVIDIA-Proprietary |
| nvidia-cusparselt-cu13 | 0.8.1 | NVIDIA Proprietary Software |
| nvidia-nccl-cu13 | 2.30.7 | LicenseRef-NVIDIA-Proprietary |
| nvidia-nvjitlink | 13.5.37 | LicenseRef-NVIDIA-Proprietary |
| nvidia-nvshmem-cu13 | 3.7.2 | LicenseRef-NVIDIA-Proprietary |
| nvidia-nvtx | 13.2.86 | LicenseRef-NVIDIA-Proprietary |
| packaging | 26.4 | Apache-2.0 OR BSD-2-Clause |
| pluggy | 1.7.0 | MIT |
| Pygments | 2.21.0 | BSD-2-Clause |
| pytest | 9.2.0 | MIT |
| sympy | 1.14.0 | BSD |
| torch | 2.15.0 | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib |
| triton | 3.9.0 | MIT |
| typing_extensions | 4.16.0 | PSF-2.0 |

## npm packages (21)

| Package | Version | License |
| --- | --- | --- |
| @typescript/typescript-aix-ppc64 | 7.0.2 | Apache-2.0 |
| @typescript/typescript-darwin-arm64 | 7.0.2 | Apache-2.0 |
| @typescript/typescript-darwin-x64 | 7.0.2 | Apache-2.0 |
| @typescript/typescript-freebsd-arm64 | 7.0.2 | Apache-2.0 |
| @typescript/typescript-freebsd-x64 | 7.0.2 | Apache-2.0 |
| @typescript/typescript-linux-arm | 7.0.2 | Apache-2.0 |
| @typescript/typescript-linux-arm64 | 7.0.2 | Apache-2.0 |
| @typescript/typescript-linux-loong64 | 7.0.2 | Apache-2.0 |
| @typescript/typescript-linux-mips64el | 7.0.2 | Apache-2.0 |
| @typescript/typescript-linux-ppc64 | 7.0.2 | Apache-2.0 |
| @typescript/typescript-linux-riscv64 | 7.0.2 | Apache-2.0 |
| @typescript/typescript-linux-s390x | 7.0.2 | Apache-2.0 |
| @typescript/typescript-linux-x64 | 7.0.2 | Apache-2.0 |
| @typescript/typescript-netbsd-arm64 | 7.0.2 | Apache-2.0 |
| @typescript/typescript-netbsd-x64 | 7.0.2 | Apache-2.0 |
| @typescript/typescript-openbsd-arm64 | 7.0.2 | Apache-2.0 |
| @typescript/typescript-openbsd-x64 | 7.0.2 | Apache-2.0 |
| @typescript/typescript-sunos-x64 | 7.0.2 | Apache-2.0 |
| @typescript/typescript-win32-arm64 | 7.0.2 | Apache-2.0 |
| @typescript/typescript-win32-x64 | 7.0.2 | Apache-2.0 |
| typescript | 7.0.2 | Apache-2.0 |

## requirements-seed.txt (not installed in review environment)

| Requirement | Note |
| --- | --- |
| datasets | Not installed in the review environment; verify the license at install time (pip-audit covers the version floors in requirements-seed.txt). |
| fsspec | Not installed in the review environment; verify the license at install time (pip-audit covers the version floors in requirements-seed.txt). |
| huggingface_hub | Not installed in the review environment; verify the license at install time (pip-audit covers the version floors in requirements-seed.txt). |

## Owner review required

The following installed distributions expose no license metadata
(`UNKNOWN` above); confirm their licenses before any release:

- `cuda-toolkit` 13.2.2
