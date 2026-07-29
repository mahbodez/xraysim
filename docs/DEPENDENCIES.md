# Dependencies and licence audit

Target licence for this project: **Apache-2.0** (permissive, includes a patent grant).

Specification section 14 requires that every dependency marked "verify" be checked and
the result recorded here *before* it is used. This is that record.

Verified 2026-07-27 against the installed distributions' own metadata
(`importlib.metadata` / `dist-info/METADATA`), not against secondary sources.

## Runtime dependencies

| Package | Version checked | Purpose | Licence | Verdict |
|---|---|---|---|---|
| `numpy` | 2.4.6 | core arrays | BSD-3-Clause AND 0BSD AND MIT AND Zlib (bundled components) | OK |
| `scipy` | 1.17.1 | numerics | BSD-3-Clause | OK |
| `warp-lang` | 1.15.0 | GPU/CPU kernels | **Apache-2.0** | **OK — this was the one flagged "verify" in section 14.** NVIDIA ships Warp under Apache-2.0; compatible with an Apache-2.0 release. |
| `trimesh` | 4.12.2 | mesh IO | MIT | OK |
| `manifold3d` | 3.5.2 | mesh repair / boolean | Apache-2.0 | OK |
| `pydicom` | 3.0.2 | DICOM | MIT | OK |
| `nibabel` | 5.4.2 | NIfTI | MIT | OK |
| `SimpleITK` | 2.5.5 | resampling, series IO | Apache-2.0 | OK |
| `Pillow` | 12.3.0 | image IO | MIT-CMU | OK |
| `tifffile` | 2026.3.3 | 16-bit TIFF output | BSD-3-Clause | OK |

## GUI extra (`pip install xraysim[gui]`)

| Package | Version | Purpose | Licence | Verdict |
|---|---|---|---|---|
| `PySide6` | 6.11.1 | GUI toolkit | **LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only** (tri-licensed; we rely on the LGPL-3.0 option) | OK for an open-source release, **dynamic linking only**. PySide6 is imported as a shared library and never statically linked or modified, which is the condition LGPL attaches. Note this is why validation test V14 exists: the core must remain usable without importing PySide6 at all, so a user who cannot accept LGPL can use the library and get no Qt code in their process. |
| `moderngl` | 5.12.0 | viewport GL | MIT | OK |
| `pyqtgraph` | 0.14.0 | spectrum and μ(E) plots | MIT | OK |

## REST extra (`pip install xraysim[rest]`)

| Package | Purpose | Licence | Verdict |
|---|---|---|---|
| `fastapi` | REST wrapper | MIT | OK |
| `uvicorn` | ASGI server | BSD-3-Clause | OK |

## Build-time only — not runtime dependencies

These are needed only to *regenerate* the shipped data tables or to *freeze* a GUI
executable. Nothing under `xraysim/` imports them, and they are absent from
`[project.dependencies]`.

| Package | Version checked | Purpose | Licence | Verdict |
|---|---|---|---|---|
| `spekpy` | 2.5.4 | generates `data/spectra_w.npz` | **MIT** | **Verified.** Section 4.1 says: "Do not add `spekpy` as a runtime dependency without first verifying its licence… Optional integration behind a feature flag is acceptable." Its licence is MIT (Bujila & Poludniowski), which is compatible. It is used **build-time only**, by `tools/build_spectra.py`. The shipped `.npz` is a plain data table; the physics models it implements are published (Poludniowski et al., *Med Phys* 48:3630, 2021; Bujila et al., *Phys Med* 75:44, 2020) and are cited in the generator's header. |
| `matplotlib` | — | CLI plotting (`xraysim materials --plot`) | PSF/BSD-style | OK — imported lazily inside the CLI plot commands only |
| `pyinstaller` | 6.21.0 | freezes the GUI (`tools/build_gui_exe.py`) | **GPL-2.0-or-later with Bootloader Exception** | **OK as build-time only.** Verified 2026-07-29. The Bootloader Exception exists so a program frozen with PyInstaller is *not* GPL-contaminated; the frozen `xraysim-gui` remains Apache-2.0. Nothing under `xraysim/` imports PyInstaller. Not added to `pyproject.toml` (install with `conda install -c conda-forge pyinstaller`). Transitive build helpers: `altgraph` (MIT), `pefile` (MIT), `pywin32-ctypes` (BSD-3-Clause), `pyinstaller-hooks-contrib` (Apache-2.0 *or* GPL-2.0; we rely on Apache-2.0). |

## Explicitly rejected

Section 14 forbids GPL/AGPL dependencies because they are incompatible with a permissive
release. Checked and **not used**:

| Package | Licence found | Decision |
|---|---|---|
| `PyMeshFix` | GPL | **Rejected.** Mesh repair is done with `manifold3d` (Apache-2.0) instead. |
| `pymeshlab` | GPL | **Rejected.** |
| `xpecgen` | **GPLv3** (verified on PyPI, 2026-07-27) | **Rejected.** This was a candidate for spectrum generation; SpekPy (MIT) is used instead. |
| `gVirtualXray` | not verified | **Not used.** Section 14 says do not link without checking; it was not needed, so it was not checked and not added. |
| `xraydb` | **no licence declared** on PyPI (verified 2026-07-27) | **Rejected.** Considered for fluorescence line data. Section 14: "If a licence cannot be verified, do not add the dependency." Tungsten characteristic line energies are instead derived from the shipped NIST absorption-edge data as differences of binding energies, which reproduces the accepted values to better than 0.05 keV. |
| `vtk` | mixed, some modules GPL-adjacent | **Not used.** |

## Shipped data files and their provenance

Data is not code, but its provenance matters just as much for a research tool.

| File | Source | Status |
|---|---|---|
| `xraysim/data/nist_xcom.npz` | NIST SRD 126, *X-Ray Mass Attenuation Coefficients* (Hubbell & Seltzer), element tables Z = 1–92 | **Public domain.** US Government work; see <https://www.nist.gov/disclaimer>. Regenerate with `tools/build_xcom_tables.py`. |
| `xraysim/data/materials_icru.json` | NIST XAAMDI Tables 1 and 2; tissue compositions therein are ICRU Report 44 (1989). Alloys from ASTM F138 / F75 composition ranges. Stoichiometric compounds computed from IUPAC 2021 atomic weights. | Public domain (NIST) plus values computed here. Every material records its own `provenance` field. Regenerate with `tools/build_material_presets.py`. |
| `xraysim/data/spectra_w.npz` | Generated with SpekPy v2 (MIT) | Data table; generator and citations recorded in the `.npz` itself under `generator`. Regenerate with `tools/build_spectra.py`. |
| `tests/validation/nist_reference.json` | NIST XAAMDI element and compound tables | Public domain. Used as the *independent* reference for validation test V1. |
| `xraysim/gui/resources/logo.png` | Generated by the author with ChatGPT Image (OpenAI), 1254x1254 RGBA | Application icon. No third-party licence attaches: OpenAI's Terms of Use assign the author all rights OpenAI holds in generated output. Note for downstream reuse that purely machine-generated images may attract little or no copyright protection in some jurisdictions — which weakens what can be *claimed* over them, not the project's right to ship them. |
| `xraysim/gui/resources/splash.png` | Generated by the author with ChatGPT Image (OpenAI), 1536x1024 RGB | Start-up splash screen. Same terms as above. |
| `packaging/xraysim.ico` | Derived from `logo.png` | Build-time only: the executable icon for the PyInstaller freeze. Multi-resolution (16/32/48/64/128/256). Regenerate with Pillow: `Image.open("xraysim/gui/resources/logo.png").convert("RGBA").save("packaging/xraysim.ico", sizes=[(16,16),(32,32),(48,48),(64,64),(128,128),(256,256)])`. |

## How to re-run this audit

```bash
python - <<'EOF'
from importlib.metadata import distribution
for name in ("numpy","scipy","warp-lang","trimesh","manifold3d","pydicom",
             "nibabel","SimpleITK","Pillow","tifffile","PySide6","moderngl","pyqtgraph"):
    md = distribution(name).metadata
    lic = md.get("License-Expression") or md.get("License") or ""
    cls = [c for c in md.get_all("Classifier") or [] if "License" in c]
    print(f"{name:14s} {distribution(name).version:12s} {lic.splitlines()[0] if lic else cls}")
EOF
```
