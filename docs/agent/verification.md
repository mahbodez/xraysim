# Verification

Your environment has a CUDA GPU, offscreen Qt, and the full test suite. "I could not verify this" is
therefore almost never true. If it is true in a specific case, say so explicitly and supply a manual
test script — do not leave it unsaid.

---

## 1. Commands — verify these before trusting them

These are the expected commands. **On your first task in a session, confirm them against
`pyproject.toml`, `Makefile` / `noxfile.py`, and `.github/workflows/`.** If they differ, use the real
ones and fix this document as the first commit (`CLAUDE.md` §0). Never invent a command; if you
cannot determine how to run something, stop and ask.

```bash
# environment
uv sync                      # or: pip install -e ".[dev]"

# 1. format and lint
ruff format .
ruff check . --fix

# 2. types
mypy xraysim/core xraysim/materials xraysim/spectra xraysim/render xraysim/api

# 3. fast unit loop  (seconds — run constantly while working)
pytest -q -m "not validation and not gui and not slow and not bench"

# 4. physics validation V1-V14  (required for anything touching physics, geometry or render)
pytest -q -m validation

# 5. GUI, offscreen  (required for anything under gui/)
QT_QPA_PLATFORM=offscreen pytest -q -m gui

# 6. benchmarks  (required for render/ or gui/viewport/) -- NO TESTS CARRY THIS MARKER
# `pytest -m bench` currently collects nothing and exits 5. The performance gate is
# still required for render/ and gui/viewport/ work; until benchmarks exist, measure
# the affected path directly and quote the numbers in the report.
pytest -q -m bench

# 7. headless purity  (INV-02) -- NOT IMPLEMENTED, see TODO.md
# tests/test_headless_purity.py does not exist. INV-02 still holds and is still your
# responsibility; there is simply no automated check for it yet. Verify by hand:
#   python -c "import xraysim, sys; assert 'PySide6' not in sys.modules"
```

Run them in order and stop at the first failure. Quote real output in the report — not "all tests
pass".

## 2. What each tier is for

| Tier | Catches | When required |
|---|---|---|
| Format / lint | Style drift, unused imports, obvious errors | Always |
| mypy | Interface breakage, `None` handling, unit-type confusion | Always |
| Unit | Logic regressions | Always |
| Validation V1–V14 | **Physics correctness.** These encode NIST agreement, analytic slab/sphere transmission, Siddon convergence, HVL, beam hardening, inverse-square/obliquity, noise statistics, priority nesting, determinism, golden images, headless purity | Any change to `core/`, `geometry/`, `materials/`, `spectra/`, `render/`, `detector/`, `api/` |
| GUI offscreen | Widget wiring, command/undo grouping, picking, event handling | Any change under `gui/` |
| Bench | Frame-time and throughput regressions | `render/`, `gui/viewport/` |

A validation failure means your change is wrong until you have proven otherwise, and proving
otherwise means an argument from physics, not from convenience (`CLAUDE.md` R4, `INV-16`).

## 3. CI

Detect whether `.github/workflows/` exists.

- **If it exists:** ensure your change would pass it; state which platforms it covers.
- **If it does not:** say so once in your report and note that local verification is the only gate.
  Do **not** add CI as part of another task — propose it as a separate order (`INV-01`).

## 4. Physics changes

For any change to attenuation, spectra, the detector chain, or renderer numerics:

- Name the validation tests that exercise the changed path, by number.
- If a constant or model changed, cite the source in the docstring and the report (`CLAUDE.md` R7).
- Never regenerate `data/*.npz` in passing. Regeneration happens only via the committed
  `tools/build_*.py` scripts, only when ordered, and with provenance recorded (`INV-07`).
- State the expected direction and magnitude of the numerical effect **before** you measure it, then
  compare. A change whose effect surprises you is a change you do not yet understand.

## 5. Golden images (`CLAUDE.md` R5, `INV-16`)

The user reviews rendered output manually. Therefore:

1. **Never regenerate a golden image to make a test pass.** Not once, not "obviously fine".
2. If golden images change, stop and report, per image:
   - RMS difference and max absolute difference, in the image's own units;
   - SSIM;
   - the number and location of pixels exceeding tolerance;
   - whether you expected the change, and the mechanism that caused it.
3. State plainly: **intended** or **unintended**. If unintended, treat it as a bug in your change.
4. Wait for explicit approval, phrased as an instruction to update the goldens. Then regenerate,
   bump `physics_version` or `render_version`, and add a CHANGELOG entry (`INV-12`).
5. The automated guard — goldens changed but no version bumped → fail — is a backstop, not a
   substitute for step 2.

## 6. Reproducibility

Every rendered output carries a sidecar recording the complete resolved parameter set, the library
version, `physics_version`, `render_version`, the git commit, and the seed. Any change that could
alter output must keep this true, and must bump the relevant version so that two datasets generated
at different times are comparable — or provably not.

When in doubt about whether a change can alter output: it can. Bump, and say why in the CHANGELOG.

## 7. Performance gates (`INV-19`)

Required for `render/` and `gui/viewport/`. Report a table:

```
                                before      after     delta
volume DRR 1024^2, 512^3        142 ms      139 ms    -2.1%
mesh all-hits 512^2, 20 objs     18 ms       19 ms    +5.6%   <- justify or revert
viewport idle frame               6 ms        6 ms     0.0%
```

Rules: same machine, same scene, same settings, median of ≥5 runs after a warm-up. A regression >5%
on any tracked benchmark must be justified in the report or reverted. An unexplained improvement
deserves the same scrutiny as a regression — it usually means something is no longer being computed.

## 8. Things that are review-enforced, not automated

State in every report that you checked these, because nothing else will:

- `INV-01` no unrequested work
- `INV-06` `Λ` never blurred or filtered
- `INV-14` no blocking the Qt main thread (partially automated)
- `INV-20` capability degradation is loud
- Threading correctness, GPU-call placement, cache-invalidation coverage

If you did not actually check one, say that instead. An unverified claim in a report is worse than an
admitted gap.
