# INVARIANTS.md

Stable, citable rules. IDs never change or get reused; retired invariants stay in the file marked
`RETIRED` with the date and reason.

Cite the IDs you checked in every report (`CLAUDE.md` §8). Citing an ID means you actually verified
it for this change, not that you read it.

**Enforcement column legend**
- `auto` — a test or lint fails if violated. Trust it, but do not let it substitute for thinking.
- `review` — no automated check exists. You are the enforcement. State explicitly in the report that
  you checked it.
- `auto+review` — partially automated; the automation catches the common case only.

---

## Process invariants

### INV-01 — No unrequested work
The diff contains nothing that is not traceable to the order or to a rule in `CLAUDE.md`. No
drive-by refactors, no extra options, no new modes, no speculative abstraction, no additional
logging, no new files beyond what the task requires. Improvements you notice go to `TODO.md`, not
into the diff.
**Enforcement:** `review` — mandatory "Not done / deferred" report section; for T2+ every file in
`git diff --stat` must be justified in the report.
**Rationale:** this is the project's largest historical bug source.

### INV-02 — `core/` is Qt-free
`import xraysim` and `import xraysim.core.*` must succeed with PySide6 and moderngl uninstalled.
**Enforcement:** `auto` — `tests/test_headless_purity.py` (blocks the modules in `sys.modules` and imports).

### INV-03 — All scene mutation via commands
No widget, no tool, no importer mutates a scene node directly. Everything goes through
`CommandStack.execute` with a serializable `Command`.
**Enforcement:** `auto+review` — AST test forbidding attribute assignment on scene-node types outside
`core/commands/`; review for the rest.

### INV-04 — One undo entry per continuous interaction
A gizmo drag, a spinner scrub, a slice-plane drag: one entry each, via `begin_group`/`end_group`.
**Enforcement:** `auto` — `pytest-qt` test driving ≥200 synthetic move events and asserting the stack
grew by exactly 1.

### INV-05 — Units
mm, keV, g·cm⁻³, mass thickness g·cm⁻², radians internally / degrees at the boundary. Variables and
fields carry unit suffixes. The `mm→cm` conversion exists in exactly one helper.
**Enforcement:** `auto+review` — naming lint on public dataclass fields; unit tests on the helper;
review elsewhere.

---

## Physics and rendering invariants

### INV-06 — Never blur, filter, denoise or interpolate `Λ`
Focal-spot blur, off-focus, MTF, grid, noise and post-processing operate on **intensity**, after the
spectral pass. `exp` does not commute with convolution.
**Enforcement:** `review` — plus V2/V6 will drift if violated, which is a lagging indicator only.

### INV-07 — Attenuation data comes from the tables
No hard-coded `μ/ρ` values anywhere. No editing `data/*.npz` without an explicit order; regeneration
only via the committed `tools/build_*.py` scripts with provenance recorded.
**Enforcement:** `auto` — V1 checks tables against NIST reference values; checksum test on `data/`.

### INV-08 — No `eval()` / `exec()`
User expression input is parsed with a restricted AST walker over an explicit whitelist.
**Enforcement:** `auto` — grep/AST test over the package; adversarial input test.

### INV-09 — Determinism
Same seed, same inputs, same version → bit-identical output.
**Enforcement:** `auto` — V12.

### INV-10 — The object-ID buffer is never multisample-resolved
Averaging integer IDs produces IDs that identify nothing and breaks picking along every silhouette.
**Enforcement:** `auto` — silhouette picking regression test with MSAA enabled.

### INV-11 — On-disk formats are versioned and migrated
Scene JSON, settings JSON and sidecar JSON each carry `schema_version`. Any incompatible change ships
an ordered migration, backs up the original, and preserves unknown keys on round-trip.
**Enforcement:** `auto` — round-trip and migration tests over stored fixture files from each prior
version.

### INV-12 — Output-affecting changes bump a version
Any change that can alter a rendered image bumps `physics_version` (materials, spectra, detector
chain, attenuation) or `render_version` (sampling, geometry, numerics), adds a CHANGELOG entry
describing the numerical effect, and is stamped into every sidecar.
**Enforcement:** `auto` — CI/pre-commit check: if any golden image changed and neither version was
bumped, fail.
**Rationale:** without this, datasets generated months apart are silently incomparable.

### INV-13 — Dependencies
No GPL/AGPL dependency. Every dependency's licence is recorded in `DEPENDENCIES.md`. Adding one is
always T2 and always requires asking.
**Enforcement:** `auto` — licence scan over the resolved environment; `review` for the asking part.

### INV-14 — The GUI never blocks
Imports, full-resolution renders, volume uploads and DICOM parsing run off the main thread with
progress and cancellation. No GPU calls from worker threads.
**Enforcement:** `auto+review` — main-thread stall watchdog in GUI tests (fail if >200 ms);
review for correctness of the threading itself.

### INV-15 — Preview is not a render
Any non-trivial viewport volume preview mode displays a badge marking it as a preview, and the mode
name appears in exported screenshots.
**Enforcement:** `auto` — GUI test asserting the badge; `review` for new modes.

---

## Test integrity invariants

### INV-16 — Tests are never weakened to pass
No loosening tolerances, no `skip`, no `xfail`, no deleting assertions, no regenerating golden
images to match new output. If you believe a test is wrong, stop and ask (`CLAUDE.md` §3.6).
**Enforcement:** `auto+review` — CI diff check flagging changes to tolerance constants, skip markers
and golden files; review for intent.

### INV-17 — Bug fixes start with a failing test
A fix lands with a test that fails on the parent commit and passes on the fix commit.
**Enforcement:** `review` — the report must state which test, and that it was confirmed failing first.

### INV-18 — Refactors change nothing observable
A change labelled "refactor" must leave validation results and golden images bit-identical. If they
move, it was not a refactor — reclassify it as T3 and stop.
**Enforcement:** `auto` — golden + validation comparison against the parent commit.

---

## Performance invariants

### INV-19 — No unexplained regressions
Changes to `render/` or `gui/viewport/` report before/after numbers. A regression >5% on any tracked
benchmark must be justified in the report or reverted.
**Enforcement:** `auto+review` — benchmark harness produces the numbers; a human judges the
justification.

### INV-20 — Graceful degradation, loudly
When GPU capabilities are missing (sample count, 3D texture size, VRAM, CUDA), degrade rather than
crash — and tell the user what was degraded. Never silently render something different from what was
configured.
**Enforcement:** `review` — plus startup capability logging.
