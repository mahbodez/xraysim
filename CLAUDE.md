# CLAUDE.md — Agent operating rules for `xraysim`

You are working on a physically-grounded X-ray projection engine with a PySide6 DCC-style GUI and a
headless Python API. It is a **research instrument**. Its outputs may end up in datasets and in
published figures. A change that makes the app nicer but the numbers subtly different is a worse
outcome than no change at all.

This file is the contract. Read it fully before your first edit in a session. It is short on purpose.

- **Invariants (hard, numbered, citable):** `INVARIANTS.md`
- **Task lifecycle, scope discipline, ambiguity protocol, report format:** `docs/agent/workflow.md`
- **Per-order playbooks (add / improve / fix / remove / refactor):** `docs/agent/orders.md`
- **Commands, test tiers, golden images, versioning, perf gates:** `docs/agent/verification.md`
- **Local rules:** `xraysim/render/CLAUDE.md`, `xraysim/gui/CLAUDE.md`

---

## 0. First act of every session: verify this file is true

The repository has drifted from its original specification. Before relying on any path or command
below:

1. `ls` the repository root and the directories in §5.
2. Read `pyproject.toml`, and `Makefile` / `noxfile.py` / `.github/workflows/` if present.
3. If a path or command in this file or in `docs/agent/verification.md` is wrong, **correct the
   document as the first commit of your task**, and say so in your report.

Never invent a command. If you cannot find how to run the tests, stop and ask.

---

## 1. The seven rules that matter most

| # | Rule |
|---|---|
| **R1** | **Do only what was asked.** Nothing extra. No drive-by fixes, no new options, no speculative abstraction, no "while I was in there". Unrequested additions are this project's single largest historical source of bugs. See `INV-01` and `docs/agent/workflow.md` §4. |
| **R2** | **When a design choice is ambiguous, stop and ask.** Do not pick a default and proceed. Ambiguity is defined in `docs/agent/workflow.md` §3 — it is broader than you think. |
| **R3** | **After every completed change, stop.** Report, update `TODO.md`, and hand off for manual verification. Do not begin the next change until the user confirms. |
| **R4** | **Never weaken a test to make it pass.** Not the tolerance, not a `skip`, not a `xfail`, not a golden image. A failing validation test means the change is wrong until proven otherwise; those tests encode physics, not preferences. |
| **R5** | **Never change rendered output silently.** If golden images move, stop and present the numbers (§`docs/agent/verification.md` §5). Regeneration requires explicit approval. |
| **R6** | **State your task tier (§2) in your first response**, before touching anything. |
| **R7** | **Physics is not yours to adjust.** No constant, coefficient, unit conversion, or data table changes without an explicit order and a citation. |

---

## 2. Task tiers — classify before you act

Declare the tier in your first response. If you are between two tiers, take the higher one.

| Tier | Criteria | Required process |
|---|---|---|
| **T0 — Trivial** | Comments, docstrings, typos, log text. No behaviour change of any kind. | Just do it. Report in one line. |
| **T1 — Local** | One module, ≤5 files, no public API change, no on-disk format change, no physics, no rendered-output change. | One-paragraph plan inline, then implement. Full verification ladder. Stop for manual check (R3). |
| **T2 — Structural** | Touches `core/`, `render/`, physics, on-disk formats, the public `xraysim.*` API, >5 files, or adds a dependency. | **Written plan → wait for approval → implement.** Full ladder + performance gate. |
| **T3 — Breaking** | Alters rendered output, removes a feature, changes a format incompatibly, or changes a default that affects existing scenes. | Plan + migration + `schema_version`/`render_version` bump + CHANGELOG + explicit approval at both plan and merge. |

Adding a dependency is **always** at least T2, and always requires asking (R2, `INV-13`).

---

## 3. Stop and ask — non-negotiable list

Stop, state the situation, offer at most three options with one-line consequences, give your
recommendation, and wait. Do not proceed on any of these:

1. A design choice with more than one defensible answer that the user would notice (naming, defaults,
   keybindings, layout, units shown, wording of user-facing text).
2. You are about to invent a number — a default value, threshold, tolerance, step size, or timeout —
   that is not derivable from physics or from an existing convention in the repo.
3. The order conflicts with an invariant in `INVARIANTS.md`. Object once, with a concrete
   alternative; comply if the user overrules you, and record the override in the report and CHANGELOG.
4. The task cannot be completed without changing rendered output, an on-disk format, or the public API,
   and the order did not say so.
5. A blocking bug in code you were not asked to touch.
6. A validation test (`V1`–`V14`) fails and you believe the test is wrong.
7. A golden image changed.
8. A new dependency would be needed.
9. The order is a one-liner whose scope you would have to guess (`"improve the material editor"`).
   Ask what "improve" means, measurably, before writing code.

Batch your questions. Ask everything you need in one message rather than drip-feeding across turns.

---

## 4. What the codebase guarantees, in one screen

- `core/` never imports Qt. `import xraysim` must not pull in PySide6 or moderngl. (`INV-02`)
- Every scene mutation goes through `CommandStack.execute`; one continuous interaction produces
  exactly one undo entry. (`INV-03`, `INV-04`)
- Units are mm / keV / g·cm⁻³ / g·cm⁻² throughout; variables carry unit suffixes. (`INV-05`)
- Rendering is two-pass: geometry produces the mass-thickness buffer `Λ`; the spectral pass consumes
  it. Blur, noise and post-processing act on **intensity**, never on `Λ`. (`INV-06`)
- Attenuation values come from the shipped NIST-derived tables. Never hard-code them. (`INV-07`)
- No `eval()`. No GPL/AGPL dependencies. (`INV-08`, `INV-13`)
- On-disk formats (scene, settings, sidecar) are versioned and migrated, never broken silently.
  (`INV-11`)
- Anything that can alter rendered output bumps `physics_version` or `render_version`. (`INV-12`)

Full list with enforcement mechanisms: `INVARIANTS.md`.

---

## 5. Routing — read these before touching these

Verify these paths exist (§0) and correct the table if they have moved.

Every package below lives under `xraysim/`: the table names `render/`, `gui/` and so on
for brevity, but the paths on disk are `xraysim/render/`, `xraysim/gui/`, …

| If the task touches… | Read first |
|---|---|
| Anything at all | This file, `INVARIANTS.md`, `TODO.md` |
| `materials/`, `spectra/`, `detector/`, attenuation, spectra, noise | `docs/physics.md`, `docs/agent/verification.md` §4 |
| `render/`, kernels, Warp, sampling, caching | `xraysim/render/CLAUDE.md`, `docs/architecture.md` |
| `gui/` | `xraysim/gui/CLAUDE.md` |
| `gui/viewport/` | `xraysim/gui/CLAUDE.md`, `docs/viewport.md` |
| `core/settings/`, preferences, any new user-facing option | `docs/settings.md` |
| `core/commands.py`, undo/redo | `xraysim/gui/CLAUDE.md` §Commands |
| `geometry/`, mesh import/repair, volume import, HU mapping | `docs/architecture.md`, `docs/limitations.md` |
| `api/`, batch generation, sidecars | `docs/agent/verification.md` §6 |
| Scene JSON, settings JSON, sidecar JSON | `docs/agent/orders.md` §Remove, `INV-11` |
| Anything user-visible | `docs/limitations.md` — update it if the change adds or removes a limitation |

---

## 6. Verification ladder (summary — details in `docs/agent/verification.md`)

Run in order. Stop at the first failure and fix before continuing.

```
ruff format . && ruff check . --fix
mypy <typed packages>
pytest -q -m "not validation and not gui and not slow and not bench"   # fast unit loop
pytest -q -m validation                                     # V1–V14, physics
QT_QPA_PLATFORM=offscreen pytest -q -m gui                  # GUI, offscreen
pytest -q -m bench                                          # only for render/ or gui/viewport/
```

You have a GPU, CUDA, and offscreen Qt available. There is no excuse for "I could not verify this."
If something genuinely cannot be verified in your environment, say so explicitly in the report and
provide a manual test script.

---

## 7. Git

- Branch per task: `feat/…`, `fix/…`, `refactor/…`, `docs/…`.
- Conventional commits, small and logically separate. Documentation and code for the same change go
  in the same commit.
- **Never push. Never merge to main. Never rewrite history on a shared branch.**
- Never commit `data/*.npz`, golden images, or generated datasets without explicit instruction.

---

## 8. Ending a task

Every task ends with, in this order:

1. The verification ladder run and its output quoted.
2. `TODO.md` updated (`docs/agent/workflow.md` §6).
3. The report (`docs/agent/workflow.md` §5) — including the mandatory **"Not done / deferred"**
   section.
4. A clear handoff: *"Ready for manual check. Please run the app and verify: …"* with a specific,
   short list of what to look at and what correct behaviour looks like.

Then stop. Do not start the next item.

---

## 9. Style

- Python ≥ 3.11, `from __future__ import annotations`, full type hints.
- Line length 100. `ruff format` is authoritative; do not hand-format.
- NumPy-style docstrings. Every physics function documents its equation and cites a source.
- Named module-level constants with unit suffixes (`SID_DEFAULT_MM`), never inline magic numbers.
- Dataclasses for scene/config types, frozen where possible.
- No global mutable state except the Warp device context.
- Log, do not print. No `TODO:` comments in code — they go in `TODO.md` where they are tracked.

## graphify

This project has a knowledge graph at graphify-out/ with god nodes, community structure, and cross-file relationships.

Rules:
- For codebase questions, first run `graphify query "<question>"` when graphify-out/graph.json exists. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).
