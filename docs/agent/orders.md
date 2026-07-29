# Order playbooks

The workflow in `docs/agent/workflow.md` is the same for every task. What differs is the obligations
attached to the *kind* of order. Identify the kind first; if an order mixes kinds ("fix the spinner
and while you're there add units"), split it into separate tasks and separate verification gates.

---

## ADD a feature

**Before writing anything**

1. Confirm it does not already exist in some form. Grep, read `TODO.md`, read the relevant docs.
   Re-implementing an existing capability under a new name is a common and expensive failure.
2. Determine the **smallest version that satisfies the order**. Ship that. Generality is a separate,
   later order (`INV-01`).
3. Ask about every user-visible decision the order left open — name, default, placement, keybinding,
   units shown, behaviour at limits (`workflow.md` §3). Do not pick and proceed.

**Obligations**

- Any user-configurable value goes into the **settings schema**, never a hard-coded constant or an
  ad-hoc widget attribute. If the feature adds no schema entry but is configurable, it is wrong.
- Anything that mutates the scene is a `Command` (`INV-03`), with correct grouping (`INV-04`).
- Anything user-visible in the viewport respects the existing display settings rather than
  introducing a parallel set.
- New public API surface is documented and added to the changelog.
- Tests: at minimum a unit test of the logic and, for GUI, an offscreen test of the interaction.
- If it can alter rendered output, it is T3 — version bump, CHANGELOG, golden review (`INV-12`).
- Update `docs/limitations.md` if the feature introduces or removes a limitation.

**Do not**: add adjacent features that "obviously belong with it", add a settings page you were not
asked for, or build an extension point for a hypothetical second use.

---

## IMPROVE something

The word "improve" is not actionable on its own. This is the order type most likely to go wrong.

**Before writing anything**

1. **Define the metric.** What, measurably, is better afterwards? Frame time? Fewer clicks? Memory?
   Accuracy against a reference? Legibility at a stated zoom? If the order does not say, **ask**
   (`CLAUDE.md` §3.9). Do not substitute your own idea of better.
2. **Measure the current state** and record the number. An improvement without a before-number is
   an assertion, not a result.
3. Establish the constraint: what must **not** change. Usually: rendered output, public API,
   existing keybindings, on-disk formats.

**Obligations**

- Report before → after for the stated metric. If you cannot measure it, say so and describe what you
  changed and why you believe it is better; do not claim an improvement you did not measure.
- Changing behaviour beyond the metric is scope creep, even when the extra change is genuinely
  better. Note it in `TODO.md` instead.
- Subjective/UX improvements: propose 2–3 concrete options with a recommendation and wait, rather
  than implementing your favourite.

---

## FIX a bug

**Before writing anything**

1. **Reproduce it.** A fix for a bug you have not reproduced is a guess.
2. **Write a failing test** that captures the symptom (`INV-17`). Confirm it fails on the current
   commit and say so in the report.
3. Find the **root cause**. If the fix is at a different layer from the symptom, explain why in the
   report.

**Obligations**

- The test fails before, passes after. Both facts stated explicitly.
- Do not fix by widening a tolerance, adding a special case at the call site, or catching and
  swallowing an exception, unless that genuinely is the root cause.
- **Search for the same mistake elsewhere and report every instance — do not fix them** (`INV-01`).
  They become `TODO.md` entries or a follow-up order the user gives you.
- If the bug is in physics or numerics, it is T3: the fix changes output, so bump the version,
  present the golden-image deltas, and wait for approval (`INV-12`, `CLAUDE.md` R5).
- Add the bug's symptom to `TODO.md` → `Known issues` only if it is not fully fixed.

**Never**: fix a test instead of the code (`INV-16`).

---

## REMOVE a feature

**Before writing anything**

1. Find **every** reference: code, tests, settings schema, keymap, docs, `TODO.md`, example scenes,
   golden images, sidecar fields.
2. Determine the on-disk impact. If scene, settings or sidecar files in the wild contain fields for
   this feature, removal is **T3** and requires a migration (`INV-11`): the loader must accept old
   files, drop or translate the field, back up the original, and bump `schema_version`.
3. Ask whether the user wants **deletion or deprecation**. Deprecation (warn, keep working for one
   version) is often right for public API; deletion is usually right for GUI affordances.

**Obligations**

- Remove the settings-schema entries and the keymap bindings, not just the code.
- Remove the documentation for it, and add a CHANGELOG entry.
- Delete the feature's tests; do not leave them skipped.
- Confirm nothing else silently depended on a side effect of the removed code — run the full ladder,
  and specifically the validation suite, since dead-looking code in `render/` frequently is not.
- If removal changes rendered output, `INV-12` applies.

---

## REFACTOR

**Definition:** behaviour is bit-identical afterwards. If output changes, it was not a refactor —
stop, reclassify as T3, and re-plan (`INV-18`).

**Obligations**

- Validation suite and golden images unchanged, verified by comparison against the parent commit.
  Quote that comparison in the report.
- Public API unchanged, or the change is called out and versioned.
- No behaviour "improvements" smuggled in. If you find a bug during the refactor, report it and put
  it in `TODO.md`; fixing it in the same commit destroys the guarantee that the refactor is safe.
- Refactors are only performed when explicitly ordered (`INV-01`). Never as part of another task.
- Prefer a sequence of small, independently verifiable commits over one large rearrangement.

---

## Cross-cutting: orders that touch physics or output

Any order in any of the categories above that touches `materials/`, `spectra/`, `detector/`, or the
numerics in `render/`:

- Is at least **T2**, and **T3** if output moves.
- Requires a citation for any changed constant, coefficient or model (`CLAUDE.md` R7).
- Requires the validation suite (`V1`–`V14`) to pass, and the affected tests identified by number in
  the report.
- Requires golden-image deltas presented numerically and approved before any regeneration
  (`docs/agent/verification.md` §5).
- Requires a `physics_version` or `render_version` bump plus a CHANGELOG entry describing the
  numerical effect, not just the code change (`INV-12`).

If you find yourself reasoning "this should be equivalent" about a numerical change — measure it
instead. `exp`, interpolation order, sampling and summation order are not associative in floating
point, and "should be equivalent" is how a dataset quietly stops matching the one before it.
