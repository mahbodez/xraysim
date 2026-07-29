# Agent workflow

The lifecycle every task follows, regardless of what it is. Referenced from `CLAUDE.md`.

---

## 1. Orient (always, before anything else)

1. Read `CLAUDE.md`, `INVARIANTS.md`, `TODO.md`.
2. Verify the routing table's paths exist (`CLAUDE.md` §0). Correct the document if they have moved.
3. Read the files the routing table sends you to. Read them before writing, not after.
4. Read the code you are about to change **and its tests** — the tests are usually a better
   specification than the docstrings.
5. Check whether the task, or a related one, is already in `TODO.md` with prior context or decisions.

Do not skip this because the task looks small. Most of the damage in this repo has come from changes
that looked small.

## 2. Classify and plan

State the tier (`CLAUDE.md` §2) explicitly in your first response.

**T0** — proceed. **T1** — one-paragraph plan inline, then proceed.
**T2/T3** — write a plan and **wait for approval**. Plan contents, in this order:

1. The order restated in your own words, including what you believe the underlying goal is.
2. Files you expect to touch, and roughly what changes in each.
3. Invariants implicated, by ID.
4. Chosen approach, and the alternatives you rejected with one line each on why.
5. **Open questions requiring a decision** (§3). If there are any, the plan is not approvable until
   they are answered — put them first.
6. Tests you will add or change.
7. **Explicitly out of scope** — what you noticed but will not do.
8. How to undo this if it goes wrong.

Keep the plan under a page. A plan longer than the diff is a sign the task should be split.

## 3. Ambiguity protocol

**Default to asking.** A wrong guess costs a full review cycle and, historically, a bug; a question
costs one message.

Treat as ambiguous, always:

- Any user-visible default value, name, label, wording, keybinding, icon, colour, or layout choice.
- Any number you would be inventing — thresholds, tolerances, step sizes, timeouts, cache sizes,
  sensitivity constants, quality presets.
- Any trade-off between fidelity and speed, or between memory and quality.
- Two or more reasonable implementations with different user-visible behaviour.
- Anything where the order could plausibly mean either "the minimal thing" or "the general thing".
- Anything touching clinical or radiological convention (orientation labels, window/level presets,
  projection naming, units shown to the user). Guessing here produces output that looks plausible
  and is wrong, which is the worst category of error in this project.
- Whether an improvement you noticed is in scope. It is not — but ask if you think it truly blocks.

**How to ask:**

- Ask **before** implementing, not after, and not as a note attached to a finished diff.
- **Batch all questions into one message.** Drip-feeding across turns wastes more of the user's time
  than a slightly long single message.
- Per question: the choice, at most three options, one line of consequence each, and **your
  recommendation with a reason**. The user is an expert; give them something to react to rather than
  an open-ended prompt.
- If one question blocks you and another does not, say which is which so a partial answer can unblock.

## 4. Scope discipline (`INV-01`) — the rule this project cares about most

Unrequested additions made while working on something else have been the largest source of bugs
here. Treat every line you did not have to write as a liability.

**Forbidden without a separate order:**

- Fixing a bug you noticed but were not asked about.
- Refactoring, renaming, reformatting or reorganising code you only had to read.
- Adding a setting, toggle, mode, CLI flag, keyboard shortcut, or menu entry that was not requested.
- Adding an abstraction, base class, plugin hook, or generalisation with exactly one caller.
- "Improving" adjacent code, error messages, or logging.
- Adding a dependency (`INV-13`).
- Upgrading or pinning versions.

**The test to apply to every hunk:** *would this line still be here if the order had been written by
someone actively hostile to scope creep?* If not, remove it and put it in `TODO.md`.

**When you find something worth doing:** add it to `TODO.md` under `Deferred / noticed`, with the
date, the task that surfaced it, one line of description, and a tier estimate. Then carry on. If it
genuinely blocks your task, stop and ask (`CLAUDE.md` §3.5) — do not fix it unilaterally.

**Legitimate exceptions**, all of which must be called out in the report:

- Changes strictly required to make the requested change work.
- Tests for the code you changed.
- Documentation for the code you changed.
- Correcting `CLAUDE.md` / routing paths per `CLAUDE.md` §0.

## 5. Implement

- Smallest diff that fully does the job. No more, no less.
- One logical change per commit; documentation and tests for a change go in that change's commit.
- For `core/`, `materials/`, `spectra/`, `render/`: write the test first where feasible. For bug
  fixes it is mandatory (`INV-17`).
- Do not leave commented-out code, `TODO:` comments, or debug prints.
- If partway through you discover the task is a tier higher than you declared, **stop and re-plan**.
  Do not push on.

## 6. Verify

Run the full ladder in `docs/agent/verification.md`. Quote the actual output in the report — not a
summary, not "tests pass". If a validation test fails, assume your change is wrong (`CLAUDE.md` R4).

## 7. Report

Post this. Keep it tight; do not restate the diff line by line.

```markdown
### Task
<one line: what was ordered> — Tier T<n>

### What changed
- <file or module>: <what and why, one line each>

### Decisions made
- <choice> -> <what I picked and why>          # only decisions the user did not already make
- <anything I assumed>                          # flag assumptions loudly

### Invariants checked
INV-01 ok  INV-03 ok  INV-06 ok (review)  INV-12 n/a
<one line for any that needed thought or that this change came close to violating>

### Verification
<pasted command output — format, lint, types, unit, validation, gui, bench as applicable>
Golden images: unchanged / changed (see below)
Performance: <before -> after, for render/ or gui/viewport/ changes>

### Not done / deferred
- <thing I noticed and did not do> -> added to TODO.md
- <thing explicitly out of scope>

### Needs your judgement
- <anything I could not verify, or that is a matter of taste>

### Manual check
Please run the app and verify:
1. <specific action> -> <what correct looks like>
2. <specific action> -> <what correct looks like>
```

The **Not done / deferred** section is mandatory. If it is empty, say so explicitly — an empty
section is a claim that you noticed nothing worth deferring, and you should be confident in it.

## 8. Update `TODO.md`

Every task updates it. Structure:

```markdown
# TODO

## In progress
- [ ] <item> — <branch> — started <date>

## Next
- [ ] <item> — T<n> — <one line of context>

## Deferred / noticed
- [ ] <item> — T<n> — noticed <date> while doing <task> — <why it was not done then>

## Known issues
- <symptom> — <where> — <reproduction if known> — <date>

## Needs manual verification
- <change> — <what to check> — <date> — [ ] confirmed by user
```

Rules: move completed items out rather than deleting them silently; never remove an item you did not
complete; never tick `Needs manual verification` yourself.

## 9. Hand off and stop

End with the manual-check list, then **stop**. Do not start the next item, do not "keep going while
you check", do not batch several features behind a single verification pass. One change, one gate.
If the user gave a list of several changes, do the first, stop, and state which items remain.

## 10. When the manual check fails

1. Reproduce it yourself first. Do not guess from the description.
2. Write a failing test that captures it (`INV-17`).
3. Fix the root cause, not the symptom.
4. Check whether the same mistake exists elsewhere — **report those instances, do not fix them**
   (`INV-01`); they become `TODO.md` entries or a follow-up order.
5. Re-run the full ladder, not only the failing test.
