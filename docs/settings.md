# Settings

Every configurable option in `xraysim` is declared exactly once, in
`xraysim/core/settings/schema.py`. The Preferences dialog, the JSON files, the
environment and CLI override surface, and the search index are all *generated* from
those declarations. Nothing else in the codebase may hard-code a default, a range or a
label for a user-facing option.

`xraysim.core.settings` imports nothing from Qt. The headless API loads the same schema.

---

## Three tiers

A setting belongs to exactly one tier.

| Tier | Lives in | Examples |
|---|---|---|
| **Application preferences** | `<config>/preferences.json` | theme, anti-aliasing, navigation sensitivity, keymap, import defaults |
| **Scene settings** | the `.json` scene file, under `"settings"` | viewport display state, window/level, crop boxes, transfer functions |
| **Session state** | `<config>/session.json` (plus `QSettings` for window geometry only) | last-used directories, recent files |

`<config>` is the platform config directory — `%APPDATA%\xraysim` on Windows,
`~/Library/Application Support/xraysim` on macOS, `$XDG_CONFIG_HOME/xraysim` on Linux.
`platformdirs` is used when installed; the same conventions are applied directly
otherwise, because the core must import with nothing but numpy present.
Set `XRAYSIM_CONFIG_DIR` to override the location entirely.

### Overrides across tiers

Some values plausibly belong to two tiers — viewport background colour is the canonical
example. The **preference is the default and the scene stores an override**. That is
modelled by one explicit type rather than by `if scene_value is not None` checks
scattered through the code:

```python
value = settings().overridable("viewport.background.color_top")
value.base           # what the user's preferences say
value.override       # what this scene says, or None
value.value          # the effective value
value.is_overridden  # whether to show the "overridden by scene" marker
```

Declarations mark these fields `scene_overridable=True`.

---

## Precedence

```
schema defaults  <  user preferences file  <  scene file overrides
                 <  XRAYSIM_* environment variables  <  CLI flags  <  runtime API calls
```

Each source is a *layer*, and a layer holds only the paths it actually sets. "Reset to
default" is therefore a deletion, not a write of the default value, and a preferences
file only ever contains what the user changed — it reads as a diff, not a dump.

`xraysim settings <glob>` prints the effective value of each matching setting and the
layer it came from.

---

## Environment variables

The dotted path is upper-cased with `__` for the separator:

| Setting | Variable |
|---|---|
| `viewport.aa.mode` | `XRAYSIM_VIEWPORT__AA__MODE` |
| `viewport.aa.msaa_samples` | `XRAYSIM_VIEWPORT__AA__MSAA_SAMPLES` |
| `import.drop_placement` | `XRAYSIM_IMPORT__DROP_PLACEMENT` |

## CLI flags

```
xraysim --set viewport.aa.mode=fxaa --set viewport.aa.render_scale=1.5 render scene.json
xraysim --no-config selfcheck        # ignore the preferences file entirely
```

---

## File format, versioning and migration

Files are **nested, indented JSON**, sorted by key, so a configuration can be read,
diffed, version-controlled and shared. `QSettings` is deliberately *not* used for the
preference or scene tiers: on Windows it writes to the registry, which is opaque and
un-shareable. It remains the right tool for window geometry and dock-layout blobs, which
are session state and live in the GUI layer.

```json
{
  "schema_version": 1,
  "viewport": {
    "aa": { "mode": "fxaa", "msaa_samples": 8 },
    "grid": { "spacing_mm": 25.0 }
  }
}
```

Two guarantees:

* **Unknown keys survive a round-trip.** A file written by a newer build keeps its
  unrecognised entries when an older build loads and re-saves it. Switching between
  versions never silently discards settings.
* **Migrations are ordered and backed up.** Every file carries `schema_version`. On load
  the registered migrations in `xraysim/core/settings/storage.py` run in sequence, and
  the original is copied to `<name>.bak.<version>` before the migrated form is written.

Values out of their declared range are **clamped, not rejected** — a preferences file
that asks for 16× MSAA on a driver that offers 4× should degrade, not refuse to load.
Values that cannot be interpreted at all are skipped with a warning, and the rest of the
file still loads.

---

## Change propagation

A typed signal bus with dotted-path (glob) subscription. There is no polling and no
`QTimer` re-reading configuration.

```python
from xraysim.core.settings import settings

off = settings().subscribe("viewport.aa.*", viewport.on_aa_changed)
...
off()   # detach when the widget is destroyed
```

The callback receives a `SettingChanged` carrying the path, the new value, the previous
value, the declaration, and which layer was written.

`settings().batch()` coalesces many writes into one notification per path — used by the
Preferences dialog's "reset category" and by scene loading.

### Invalidation

Each declaration's `invalidates` field names the dirty flag the change maps onto, and it
maps directly onto the **existing** render-cache flags of the original spec §7.3. No
second invalidation mechanism exists.

| `invalidates` | Effect |
|---|---|
| `None` | nothing to invalidate |
| `"viewport"` | redraw the OpenGL viewport only; no X-ray render consequence |
| a `ChangeKind` member name | that change kind, which the cache maps to a `DirtyLevel` |

This is why changing the grid colour cannot dirty Pass A, and why changing a
spectrum-affecting setting dirties Pass B only.

---

## Reproducibility

Every render's sidecar JSON carries the **fully resolved** settings under `"settings"`,
so a dataset is reproducible from its metadata alone rather than from the config files
that happened to produce it.

---

## Numeric fields

Fields declared `logarithmic=True` scrub with deltas proportional to the current
magnitude — appropriate for mAs, opacity and exposure, which span decades. Linear fields
scrub with a fixed step. That choice lives in the schema, not in each widget
instantiation.

Numeric input accepts arithmetic (`1800/2`, `sqrt(2)*100`, `x*1.5` where `x` is the
current value) and unit suffixes (`5cm` in a millimetre field yields 50). Expressions are
parsed with a restricted AST walker in `xraysim/core/expressions.py`; `eval()` is never
called, and anything outside the whitelist is refused with an inline error rather than a
dialog. The unit table lives in `xraysim/core/units.py` and is shared with the headless
API.

---

## Keymap

Shortcuts are data, not widget code. `xraysim/core/settings/keymap.py` declares every
bindable action with its shipped default (the 3ds Max-style map of the original spec
§10.3). User rebinds live in `<config>/keymap.json` and record only what changed.

Conflicts are **refused**, with a message naming the action that already owns the
sequence. Additional preset maps (Blender, Maya) can ship later as extra keymap files
without touching any widget.

---

## Adding a setting

1. Declare it in `xraysim/core/settings/schema.py` with a label, category, tooltip, and
   its `invalidates` flag.
2. Read it where it is used: `settings().get("your.path")`, or subscribe to changes.

There is no step 3. The Preferences dialog picks it up automatically, and
`tests/unit/test_settings.py` will fail if the declaration is inconsistent.
