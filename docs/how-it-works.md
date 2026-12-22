# How pi-clm works

pi-clm lets the model manage its own context. The context the model will see on its next
request is mirrored to a file; the model edits that file with ordinary tools; the edited
version becomes its next context. Pi's session history is never rewritten.

## The mirror

Before every request pi-clm writes the model-visible conversation to a private file:

```text
[[LIVE_CONTEXT version=1 revision=2 document=<nonce> baseline=<digest>]]

[[CTX_TURN document=<nonce> index=1 role=user id=1-b1ba26e534cb protected=false]]
Count lines of two commands.

[[CTX_TURN document=<nonce> index=2 role=notes id=new-tracker protected=false]]
TASK TRACKER
- ...
```

During its turn the model may rewrite that file however it likes: shorten stale tool
output in place, delete or reorder blocks, insert new ones (`id=new-…`, any role label),
grow a scratchpad, or replace everything with plain text (that becomes one `notes` block
after the original task). At the end of the turn pi-clm validates the file, keeps
untouched messages as their original objects, repairs tool-call pairs, saves the result as
a revision on the current branch, and uses it for the next request. Nothing shrinks
unless the model shrinks it; the harness only guarantees the request is legal and tells
the model how much room it has.

## What runs without the model

- **Compaction at the window** — when the context nears the model's window, where Pi would
  compact, the model is asked to compact its own context first; Pi's summary runs only if
  that does not help.
- **Calibration** — the size estimate is corrected against the provider's own count of
  each request, so dense content (code, random strings) does not slip past the budget.

Manual `/compact` still works,
but it summarizes the raw history and resets the projection; `/clm-compact` asks the model
to do the compaction by editing its mirror, with a fixed prompt you can replace.

## Compute accounting

The cost of a run is computed after it from the session file by
[`docs/examples/clm_stats.py`](examples/clm_stats.py): decoded tokens for any model, and for
open models the cost measure of [Context Language Models](https://arxiv.org/abs/2609.37725),
FLOPs with reused prefixes. With `"stats": "on"` (or `PI_CLM_STATS=on`), pi-clm also records
per reply the prefix its request reused from earlier requests, which needs the payload as sent
and so is measured live; without it the prefix can be rebuilt afterwards. Off by default; bookkeeping
only, nothing is sent to the model or shown in the panel. See
[configuration.md](configuration.md#accounting-records).

## The panel

`/clm` opens the panel; `/clm overview|input|edits|settings` opens a page directly
(outside the TUI it prints the page). `1–4` or `Tab` switch pages, `q` closes.

- **overview** — context size per request, the budget as a dashed line, and the points
  where an edit was accepted. It opens on the latest request; `← →` step through
  compaction points (the chart pans to keep the selection centred) and back to now; `z`
  cycles the x axis between **all** (the whole history fitted into the width, the default;
  peak per bucket), **detail** (one column per request, panning) and **turns** (one column
  per user turn); `Enter` opens a compaction point in **edits** (or, at now, the current
  input).
- **input** — how much of the raw transcript the model currently sees, and the effective
  message list.
- **edits** — per revision, every message before and after. `Enter` expands a message into
  a side-by-side diff (changed words highlighted; one column below 60 columns), `a`
  expands all, `↑ ↓` scroll through a long diff, `← →` switch revisions.
- **settings** — sizes, how compaction runs and files above the settings list; `↑ ↓` select and
  `Enter` changes a setting (cycles its choices, or asks for a value). Changes apply at
  once and are saved in the session; see [configuration.md](configuration.md).

## Safety

The mirror holds conversation data (`0700`/`0600`, under `<agent dir>/pi-clm/mirrors/`,
deterministic per session with `os.tmpdir()` fallback if read-only, and removed at
shutdown). In CLM mode, extension-managed continuity headers freeze at the active edit or
compaction boundary so creating or resolving annotations mid-conversation does not bust
prompt caches; off-context pins created by entry ID deliver their exact source in the tool
result (exempt from observation capping) and any pin whose source is later removed
out-of-band is restored via a trailing notice. Model-editable memory is a prompt-injection
surface: injected text can induce
the model to rewrite its own constraints. pi-clm keeps the real system prompt out of the
mirror and lowers authored roles to plain text, but it cannot stop a model from dropping
context it should have kept. Remote tool backends cannot see the local mirror.

## Further reading

[architecture.md](architecture.md) describes the system as implemented: the request
lifecycle, the mirror format, validation, persistence and branches, the budget, the
compaction, settings, the panel, and the design notes and known limitations.
