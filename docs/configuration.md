# Configuration

Everything is optional; with no configuration, the budget is the model's context window
and calibration and reminders are on.

A settings file and environment variables set the defaults for every session. The
**settings** page of the panel (`/clm settings`) and `/clm config` change them for the
current session; those changes are saved in the session, so they survive resume, `/reload`
and `/tree`, and `/clm config reset` drops them.

From lowest to highest: built-in default, settings file, environment variable, session
change.

## Settings

`/clm config <setting> <value>` changes one setting; `/clm config <setting>` shows it.
Values keep their case (paths), names do not.

| setting          | what it controls                                                                                                  | `/clm config` values                         | default      |
|------------------|-------------------------------------------------------------------------------------------------------------------|----------------------------------------------|--------------|
| `budget`         | token budget the reminders measure against; either a number or a percentage of the model's context window                                            | `200k`, `1.5m`, `200000`, `80%`, or `window` | model window |
| `reserve`        | generation headroom kept below the budget; the last reminder fires at budget − reserve                            | `2048`, `2k`                                  | `2048`       |
| `reminders`      | budget fractions at which a `[CLM BUDGET]` note is added to the model's context                                   | `50/75/90%`, `75/90%`, `90%`, `off`           | `50/75/90%`  |
| `compaction`     | Pi's automatic compaction: `auto` has the model compact first at Pi's threshold, Pi's as fallback; `off` cancels it; `on` leaves Pi alone | `auto`, `off`, `on`                          | `auto`       |
| `cap`            | max characters kept per tool result (head + tail)                                                                 | `10k`, `10000`, `10k:0.5` (head fraction), `off` | off       |
| `steering`       | markdown file with your context-management strategy, appended to the system prompt                                | `house` (the bundled `steering/house-brief.md`), a path, `none` | off |
| `one-tool`       | paper-harness parity: block every tool call after the first in a turn                                             | `on`, `off`                                   | off          |
| `trailer`        | paper-harness parity: append `[context: ~N of B tokens]` to every tool result                                     | `on`, `off`                                   | off          |
| `compact-prompt` | markdown template `/clm-compact` sends instead of the built-in prompt                                             | a path, `default`                             | built in     |

## Settings file

`~/.pi/agent/pi-clm/settings.json` (under `PI_CODING_AGENT_DIR` when that is set) holds
defaults for every session. It is optional and edited by hand; pi-clm never writes it.
Its names and values are those of `/clm config` in the table above:

```json
{
  "budget": "200k",
  "reminders": "75/90%",
  "cap": "10k:0.5",
  "steering": "house"
}
```

- A value is a string as typed after `/clm config <setting>`; a plain number or `true` /
  `false` also works where it reads the same (`200000`, `true`).
- In `steering` and `compact-prompt`, `~` is the home directory and a relative path starts
  at the settings file's directory.
- `"stats": "on"` turns on the [accounting records](#accounting-records) (the reused
  prefix per reply). It is set only here or with `PI_CLM_STATS`, not with `/clm config`: a
  record has to cover the whole session. `/clm settings` shows it read-only.
- The file is read once, when the extension loads: an edit applies on the next `/reload`.
  A setting changed in a session keeps its session value until `/clm config reset`.
- A mistake in the file never stops Pi from starting. An unknown setting or a value the
  setting does not accept is skipped and the rest applies; a file that is not valid JSON is
  ignored as a whole. Either way a warning naming the file and the setting is shown when
  the session starts and in `/clm status` until the file is fixed.

## Environment variables

An environment variable that is set overrides the settings file's value for the same
setting. These are read once, when the extension loads, and use plainer syntax than
`/clm config`: whole numbers, no `k`/`m` suffixes, and paths rather than names.
A value the parser does not accept stops the extension from loading, with a message
saying which variable is wrong.

| variable                    | accepted values                                                                  | sets            |
|-----------------------------|----------------------------------------------------------------------------------|-----------------|
| `PI_CLM_BUDGET`             | a number of tokens, e.g. `200000`, or a percentage of the model window, e.g. `80%` (unset = the model window)                             | `budget`        |
| `PI_CLM_RESERVE`            | a number of tokens, e.g. `2048`                                                  | `reserve`       |
| `PI_CLM_REMIND_AT`          | fractions separated by commas, e.g. `0.5,0.75,0.9`; `off` or `none` for no reminders | `reminders` |
| `PI_CLM_NATIVE_COMPACTION`  | `auto`, `off` or `on`                                                            | `compaction`    |
| `PI_CLM_OBSERVATION_CAP`    | a number of characters, e.g. `10000`, or `10000:0.5` with the head fraction; `off` or `0` | `cap`  |
| `PI_CLM_STEERING`           | a path to a markdown file (for the bundled brief, its path: `<package>/steering/house-brief.md`); `none` or `off` | `steering` |
| `PI_CLM_ONE_TOOL_PER_TURN`  | `1`, `true`, `on` or `yes`; anything else is off                                 | `one-tool`      |
| `PI_CLM_SIZE_TRAILER`       | `1`, `true`, `on` or `yes`; anything else is off                                 | `trailer`       |
| `PI_CLM_COMPACT_PROMPT`     | a path to a markdown template; `default`, `none` or `off` for the built-in prompt | `compact-prompt` |
| `PI_CLM_ESTIMATE_FACTOR`    | a number from 1 to 4: the prior for the size calibration (dense data: `2`)        | —               |
| `PI_CLM_STATS`              | `1`, `true`, `on` or `yes`: record the [reused prefix](#accounting-records) per reply; anything else is off | `stats` (file only) |

## Notes

- **Budget.** A percentage like `80%` means 80% of the model's context window, so the
  same configuration adapts to whatever model is running: the budget is
  `floor(window × percent / 100)`. It needs a known window; without one there is no fixed
  budget (same as `window`). A percentage and a token count are mutually exclusive —
  setting one clears the other. The budget only drives the reminders: when the context
  nears the model's window, Pi's compaction threshold decides, and the model is asked to
  compact first. On a small window with large tool results, raise Pi's
  `compaction.reserveTokens` so one more request still fits when it fires. In a replay of
  benchmark runs on a 64k window (about 11k tokens added per turn, up to 28k), Pi's default
  16k reserve left under 8k of room in about a third of the firings; with 24k or more, every
  firing left at least 10k. Something like a third of the window is a reasonable start.
- **Calibration.** Sizes are estimated at four characters per token, then corrected with
  the provider's own count of each request. Dense content (code, random strings) can be
  twice as many tokens as the estimate; for a run that starts with such data,
  `PI_CLM_ESTIMATE_FACTOR=2` avoids one oversized first request.
- **Steering.** The harness text stays protocol-only; a steering document is the one place
  for strategy. `/clm settings` shows the document's name and SHA-256 prefix, so an
  experiment can record which brief was used.
- **Compact prompt.** A template may use `{{mirror}}`, `{{current}}`, `{{budget}}` and
  `{{instructions}}`; unknown placeholders stay as written, and text typed after
  `/clm-compact` is always included.
- **Parity switches** exist to compare with the paper's harness, which allows one tool call
  per turn and shows the context size in every observation. Leave them off for normal use.

## Accounting records

With `"stats": "on"` in the [settings file](#settings-file) or `PI_CLM_STATS=on`, pi-clm
records per model reply the prompt prefix its request reused from earlier requests of the
session, and the request's latency. The prefix is the one input of a run's cost that needs the payload as sent, which the
session file does not store; everything else (token counts, the server's cached tokens, Pi's
compactions, how the run ended) Pi keeps there already. The cost of a run is computed after it
from the session file ([`docs/examples/clm_stats.py`](examples/clm_stats.py)); for a session
recorded without this option, the prefix can be rebuilt afterwards
([`docs/examples/clm_replay.ts`](examples/clm_replay.ts)), exactly for short clean runs and as
an estimate for sessions that were resumed or lost entries.

It is off by default; when off, no hook is registered and nothing is recorded. It is
bookkeeping only: nothing the model sees changes. The settings page (`/clm settings`) shows
whether it is on, read-only: a record has to cover the whole session, so it is set at startup.

When on, one small `pi-clm-stats` custom entry is appended after each model reply, so a run
that is killed part-way keeps what it recorded. Every entry has `v: 2` (the schema version) and
`replyAt`, the reply's own `timestamp`, which ties it to its assistant message. `latencyMs` runs
from handing the payload to the provider to the end of the reply.

| `kind` | when | fields |
|--------|------|--------|
| `request` | a reply that reported a prompt size | `latencyMs`, `reusedTokens` (prefix match, below), `reusedUnits`, `prefixOf` (the earlier request it extends, numbered among the requests that got a prompt count), `newUnits` (for rebuilding the prefix trie on resume) |
| `no-usage` | a reply without a prompt size (provider error, context-length error, abort) | `latencyMs` |

Example (`newUnits` shortened):

```json
{"v":2,"kind":"request","replyAt":1796090098040,"latencyMs":13519,"reusedTokens":3030,"reusedUnits":3,"prefixOf":1,"newUnits":[["4217a8ec65bd6833842ee6f4",216],["99259a73f7354d64125c2940",4862]]}
```

Version 1 entries (written by earlier development builds; they also copied the usage and
recorded compactions and run ends) are still read on resume and by `clm_stats.py`.

**Prefix match.** Each payload is split into prompt units (the tool definitions and system
fields outside the messages, then one unit per message, each keyed by a hash of its JSON), and
the longest run of leading units that also led an earlier request of the session counts as
reused. Token weights come from the provider's counts: a unit's weight is fixed where it first
appears on a prompt path (the new units of a request share its newly prefilled tokens in
proportion to their serialized length), so an append-only turn reuses exactly the previous
prompt. The provider is never asked: this works the same for any provider, open or closed. The
trie is rebuilt from the entries on resume and `/tree`.

## Cost of a run

[`docs/examples/clm_stats.py`](examples/clm_stats.py) computes the cost of a run from the
session file after it ends, with these entries when they are there: decoded tokens, FLOPs and a
per-trajectory stats file. The method, the
constants and the file's fields are described next to the script in
[`docs/examples/clm-stats.md`](examples/clm-stats.md); using the cost for RL training is in
[`docs/examples/rl-training.md`](examples/rl-training.md).
