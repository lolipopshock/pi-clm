# Configuration

Everything is optional; with no configuration, the budget is the model's context window
and the overflow guard, calibration and reminders are on.

Environment variables set the defaults for every session. The **settings** page of the
panel (`/clm settings`) and `/clm config` change them for the current session; those
changes are saved in the session, so they survive resume, `/reload` and `/tree`, and
`/clm config reset` drops them.

## Settings

`/clm config <setting> <value>` changes one setting; `/clm config <setting>` shows it.
Values keep their case (paths), names do not.

| setting          | what it controls                                                                                                  | `/clm config` values                         | default      |
|------------------|-------------------------------------------------------------------------------------------------------------------|----------------------------------------------|--------------|
| `budget`         | token budget the reminders and the overflow guard measure against                                                 | `200k`, `1.5m`, `200000`, or `window`         | model window |
| `reserve`        | generation headroom kept below the budget; the last reminder fires at budget − reserve                            | `2048`, `2k`                                  | `2048`       |
| `reminders`      | budget fractions at which a `[CLM BUDGET]` note is added to the model's context                                   | `50/75/90%`, `75/90%`, `90%`, `off`           | `50/75/90%`  |
| `guard`          | overflow guard: above budget − reserve, withhold the oldest tool results                                          | `on`, `off`                                   | `on`         |
| `compaction`     | Pi's automatic compaction: `auto` pauses it while the guard enforces the budget, `off` always, `on` leaves Pi alone | `auto`, `off`, `on`                          | `auto`       |
| `cap`            | max characters kept per tool result (head + tail)                                                                 | `10k`, `10000`, `10k:0.5` (head fraction), `off` | off       |
| `steering`       | markdown file with your context-management strategy, appended to the system prompt                                | `house` (the bundled `steering/house-brief.md`), a path, `none` | off |
| `one-tool`       | paper-harness parity: block every tool call after the first in a turn                                             | `on`, `off`                                   | off          |
| `trailer`        | paper-harness parity: append `[context: ~N of B tokens]` to every tool result                                     | `on`, `off`                                   | off          |
| `compact-prompt` | markdown template `/clm-compact` sends instead of the built-in prompt                                             | a path, `default`                             | built in     |

## Environment variables

These are read once, when the extension loads, and use plainer syntax than
`/clm config`: whole numbers, no `k`/`m` suffixes, and paths rather than names.
A value the parser does not accept stops the extension from loading, with a message
saying which variable is wrong.

| variable                    | accepted values                                                                  | sets            |
|-----------------------------|----------------------------------------------------------------------------------|-----------------|
| `PI_CLM_BUDGET`             | a number of tokens, e.g. `200000` (unset = the model window)                     | `budget`        |
| `PI_CLM_RESERVE`            | a number of tokens, e.g. `2048`                                                  | `reserve`       |
| `PI_CLM_REMIND_AT`          | fractions separated by commas, e.g. `0.5,0.75,0.9`; `off` or `none` for no reminders | `reminders` |
| `PI_CLM_OVERFLOW`           | `withhold` or `off`                                                              | `guard`         |
| `PI_CLM_NATIVE_COMPACTION`  | `auto`, `off` or `on`                                                            | `compaction`    |
| `PI_CLM_OBSERVATION_CAP`    | a number of characters, e.g. `10000`, or `10000:0.5` with the head fraction; `off` or `0` | `cap`  |
| `PI_CLM_STEERING`           | a path to a markdown file (for the bundled brief, its path: `<package>/steering/house-brief.md`); `none` or `off` | `steering` |
| `PI_CLM_ONE_TOOL_PER_TURN`  | `1`, `true`, `on` or `yes`; anything else is off                                 | `one-tool`      |
| `PI_CLM_SIZE_TRAILER`       | `1`, `true`, `on` or `yes`; anything else is off                                 | `trailer`       |
| `PI_CLM_COMPACT_PROMPT`     | a path to a markdown template; `default`, `none` or `off` for the built-in prompt | `compact-prompt` |
| `PI_CLM_ESTIMATE_FACTOR`    | a number from 1 to 4: the prior for the size calibration (dense data: `2`)        | —               |
| `PI_CLM_STATS`              | `1`, `true`, `on` or `yes`: record [accounting entries](#accounting-records); anything else is off | —   |

## Notes

- **Budget.** The overflow guard acts above `min(budget − reserve, window − 4096 − reserve)`:
  Pi itself clamps the reply length once a request nears the window, so the guard keeps a
  request short of that point even when the budget is larger.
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

With `PI_CLM_STATS=on`, pi-clm records what a run cost in the session file, for computing
prefix-reuse FLOPs and a per-trajectory stats file after the run
([`docs/examples/clm_stats.py`](examples/clm_stats.py)). It is off by default; when off, no
accounting hook is registered and nothing is recorded. It is bookkeeping only: nothing the
model sees changes, and nothing is shown in `/clm` or the panel.

When on, one small `pi-clm-stats` custom entry is appended per provider request, per Pi
native compaction and per end of run, as it happens, so a run that is killed part-way keeps
what it recorded. An entry holds only what cannot be rebuilt from the session file afterwards;
no FLOPs, constants or running totals. With `--mode json` each entry is also printed as an
`entry_appended` event.

| `kind` | when | fields |
|--------|------|--------|
| `request` | a response that reported a prompt size | `sentAt` (ISO, when the payload went to the provider), `latencyMs` (to the end of the response), `model`, `promptTokens` (input + cache read + cache write), `outputTokens`, `cachedTokens` (the server's `cacheRead`; `null` when not reported), `reusedTokens` (prefix match, below), `reusedUnits`, `prefixOf`, `newUnits` (for rebuilding the prefix trie on resume) |
| `no-usage` | a response without a prompt size (provider error, context-length error, abort) | `sentAt`, `latencyMs`, `model` |
| `compaction` | Pi's native compaction (its summarization call does not pass through the request hooks) | `reason`, `model`, `promptTokens`, `outputTokens`, `cachedTokens` from the usage Pi reports for it (`promptTokens: 0` when it reports none) |
| `end` | `agent_end`, and `session_shutdown` on a branch with entries | `reason`, `model` (`provider/id`), `budget` (the CLM budget in force), `contextWindow`, `peakPromptTokens` |

`request`, `no-usage` and `end` entries also carry `reminders` (tier labels of the reminders
sent since the previous entry) and `guardWithheld` (context passes on which the overflow guard
withheld tool results) when there were any. Every entry has `v: 1`.

Example (`newUnits` shortened):

```json
{"v":1,"kind":"request","sentAt":"2026-12-01T02:14:58.040Z","latencyMs":13519,"model":"qwen36-27b","promptTokens":14236,"outputTokens":283,"cachedTokens":2352,"reusedTokens":3030,"reusedUnits":3,"prefixOf":1,"newUnits":[["4217a8ec65bd6833842ee6f4",216],["99259a73f7354d64125c2940",4862]],"reminders":["75%"]}
```

**Prefix match.** The session file does not store the payload actually sent, so the one
number computed live is the reused prefix: each payload is split into prompt units (the tool
definitions and system fields outside the messages, then one unit per message, each keyed by a
hash of its JSON), and the longest run of leading units that also led an earlier request of the
session counts as reused. Token weights come from the provider's counts: a unit's weight is
fixed where it first appears on a prompt path (the new units of a request share its newly
prefilled tokens in proportion to their serialized length), so an append-only turn reuses
exactly the previous prompt. The trie is rebuilt from the entries on resume and `/tree`
(also from the `pi-clm-flops` entries written by earlier versions).

## Prefix-reuse FLOPs

[`docs/examples/clm_stats.py`](examples/clm_stats.py) computes the cost of a run as
prefix-reuse FLOPs, the cost measure of
[Context Language Models](https://arxiv.org/abs/2609.37725) (appendix "Prefix-Reuse FLOPs
Computation"; reference implementation in the
[research codebase](https://github.com/facebookresearch/context-language-models/blob/main/clm/clm_harness/flops_metrics/kv_cache_flops.py)).
At request *t* the prompt has *P* tokens and the model generates *G* (the provider's counts);
*R* prompt tokens come from a reused prefix and *U = P − R* are prefilled. The request costs

```text
F = C_token · (U + G) + C_attn · ((P² − R²)/2 + G·P + G²/2)
```

and the run costs the sum. *R* is taken from two sources, and both are computed for every
request:

- **server cached tokens** — the provider's count of prompt tokens served from its prefix
  cache (`prompt_tokens_details.cached_tokens` on OpenAI-compatible servers, e.g. vLLM with
  `--enable-prompt-tokens-details`; Pi's `cacheRead`).
- **prefix match** — `reusedTokens` above. This mirrors the research code's fallback (prefix
  matching over the reconstructed context) at message granularity. It does not depend on what
  the server kept in its cache, and it is always available.

The headline follows the research code's priority: server cached tokens when every request
reported them, otherwise the prefix match (`--source server|prefix` forces one). Pi's
OpenAI-compatible providers report a missing cache count as 0, so `auto` uses the server count
only once some request reported a positive value. The server's count can be higher than the
prefix match (on vLLM the previous reply's decoded tokens stay cached, which the prefix match
counts as prefilled; other sessions on the same server can share a prefix) or lower (cache
block granularity, coarse for hybrid-attention models; eviction).

**Constants.** `C_token` is two FLOPs per non-embedding parameter; `C_attn` is
4 × full-attention layers × query heads × head dimension. With `--flops-model auto` (the
default) a Qwen3.5-or-later model id that names a preset size picks it (`qwen3.6-27b`,
`Qwen/Qwen3.8-27B` → `27b`); `--flops-model 27b|9b` forces a preset and `--per-token` with
`--per-pair` give explicit constants. Any other model gets token counts but no FLOPs.

| preset | `C_token` | `C_attn` | models |
|--------|-----------|----------|--------|
| `27b`  | 2 × 24.3532e9 | 4 × 16 × 6144 | Qwen3.5/3.6-27B and later 27B models of that architecture |
| `9b`   | 2 × 6.9196e9  | 4 × 8 × 4096  | Qwen3.5-9B |

**Pi's native compaction.** Its summarization call counts as one more model call: reused
prefix 0 for the prefix match (a summarization prompt is a different prompt) and the cached
tokens Pi reports for it for the server source (0 when absent). The `summaries` fields of the
stats file give that part separately. Pi reports the two calls of a split-turn summary as one
usage, which makes the attention term an upper bound for those. A compaction without reported
usage is counted in `summaries.withoutUsage` and adds nothing.

## Trajectory stats file

```bash
python docs/examples/clm_stats.py <session>.jsonl              # writes <session>.clm-stats.json next to it
python docs/examples/clm_stats.py --out-dir stats/ sessions/*.jsonl
python docs/examples/clm_stats.py -o - <session>.jsonl         # print
```

One small JSON document per session with the cost of the run, computed from the active branch
of the session file (Python standard library only). Options: `--flops-model`, `--per-token`,
`--per-pair`, `--source` (above), `--no-steps` (omit the per-step columns), and `--budget` /
`--context-window` for sessions that did not record them. It exits with status 1 for a session
without accounting entries.

**Fields.** Names are camelCase; FLOPs are plain numbers; `null` means unknown or not
applicable, never zero.

| field | meaning |
|-------|---------|
| `schemaVersion` | `1` |
| `final` | `true` after an `end` entry, until the next request |
| `endReason` | `"agent_end"` when the agent run ended (kept when the session then closes); `"session_shutdown"` when the session closed on a run that had not ended; `null` while a run was in progress (a killed process) |
| `agentRuns` | completed agent runs (`agent_end`) on the branch |
| `sessionId`, `sessionFile` | Pi's session id (session header) and the session file read |
| `model` | `provider/id` of the model at the last `end` entry (else the last model change) |
| `startedAt` | when the first request was sent (ISO) |
| `updatedAt` | time of the last accounting entry (ISO) |
| `wallSeconds` | `updatedAt − startedAt` in seconds |
| `cost.flops` | headline prefix-reuse FLOPs |
| `cost.flopsSource` | `"server-cached-tokens"` or `"prefix-match"` (see `--source`) |
| `cost.flopsPrefixMatch` | total FLOPs with the prefix match |
| `cost.flopsServerCached` | total FLOPs with the server's cached tokens; `null` once a request reported no count |
| `cost.decodedTokens` | total tokens the model generated over all model calls (provider output counts, reasoning included, compaction summaries included); system and user input and tool results are not counted. Available for any model, no constants needed (equals `tokens.outputSum`) |
| `cost.constants` | the FLOP constants used (`perToken`, `perAttentionPair`, `source`), or `null` |
| `tokens.requests` | agent requests counted (responses with a prompt count) |
| `tokens.modelCalls` | `requests` plus counted compaction summaries (= the number of steps) |
| `tokens.failedRequests` | assistant responses without a prompt count (`no-usage` entries); not in any other total |
| `tokens.promptSum`, `tokens.outputSum` | provider-reported prompt and output tokens over all model calls |
| `tokens.totalSum` | `promptSum + outputSum` |
| `tokens.reusedSum`, `tokens.prefilledSum` | reused and newly prefilled prompt tokens for the headline source (`prefilledSum = promptSum − reusedSum`) |
| `tokens.prefixReusedSum` | reused prompt tokens by the prefix match |
| `tokens.serverCachedSum` | prompt tokens the server reported as cached; `null` once a request reported no count |
| `context.budget` | the CLM budget in force (configured or the model window); `null` outside CLM mode |
| `context.contextWindow` | the model's context window, when Pi knows it |
| `context.peakPromptTokens` | the largest provider-reported prompt of one agent request (summaries excluded) |
| `context.peakAtRequest` | its 1-based position among the model calls (index into `steps` + 1) |
| `context.peakTotalTokens` | the largest prompt + output of one agent request |
| `context.lastPromptTokens` | the prompt of the latest agent request |
| `summaries.count`, `.promptTokens`, `.outputTokens` | Pi's native compaction summaries that were counted |
| `summaries.flopsPrefixMatch`, `.flopsServerCached` | their FLOPs per source |
| `summaries.withoutUsage` | compactions whose usage Pi did not report (not counted anywhere) |
| `contextManagement.editsApplied` | model edits of the mirror that were accepted (from the `live-context-state` entries) |
| `contextManagement.editsRejected` | model edits that were rejected |
| `contextManagement.resets` | projection resets (`/clm reset`, a stale projection discarded, a native compaction) |
| `contextManagement.estimatedTokensRemovedByEdits` | sum of `before − after` of accepted edits, in pi-clm's uncalibrated estimate of about four characters per token, so an estimate (negative when edits grew the context) |
| `contextManagement.guardWithheldRequests` | context passes on which the overflow guard withheld tool results |
| `contextManagement.reminders` | reminders sent, by tier label (`"50%"`, `"75%"`, `"90%"`, `"budget-reserve"`) |
| `steps` | per model call, in order, as columns of equal length (omitted with `--no-steps`) |
| `steps.kind` | `"request"` or `"summary"` (a native compaction) |
| `steps.promptTokens`, `steps.outputTokens` | provider counts |
| `steps.prefixReusedTokens` | reused prompt tokens by the prefix match (0 for a summary) |
| `steps.serverCachedTokens` | cached tokens reported by the server, or `null` |
| `steps.flopsPrefixMatch`, `steps.flopsServerCached` | FLOPs of that call per source, or `null` without constants or a cache count |
| `steps.latencyMs` | from handing the request to the provider to the end of its response; `null` for summaries |

**Invariants.** `tokens.promptSum` and `tokens.outputSum` equal the sums of
`steps.promptTokens` and `steps.outputTokens`; `tokens.prefixReusedSum` equals the sum of
`steps.prefixReusedTokens`; when `cost.flopsPrefixMatch`, `cost.flopsServerCached` or
`tokens.serverCachedSum` is not `null` it equals the sum of the non-null values of its column;
`steps.kind` has `tokens.modelCalls` entries, `tokens.requests` of them `"request"` and
`summaries.count` of them `"summary"`.

**Sessions from earlier versions** (`pi-clm-flops` entries) are read too. Those sessions
do not record a session close, the time of the last write, the budget or the context window:
the script assumes the session was closed after its last entry, uses that entry's time for
`updatedAt`, and takes `--budget` / `--context-window`.
