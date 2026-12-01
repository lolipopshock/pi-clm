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
| `PI_CLM_FLOPS_MODEL`        | `auto` (default), `27b`, `9b`, or `off` (no accounting)                          | —               |
| `PI_CLM_FLOPS_PER_TOKEN`    | FLOPs per processed token, e.g. `48.7064e9`; with `PI_CLM_FLOPS_PER_PAIR`, overrides the preset | — |
| `PI_CLM_FLOPS_PER_PAIR`     | FLOPs per attention query–key pair, e.g. `393216`; set together with the above    | —               |
| `PI_CLM_FLOPS_SOURCE`       | `auto` (default: server cached tokens when reported, else prefix match), `server` or `prefix` | — |
| `PI_CLM_STATS`              | `on` (default) or `off`: the [trajectory stats file](#trajectory-stats-file)     | —               |
| `PI_CLM_STATS_FILE`         | a path: write the trajectory stats file there instead of next to the session file | —              |
| `PI_CLM_STATS_STEPS`        | `on` (default) or `off`: include the per-step columns in the stats file          | —               |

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

## Prefix-reuse FLOPs

Every request's compute is recorded as prefix-reuse FLOPs, the cost measure of
[Context Language Models](https://arxiv.org/abs/2609.37725) (appendix "Prefix-Reuse FLOPs
Computation"; reference implementation in the
[research codebase](https://github.com/facebookresearch/context-language-models/blob/main/clm/clm_harness/flops_metrics/kv_cache_flops.py)).
At request *t* the prompt has *P* tokens and the model generates *G* (the provider's counts);
*R* prompt tokens come from a reused prefix and *U = P − R* are prefilled. The request costs

```text
F = C_token · (U + G) + C_attn · ((P² − R²)/2 + G·P + G²/2)
```

and the run costs the sum. *R* is taken from two sources, and both are recorded for every
request:

- **server cached tokens** — the provider's count of prompt tokens served from its prefix
  cache (`prompt_tokens_details.cached_tokens` on OpenAI-compatible servers, e.g. vLLM with
  `--enable-prompt-tokens-details`; Pi's `cacheRead`).
- **prefix match** — the longest run of leading prompt units (the tool definitions and system
  fields, then each message) that also led an earlier request of the session. This mirrors
  the research code's fallback (prefix matching over the reconstructed context) at message
  granularity, with token weights from the provider's counts: a message's weight is fixed
  where it first appears on a prompt path (the new messages of a request share its *U* in
  proportion to their serialized length), so an append-only turn reuses exactly the previous
  prompt. It does not depend on what the server kept in its cache, and it is always available.

The headline follows the research code's priority: server cached tokens when every request so
far reported them, otherwise the prefix match. Pi's OpenAI-compatible providers report a
missing cache count as 0, so `auto` uses the server count only once some request reported a
positive value. The server's count can be higher than the prefix match (on vLLM the previous reply's
decoded tokens stay cached, which the prefix match counts as prefilled; other sessions on the
same server can share a prefix) or lower (cache block granularity, coarse for hybrid-attention
models; eviction).

**Constants.** `C_token` is two FLOPs per non-embedding parameter; `C_attn` is
4 × full-attention layers × query heads × head dimension. With `PI_CLM_FLOPS_MODEL=auto`
(the default) a Qwen3.5-or-later model id that names a preset size picks it
(`qwen3.6-27b`, `Qwen/Qwen3.8-27B` → `27b`); any other model gets token counts but no FLOPs
until a preset or explicit constants are set.

| preset | `C_token` | `C_attn` | models |
|--------|-----------|----------|--------|
| `27b`  | 2 × 24.3532e9 | 4 × 16 × 6144 | Qwen3.5/3.6-27B and later 27B models of that architecture |
| `9b`   | 2 × 6.9196e9  | 4 × 8 × 4096  | Qwen3.5-9B |

**Where it is recorded.**

- `pi-clm-flops` session entry per request: `promptTokens`, `outputTokens`, `prefixMatch`
  (`reusedTokens`, `newTokens`, `flops`), `serverCached` (`cachedTokens`, `newTokens`,
  `flops`; null without a count), the headline `source` and `flops`, `constants`, and
  `cumulative` totals for the branch so far (both sources; the server totals become null
  once a request had no count). With `--mode json` each entry is also printed as an
  `entry_appended` event.
- `pi-clm-flops-summary` session entry at the end of every agent run: headline `source` and
  `flops` and the branch totals, including `compaction` (see below).
- `/clm status` (one extra line once a request is counted) and the **overview** page.

**Pi's native compaction.** When Pi compacts the conversation itself (its threshold or
overflow compaction, or `/compact`), it summarizes the history with a separate model call that
does not pass through the request hooks. pi-clm counts that call from the usage Pi records on
the compaction (`session_compact`): it is written as a `pi-clm-flops` entry with
`kind: "compaction"` and included in the totals and the headline from that point on. Its
reused prefix is 0 for the prefix match (a summarization prompt is a different prompt) and the
cached tokens Pi reports for it for the server source (0 when absent). `totals.compaction`
gives the summarization part separately (count, prompt and output tokens, FLOPs per source), so
agent requests and summarization can be told apart. Pi reports the two calls of a split-turn
summary as one usage, which makes the attention term an upper bound for those. A compaction
whose usage is not reported is counted in `compaction.withoutUsage` and adds nothing.
`/clm status` says how many summaries the totals include.

Responses without a prompt count (failed or aborted requests) are not counted; the summary's
`unmeasuredResponses` counts them and continues from the last summary on resume. Totals and
reuse history are rebuilt from the entries on resume and `/tree`. The mirror never contains
any of this.

## Trajectory stats file

One small JSON document per session with the cost of the run, for tools that need it
without reading the session file. It is built on the prefix-reuse FLOPs accounting above
and contains no model-visible text; nothing sent to the model changes when it is on.

**Location.** By default the session file with its extension replaced:
`…/sessions/<dir>/<timestamp>_<id>.jsonl` → `…/<timestamp>_<id>.clm-stats.json`. Pi lists
sessions by the `.jsonl` suffix only, so the file is never taken for a session. With
`PI_CLM_STATS_FILE=<path>` it is written to that exact path instead (parent directories are
created); several sessions in one process then share, and overwrite, that file. Nothing is
written when the session has no file (`--no-session`) and no path is set, when
`PI_CLM_STATS=off`, or when `PI_CLM_FLOPS_MODEL=off`. With an unknown model (token counts
but no FLOP constants) the file is written and its FLOPs fields are `null`.

**When.** After every assistant response (measured or not), after every native compaction
pi-clm counts, at `agent_end` and at `session_shutdown`, and when the first request of a new
run starts after a `final` state. Nothing is written before the first response. Each write
goes to a temporary file in the same directory that is then renamed over the old one, so a
reader sees either the previous or the new document. A failed write is reported once per
session as a warning and never stops the run.

**Fields.** Names are camelCase; FLOPs are plain numbers; `null` means unknown or not
applicable, never zero.

| field | meaning |
|-------|---------|
| `schemaVersion` | `1` |
| `final` | `true` after `agent_end` or `session_shutdown`, until the next request starts |
| `endReason` | `"agent_end"` when the agent run ended (kept when the session then closes); `"session_shutdown"` when the session closed on a run that had not ended; `null` while a run is in progress or after the process was killed |
| `agentRuns` | completed agent runs (`agent_end`) in this session |
| `sessionId`, `sessionFile` | Pi's session id and session file path (`null` without one) |
| `model` | `provider/id` of the current model, or the id alone |
| `startedAt` | when the first request was sent (ISO) |
| `updatedAt` | when this document was written (ISO) |
| `wallSeconds` | `updatedAt − startedAt` in seconds |
| `cost.flops` | headline prefix-reuse FLOPs: the same number as the `flops` of the `pi-clm-flops-summary` entry |
| `cost.flopsSource` | `"server-cached-tokens"` or `"prefix-match"` (see `PI_CLM_FLOPS_SOURCE`) |
| `cost.flopsPrefixMatch` | total FLOPs with the prefix match |
| `cost.flopsServerCached` | total FLOPs with the server's cached tokens; `null` once a request reported no count |
| `cost.constants` | the FLOP constants used (`perToken`, `perAttentionPair`, `source`), or `null` |
| `tokens.requests` | agent requests counted (responses with a prompt count) |
| `tokens.modelCalls` | `requests` plus counted compaction summaries (= the number of steps) |
| `tokens.failedRequests` | assistant responses without a prompt count (provider error, context-length error, abort); not in any other total |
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
| `summaries.count`, `.promptTokens`, `.outputTokens` | Pi's native compaction summaries that were counted (`totals.compaction`) |
| `summaries.flopsPrefixMatch`, `.flopsServerCached` | their FLOPs per source |
| `summaries.withoutUsage` | compactions whose usage Pi did not report (not counted anywhere) |
| `contextManagement.editsApplied` | model edits of the mirror that were accepted |
| `contextManagement.editsRejected` | model edits that were rejected |
| `contextManagement.resets` | projection resets (`/clm reset`, a stale projection discarded, a native compaction) |
| `contextManagement.estimatedTokensRemovedByEdits` | sum of `before − after` of accepted edits, in pi-clm's uncalibrated estimate of about four characters per token, so an estimate (negative when edits grew the context) |
| `contextManagement.guardWithheldRequests` | requests on which the overflow guard withheld tool results |
| `contextManagement.reminders` | reminders sent, by tier label (`"50%"`, `"75%"`, `"90%"`, `"budget-reserve"`) |
| `steps` | per model call, in order, as columns of equal length (omitted with `PI_CLM_STATS_STEPS=off`) |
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

**Resume and `/tree`.** The document is rebuilt from the active branch, like the FLOPs
totals: the steps, totals and peaks from the `pi-clm-flops` entries; edits, rejections and
resets from the `live-context-state` entries. Latency, the send time, reminders and guard
withholdings are stored on each request's `pi-clm-flops` entry (field `stats`); entries
written before this field existed give `latencyMs: null` and contribute no reminders or
guard counts. Reminders and withholdings that happened before a request that failed are
carried to the next counted request; if the session ends first they are in the live file
but not rebuilt on resume. `agentRuns` is rebuilt from the number of `pi-clm-flops-summary`
entries, which misses runs that counted nothing. `failedRequests` continues from the last
`pi-clm-flops-summary` entry, so failures after the last completed run are lost on resume.
`startedAt` is the send time of the first counted request (its response time for older
entries) and `wallSeconds` includes any time the session was closed.
