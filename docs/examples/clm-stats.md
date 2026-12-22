# Cost of a run: FLOPs, decoded tokens and the stats file

What [`clm_stats.py`](clm_stats.py) computes from a Pi session file after the run. Pi already
stores the provider's usage on every assistant message and the usage of its compaction's
summary call on the compaction entry; that is all decoded tokens and server-cached FLOPs need.
The prefix-match figure also needs each request as sent: pi-clm records it when
`"stats": "on"` is set ([accounting records](../configuration.md#accounting-records)), and
[`clm_replay.ts`](clm_replay.ts) rebuilds it for sessions recorded without it.

## Decoded tokens

`cost.decodedTokens` is the number of tokens the model generated over the run: the provider's
output counts (reasoning included) of every model call, Pi's compaction summaries included.
It needs no model constants, so it is available for any model, closed ones included.

## FLOPs

For open models with known constants, the script also computes FLOPs as defined in
[Context Language Models](https://arxiv.org/abs/2609.37725) (appendix "Prefix-Reuse FLOPs
Computation"; reference implementation in the
[research codebase](https://github.com/facebookresearch/context-language-models/blob/main/clm/clm_harness/flops_metrics/kv_cache_flops.py)).
At model call *t* the prompt has *P* tokens and the model generates *G* (the provider's
counts); *R* prompt tokens are served from a reused prefix and *U = P − R* are prefilled. The
call costs

```text
F = C_token · (U + G) + C_attn · ((P² − R²)/2 + G·P + G²/2)
```

and the run costs the sum. *R* is the server's count of prompt tokens served from its prefix
cache (`prompt_tokens_details.cached_tokens` on OpenAI-compatible servers, e.g. vLLM with
`--enable-prompt-tokens-details`; Pi's `cacheRead`). Pi's OpenAI-compatible providers report a
missing count as 0, which makes the FLOPs an upper bound; `cost.cachedPositiveCalls` says how
many calls reported a cache hit at all.

**Prefix-match FLOPs** (optional) take *R* from the research code's other source: the longest
prefix a request shares with an earlier request of the session. It needs the requests as sent:
the script takes it from pi-clm's records when the session has them, or from
[`clm_replay.ts`](clm_replay.ts)'s output passed with `--replay` (below), and adds
`cost.flopsPrefixMatch`. Unlike the server's count, it does not depend
on what else the server had cached, so it ranks the rollouts of a group fairly
([rl-training.md](rl-training.md)). A summary call reuses nothing by this measure.

**Constants.** `C_token` is two FLOPs per non-embedding parameter; `C_attn` is
4 × full-attention layers × query heads × head dimension. With `--flops-model auto` (the
default) a Qwen3.5-or-later model id that names a preset size picks it (`qwen3.6-27b`,
`Qwen/Qwen3.8-27B` → `27b`); `--flops-model 27b|9b` forces a preset and `--per-token` with
`--per-pair` give explicit constants. Any other model gets token counts but no FLOPs.

| preset | `C_token` | `C_attn` | models |
|--------|-----------|----------|--------|
| `27b`  | 2 × 24.3532e9 | 4 × 16 × 6144 | Qwen3.5/3.6-27B and later 27B models of that architecture |
| `9b`   | 2 × 6.9196e9  | 4 × 8 × 4096  | Qwen3.5-9B |

**Pi's compaction.** Its summary call counts as one more model call, with the cached tokens Pi
reports for it, and uses the constants of the session's model. The `summaries` fields give
that part separately. Pi reports the two calls of a split-turn summary as one usage, which
makes the attention term an upper bound for those. A compaction entry without usage is counted
in `summaries.withoutUsage` and adds nothing.

## Trajectory stats file

```bash
python docs/examples/clm_stats.py <session>.jsonl              # writes <session>.clm-stats.json next to it
python docs/examples/clm_stats.py --out-dir stats/ sessions/*.jsonl
python docs/examples/clm_stats.py -o - <session>.jsonl         # print
```

One small JSON document per session, computed from the active branch of the session file
(Python standard library only). Options: `--flops-model`, `--per-token`, `--per-pair` (above),
`--no-steps` (omit the per-step columns), and `--budget` / `--context-window`, which are copied
into the output (the session file does not hold them). It exits with status 1 for a session
without model calls.

Not in the session file, so not in the output: the reminders pi-clm sent, and the latency of
each request unless pi-clm recorded it (`"stats": "on"`, then under `latency`).

## Rebuilt requests and the reused prefix

> **Backward compatibility only.** For sessions run without `"stats": "on"`, such as runs from
> before the option existed. New runs should turn the option on, so that `clm_stats.py` reads the
> reused prefix from pi-clm's records. `clm_replay.ts` and `clm_stats.py --replay` may be
> removed in a future release.

```bash
node --import tsx docs/examples/clm_replay.ts <session>.jsonl > <session>.replay.jsonl
python docs/examples/clm_stats.py --replay <session>.replay.jsonl <session>.jsonl
```

`clm_replay.ts` rebuilds every request pi-clm sent from the session file, with pi-clm's own
code: Pi's context at that request, the projection checkpoint in effect (and the recoveries
pi-clm makes on resume), the visible-message filter and the observation cap. Run it from a
pi-clm checkout with the Pi version that wrote the session. It writes one JSON line per
request: `projection` (`raw`, `applied`, `resumed`, or `invalid` when the checkpoint could not
be applied), `unverified` when pi-clm itself could not prove a resume's placement, the usage,
the reused prefix (`reusedTokens`, `reusedUnits`, `prefixOf`: the earlier request it extends)
and one content key per rebuilt message; and one line per Pi compaction.

On the 16 sessions of a pilot, the rebuilt requests matched the 771 logged wire payloads
message for message (6,395 messages), apart from unanchored per-request notices at the end
of older sessions written before `live-context-notices` anchoring existed. When
`live-context-notices` entries are present, `clm_replay.ts` weaves them back before each
reply they preceded.

The reused prefix is counted in prompt units: the system prompt and tool definitions (one
unit, not in the session file; its size is estimated from the first request, or set with
`--header-tokens`), then one unit per message. A request's new tokens are split over its new
units by serialized size, so the token count is close to, not exactly, what a tokenizer
would give: within about 1% per run of pi-clm's former live recorder.

`prefixOf` (in pi-clm's records and in the replay's lines) numbers only the requests that got
a prompt count: a refused or failed request gets no number, so after one the numbers run
behind the count of requests sent. Records are paired with replies by `replyAt`, not by these
numbers.

Each message is converted and hashed once, so the time grows with the size of the session
file: about a second for a rollout of a few hundred requests (mostly node start-up), 2.5 s for
a 12 MB session of 1,100 requests, 13 s for a 206 MB one of 4,700 (pass
`node --max-old-space-size=8192` for files that large). `clm_stats.py` alone takes well under a
second.

**Fields.** Names are camelCase; FLOPs are plain numbers; `null` means unknown or not
applicable, never zero.

| field | meaning |
|-------|---------|
| `schemaVersion` | `2` (trace only; version 1 read pi-clm's former accounting entries) |
| `final` | `true` when the last model reply stopped normally (`endReason` is `"stop"`): the run ended with a final answer |
| `endReason` | Pi's `stopReason` of the last model reply: `"stop"`, `"toolUse"` (a run cut off between a tool call and its result), `"length"`, `"error"` (for example a context-length refusal) or `"aborted"` |
| `sessionId`, `sessionFile` | Pi's session id (session header) and the session file read |
| `model` | `provider/id` of the last model reply (else the last model change) |
| `startedAt` | time of the first message (ISO) |
| `updatedAt` | time of the last model call (ISO) |
| `wallSeconds` | `updatedAt − startedAt` in seconds |
| `cost.flops` | total FLOPs over all model calls, with the server's cached tokens as *R*; `null` without constants |
| `cost.flopsLinear`, `cost.flopsAttention` | its two terms |
| `cost.decodedTokens` | total tokens the model generated over all model calls (provider output counts, reasoning included, compaction summaries included); system and user input and tool results are not counted. Available for any model (equals `tokens.outputSum`) |
| `cost.constants` | the FLOP constants used (`perToken`, `perAttentionPair`, `source`), or `null` |
| `cost.flopsPrefixMatch` | with a prefix-match source: total FLOPs with the reused prefix as *R*; `null` without constants |
| `cost.cachedPositiveCalls` | model calls that reported a positive cached count; 0 means the server reported none, and `cost.flops` assumed no reuse |
| `tokens.requests` | agent requests counted (replies with a prompt count) |
| `tokens.modelCalls` | `requests` plus counted compaction summaries (= the number of steps) |
| `tokens.failedRequests` | model replies without a prompt count (provider error, context-length refusal, abort); not in any other total |
| `tokens.promptSum`, `tokens.outputSum` | provider-reported prompt and output tokens over all model calls |
| `tokens.totalSum` | `promptSum + outputSum` |
| `tokens.cachedSum`, `tokens.prefilledSum` | prompt tokens the server reported as cached, and the rest (`prefilledSum = promptSum − cachedSum`) |
| `context.budget`, `context.contextWindow` | as given with `--budget` / `--context-window`, else `null` |
| `context.peakPromptTokens` | the largest provider-reported prompt of one agent request (summaries excluded) |
| `context.peakAtRequest` | its 1-based position among the agent requests |
| `context.peakTotalTokens` | the largest prompt + output of one agent request |
| `context.lastPromptTokens` | the prompt of the latest agent request |
| `summaries.count`, `.promptTokens`, `.outputTokens`, `.cachedTokens` | Pi's compaction summaries that were counted: every completed Pi compaction (threshold, overflow recovery or manual) that reported usage |
| `summaries.flops` | their FLOPs |
| `summaries.withoutUsage` | compactions whose usage Pi did not report (not counted anywhere) |
| `prefixMatch.source` | where the reused prefix came from: `"recorded"` (pi-clm's records) or `"replay"` (`--replay`, which wins when given) |
| `prefixMatch.reusedSum` | reused prompt tokens by the prefix match |
| `prefixMatch.missingRequests` | requests the source had no reused prefix for (counted as no reuse): a reply without a record (matched by its timestamp) or without a replay line |
| `latency.requests`, `latency.sumMs`, `latency.maxMs` | with pi-clm's records: replies with a recorded latency (from sending the request to the end of the reply), their sum and maximum |
| `prefixMatch.inexactRequests` | requests whose rebuild the replay marked `invalid` or `unverified` |
| `contextManagement.editsApplied` | model edits of the mirror that were accepted (from the `live-context-state` entries) |
| `contextManagement.editsRejected` | model edits that were rejected |
| `contextManagement.resets` | projection resets (`/clm reset`, a stale projection discarded, a native compaction) |
| `contextManagement.estimatedTokensRemovedByEdits` | sum of `before − after` of accepted edits, in pi-clm's uncalibrated estimate of about four characters per token, so an estimate (negative when edits grew the context) |
| `contextManagement.autoCompactions` | at Pi's compaction threshold (from the `live-context-compaction` entries): `requested`, times the model was asked to compact its own context; `doneByModel`, times it then did (an edit accepted after the request, before Pi's compaction); `piFallback`, times pi-clm let Pi's compaction run instead at the threshold (a subset of `summaries.count`, which also counts Pi's overflow recoveries and manual compactions); `piFailed`, Pi compactions that failed (any trigger; cancels excluded) |
| `steps` | per model call, in order, as columns of equal length (omitted with `--no-steps`) |
| `steps.kind` | `"request"` or `"summary"` (a Pi compaction) |
| `steps.promptTokens`, `steps.outputTokens`, `steps.cachedTokens` | provider counts |
| `steps.flops` | FLOPs of that call, or `null` without constants |
| `steps.prefixReusedTokens`, `steps.flopsPrefixMatch` | with a prefix-match source: the call's reused prefix and its prefix-match FLOPs |

**Invariants.** `tokens.promptSum`, `tokens.outputSum` and `tokens.cachedSum` equal the sums
of `steps.promptTokens`, `steps.outputTokens` and `steps.cachedTokens`; when `cost.flops` is
not `null` it equals the sum of `steps.flops`; `steps.kind` has `tokens.modelCalls` entries,
`tokens.requests` of them `"request"` and `summaries.count` of them `"summary"`.
