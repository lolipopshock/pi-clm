# pi-clm architecture

pi-clm gives a Pi agent write access to its own context. The context the model will see on
its next request is mirrored to a file; the model edits that file with ordinary tools; the
harness validates the result and uses it for the next request. Pi's append-only session
history is never rewritten.

This document describes the system as implemented; §11 holds the design notes and known
limitations.

## 1. Three representations of one conversation

```text
Pi session JSONL (raw, append-only, branch-aware)
             │  context hook
             ▼
Effective conversation — CLM's projection + source suffix
             │  rendered before every request
             ▼
Mirror file  — LIVE_CONTEXT.md, model-editable
             │  parsed and validated at turn_end
             ▼
Revision checkpoint — persisted as a Pi custom entry on the active branch
```

- **Raw transcript** is the source of truth and audit log. Nothing here is ever deleted.
  Pi's canonical session projection applies compaction and native context edits before
  request hooks; a flat list of JSONL messages is not the native request context.
- **Effective conversation** is CLM's contribution to the next request. It equals the
  latest accepted revision plus every source message appended since that revision was
  anchored. Later extension hooks and provider conversion can still transform it; it is
  not a final-wire snapshot.
- **Mirror** is a text rendering of the effective context. Editing it is the only way the
  model changes its context. It is not byte-for-byte the provider input: the system prompt,
  extension-managed annotation notes and anchored notices are added outside it.
- **Revision checkpoint** records an accepted edit: which raw prefix it replaces (by
  count and SHA-256 digest), the resulting messages, size estimates, and a per-message edit
  trace.

## 2. Request lifecycle

```text
before_agent_start   contribute the editing protocol + mirror path as a prompt section
                    (legacy Pi: append to the returned system prompt)
context_with_system  (Pi >= 0.87.0; legacy Pi < 0.87.0 uses `context(raw)` directly)
                     1. validate the active checkpoint against the non-system raw prefix
                     2. effective = checkpoint.messages ++ raw suffix
                     3. drop messages Pi excludes from the request
                     4. render effective → mirror file (atomic write)
                     5. append notices: last edit outcome, budget reminder
                     6. weave projected conversation back with mid-conversation system deltas
provider request     the model sees the effective context
assistant turn       the model may rewrite the mirror with bash/python/edit/write
turn_end             1. read the mirror; unchanged → nothing to do
                     2. parse blocks; keep untouched messages as the original objects
                     3. lower edited blocks; repair tool-call groups
                     4. validate (see §5); persist the new revision; then activate it
                     5. queue an accept/reject notice for the next request
```

Rendering happens in the `context` hook rather than on demand so the mirror is available
to every file tool and the extension never wraps Pi's built-in tools.

On Pi versions with mutable prompt sections, `before_agent_start` contributes the protocol
and optional steering to `systemPromptOptions.sections.live_context_management`. It does
not return a whole `systemPrompt`: on Pi 1.0.3 that creates a forced snapshot which can hide
later extensions' section or append mutations. Pi 0.85.0 has no mutable sections API, so
pi-clm keeps its legacy string-return path there. Another extension's deliberate forced
prompt is never cleared or overwritten by the native-section path.

## 3. Mirror format

```text
[[LIVE_CONTEXT version=1 revision=3 document=<nonce> baseline=<digest>]]

[[CTX_TURN document=<nonce> index=1 role=user id=1-b1ba26e534cb protected=false]]
Count lines of two commands.

[[CTX_TURN document=<nonce> index=2 role=notes id=new-tracker protected=false]]
TASK TRACKER
- ...
```

- Every structural line carries the document nonce. In CLM mode it is derived from the
  session, the active revision's anchor digest and the revision number, so it is **stable
  between accepted edits** even as new messages arrive: ids a model reads on one call are
  valid on the next, and a metadata line copied from an earlier read is accepted (only
  revision and nonce must match; the ever-changing `baseline=` digest is informational).
  Because the nonce is stable, lines inside bodies that start with `[[CTX_TURN ` or
  `[[LIVE_CONTEXT ` are escaped with a leading backslash at render time and restored when
  an edited body is turned back into a message; a `head LIVE_CONTEXT.md` tool result can
  therefore never inject blocks. Conservative mode keeps the per-render nonce.
- `id` binds a block to a specific rendered message. `index` is descriptive.
- In CLM mode `protected` is always `false`; every block, including the first and latest
  user turns, is editable.
- A block whose id starts with `new-` inserts a message. Any role label is accepted.

## 4. Applying an edit

The apply step is identity-preserving: rendering and re-applying an untouched mirror
yields the original messages, so the harness's own serialization never counts as change.

| block state                         | result                                                        |
|-------------------------------------|---------------------------------------------------------------|
| unchanged                           | original `AgentMessage` reused (images, usage, tool calls, thinking metadata intact) |
| assistant body edited (role kept)   | text-only assistant message; its tool calls are dropped        |
| user body edited (role kept)        | user message with the new text                                 |
| tool result / custom body edited, or a block whose role label was changed | Pi `custom` message carrying the text, labelled with the requested role |
| new block (`id=new-*`), any role — including `assistant` or `system` | Pi `custom` message with `details.contextRole`, rendered back under that label; reaches the provider as user-role text, never as an assistant/system/API role |
| removed                             | omitted                                                        |
| text outside any block              | becomes a custom note at that position                         |

Blocks are emitted in document order, so reordering is an edit like any other.

**Tool-call group repair.** Pi allows parallel tool calls. An assistant message keeps its
structured tool calls only if every retained call has its tool result retained; a tool
result is kept only if its call is retained. Broken groups are flattened to text rather
than rejecting the edit.

## 5. Validation (CLM mode)

An edit is accepted when:

1. the metadata line matches the rendered baseline (revision and nonce);
2. every header carries the current nonce and refers to a rendered id or a `new-` id, with
   no duplicates;
3. the lowered message sequence is legal for Pi's `convertToLlm`;
4. the revision can be serialized as a session custom entry.

A file with no current block headers (CLM mode) is accepted as a whole-context rewrite:
every block except the first user turn is removed and the text becomes one `notes` block.
Metadata rejections quote the exact first line expected.

There is deliberately **no** size gate: growth, same-size rewrites, insertion, reordering,
deletion and edits to any user turn are valid. Strategy is the model's (or a steering
document's) concern, not the validator's. Conservative mode — the pre-CLM behaviour,
selectable with `editingMode: "conservative"` — additionally requires a smaller estimated
token count, protects the first/latest user messages, and keeps source order.

Persistence completes before a revision is activated; a failed write leaves the previous
revision in force. A draft whose baseline no longer matches (because of `/tree`, a reset, a
shutdown or another extension changing the prefix) is discarded with a notice.

## 6. Persistence and branches

Revisions are `live-context-state` custom entries in Pi's JSONL. Acceptances and resets
store the full payload; rejections and on/off toggles store a slim entry. Continuity
annotations are `live-context-annotation` entries.

- `session_start`, resume, fork, clone: the newest valid revision on the active branch is
  reconstructed and applied only if its raw prefix still validates.
- `/tree` navigation (`session_tree`): the newly selected branch's revision is restored;
  a head before any revision returns to raw context; a descendant inherits it.
- Native Pi compaction (`session_compact`) becomes the new baseline and clears the
  projection. Pi's automatic compaction stays enabled as a fallback.
- Pi's branch summarizer reads the raw branch, not the projection; choose **No summary**
  when projected semantics matter.

A checkpoint anchors to the digest of the messages this extension receives, so a context
extension loaded *before* pi-clm whose transform varies between calls invalidates it.
Load pi-clm before such varying `context` transforms. On Pi >= 0.87.0 pi-clm transforms
in `context_with_system` to keep mid-conversation `role: "system"` deltas intact for prompt
caching, while using a read-only `context` observer at its own load-order position so
trailing ephemeral messages appended by later `context` extensions stay outside the
checkpoint prefix. If a later legacy `context` extension rewrites, trims (including in-place mutation),
redacts, prepends, or inserts non-tail messages (which causes Pi's `restoreSystemMessages()`
to collapse system deltas before `context_with_system` runs anyway), pi-clm switches to
Phase 1 (`context`) for all subsequent turns in the process (deep-cloning its Phase 1 return
so in-place mutations cannot corrupt internal baselines). On the single transition turn,
pi-clm preserves the later extension's redactions/trims (mapping same-length rewrites onto
projected messages when a checkpoint is active, and keeping the later extension's output
whenever no projection applies or deletions cannot be aligned) while applying active
checkpoints immediately for pure prepends/insertions and aligned rewrites. Note that once
pi-clm runs ahead of a later redaction extension, edited messages are lowered to `custom`
notes (and newly authored sourceless notes on a restart's single transition turn are not
seen by a later extension), so security/redaction extensions should load *before* pi-clm
(and scan all message roles if loaded after). Even a changing injected timestamp from an
*earlier* extension can invalidate the prefix; strict digest validation is deliberately
retained. Two consecutive invalidations raise a user-facing warning. Native prompt
sections avoid pi-clm's whole-prompt override, but do not make arbitrary conversation
transforms order-independent.

On Pi >= 0.86.0 with CacheWarmer enabled, `before_provider_request` exposes only the wire
payload (without a warm/request-id flag) and later `cache_warming_decision` handlers can
override `stop` to `warm`. pi-clm records the most recent real request's prompt fingerprint
when `cache_warming_decision` fires and fails safe in `before_provider_request` (and
`StatsRecorder`) by leaving matching minimum-output-cap replays untouched. Because Pi does
not tag warming requests explicitly, an identical-prompt real retry that also arrives with
a provider's minimum warming output cap after `cache_warming_decision` shares the same wire
shape and will conservatively skip the lift.

Before the first context-hook snapshot after resume, panels and compaction estimates use
Pi's canonical `buildSessionContext` projection, not a flat list of JSONL messages. Pi-owned
`system` messages are excluded from that fallback to match the context-hook message space;
otherwise an unchanged conversation checkpoint would appear invalid in the panel. Viewing
a fallback snapshot does not persist a checkpoint reset.

Other extensions that return a complete prompt for an additive contribution can still
freeze out later guidance, even with pi-clm disabled. This was reproduced with pi-add-dir
1.3.1 and open-codebase-index 0.35.2 on Pi 1.0.3. Their own guidance and tools survived;
later structured/append contributions did not. Those extensions need their own additive
prompt-section changes; moving only pi-clm cannot repair an earlier forced snapshot.

Continuity-prefix stability (#1) is separate from both prompt composition and checkpoint
invalidation. In CLM mode the managed continuity message leads the conversation (right after
the leading system message) and is frozen at the active context-replacement boundary (the
active CLM checkpoint's original revision, or the newest native Pi compaction when no
checkpoint is active). Creating or resolving annotations mid-conversation does not prepend
or rewrite the leading block until the next edit or compaction, keeping the cached prefix
byte-identical; off-context pins created by entry ID deliver their bounded exact source in
the tool result. Native-section support does not change that ordering.

Pi's live conversation and the history it rebuilds on resume differ in known ways. Pi drops
a failed response from the live conversation when it retries it, also when a new prompt
cancels the retry, but the session file keeps it; the final failure after the last retry
stays in both, and so does every failure from before an earlier resume, since a resume
rebuilds the live conversation from the file. An extension's custom message is stamped
`Date.now()` live but gets its session entry's own, sometimes later, time in the file. And
when a write fails (seen with a full disk), Pi keeps the entry in memory while later
entries name it as their parent, so on resume the branch starts after it and the history
before it is gone. A checkpoint written across any of these no longer hashes on resume, so
recoveries run before a reset (`src/projection.ts`): removing failed responses after an
older matching checkpoint; and locating where the edit's source prefix ends — the reply to
the edited request, found by the checkpoint's time — accepted when removing some of the
failed responses before it reproduces the checkpoint's digest. Where the digest cannot be
checked the boundary is accepted unverified, and the rebase message says so: when the
prefix holds extension messages and its extra messages could all be failed responses, or
when the branch starts at an entry whose parent was never written (the projection, the
model's own view of the lost history, replaces it). A recovered projection is rebased onto
the rebuilt history at once, and a projection that such a mismatch had already reset is
revived the same way on the next resume. When no recovery applies, the reset reason says
what differs.

## 7. Budget and reminders

`src/budget.ts`. The budget is the `budget` setting (`PI_CLM_BUDGET`, or the panel /
`/clm config budget <n>`) or, by default, the
model's context window; the reserve (default 2,048) is generation headroom. Reminders
fire at 50/75/90% of the budget and at budget − reserve, once per tier, re-arming when
usage drops.

Two numbers are measured and always labelled separately:

- **estimated next request** — system prompt + effective messages, using Pi's
  provider-independent estimator;
- **observed previous request** — `input + cacheRead + cacheWrite` of the newest
  successful assistant message, excluding generated output. Records with only
  `totalTokens` fall back to that total minus reported output. It is one call late and
  is marked stale after an accepted edit, when it no longer describes the current
  context. After `/clm reset` or a native compaction, status shows an estimate of the
  rebuilt context until the next request.

A reminder is judged on the larger fresh number. In practice the estimator undercounts
by tens of percent relative to providers, which is why the observed count may govern.
Reminders are advisory; the harness never rolls back or refuses a request and never
re-executes a tool.

## 7a. Reply room and calibration

The overflow guard (withholding the oldest tool results above the budget) was removed in
1.2.0: Pi decides when to compact, and the model compacts first (see *Native compaction*
below). Tool results are never withheld from the model.

**Pi's `max_tokens` clamp.** pi-ai sets the request's max output tokens to
`min(model.maxTokens, window − estimate − 4096)` with floor 1, and that estimate is taken
over Pi's *raw* agent state, not the projection this extension sends. After a large raw
turn Pi can therefore give the model a 1-token answer although the provider received a
request that fits. The `before_provider_request` hook re-derives the room from the
calibrated effective estimate and raises `max_tokens` / `max_completion_tokens` /
`max_output_tokens` when Pi set them lower; it never lowers them. The settings page
counts how often this happened.

**Calibration.** `EstimateCalibrator` (budget.ts) records the raw estimate of every
request sent and, when the provider reports that request's size, updates a factor
(≥ 1, EMA, capped at 4) applied to all subsequent estimates (the reminders and the
size in `/clm status`). Observed undercounts of chars/4 on dense content are 1.8–2.5×.
`PI_CLM_ESTIMATE_FACTOR` seeds the factor; it resets on session restore.

**Native compaction.** Pi decides when to compact; pi-clm only changes what the
compaction is. Pi fires `threshold` when the context passes its window minus
`compaction.reserveTokens` (default 16,384), `overflow` after the provider rejects a request
as too long (it then compacts and retries once), and `manual` for `/compact`. In `auto`:
- `manual` and `overflow` run Pi's compaction: after an overflow the request has already
  failed, and the model's own compaction would need one more request with the same context.
- On `threshold`, Pi's size (`preparation.tokensBefore`: the last reply's reported prompt
  and output plus an estimate of the messages after it) is right for pi-clm as well, unless
  an edit was accepted after that reply: its usage then describes the old, larger context,
  and pi-clm estimates the edited request instead (current projection, calibrated). Only in
  that case can the event be a false alarm, cancelled silently when the estimate is under
  the threshold. Comparing just the last reply's prompt with the threshold is not enough:
  one large tool result after a reply under it can take the next request past the window.
- pi-clm also applies Pi's rule itself, with Pi's numbers (`compaction.enabled`,
  `reserveTokens`, read from Pi's settings), to each request in the `context` hook: the
  last reply's usage plus an estimate of the messages after it, against window − reserve.
  In a run that is one long turn Pi skips its compaction silently when the newest tool batch
  alone exceeds its `keepRecentTokens` (nothing to summarise, so `session_before_compact`
  never fires; seen in a benchmark run). When the rule says compact and nothing is pending,
  the request is started as below; Pi's own event, if it comes, finds it pending.
  **Known gap:** when one turn's tool results take the request to within the prompt plus
  4096 tokens of the window, the prompt is not added, and Pi skips its compaction for the
  same reason as above. Calling Pi's compaction directly does not help: `ctx.compact()` is
  the manual `/compact`, which aborts the running agent and uses the same preparation step.
  Only a reserve larger than one turn adds (Pi's `compaction.reserveTokens`, see
  configuration.md) prevents that case.
- A real `threshold` is cancelled, and from then on the `context` hook appends the
  `/clm-compact` prompt as a notice (anchored once a real reply lands so consecutive turns
  do not stack duplicates or break the prefix, and re-prompted once per patience window or
  after a resume/fork until an edit is accepted). Mid-run Pi checks just before the next
  model call, so that very request carries it; after a run's last answer, the next user
  prompt's request does. It is not sent as a message: a queued follow-up waited for the end
  of the run, arrived after the final answer with a stale size, and piled up when Pi
  compacted meanwhile (found in an end-to-end run against a mock vLLM).
- If the compaction turn would not fit (Pi's size + the prompt + 4096 tokens of reply room
  over the window), the model cannot do it: Pi's compaction runs at once.
- While the prompt is pending, later `threshold` events are cancelled until an edit is
  accepted; if the context is still over the threshold after it, or 4 requests pass without
  an edit, or the next request would not fit in the window (the same check as above, on
  every event), Pi's compaction runs, before the request instead of after a rejected one. A reply under the threshold to a request that carried an
  edit made after the prompt clears the mark.
- Each automatic `/clm-compact` and each fallback appends a `live-context-compaction` entry
  `{ kind, revision, tokens, source: "pi" | "estimate", threshold, window }`, so their
  frequency can be counted from the session file. A Pi compaction that fails (not one that
  was cancelled) appends `{ kind: "pi-compaction-failed", revision, reason, willRetry, error,
  window }`, always, since Pi keeps no trace of it.
- Whenever Pi's compaction does run (a threshold handover, overflow recovery or `/compact`)
  while an edit is in force or tool results are capped, pi-clm builds it from its own view:
  Pi's live conversation with the saved edit applied, cut by Pi's keep-recent rule
  (`findCutPoint`) but never inside what the edit covers, summarized by Pi's own `compact()`
  with the session's model and auth, and returned from `session_before_compact` as the
  compaction. Pi's own summary would cover the raw history since its last compaction, which
  still holds everything the edits removed: in long runs many times the window, so the summary
  request itself overflowed (22 of 25 deaths in an 830-question run). If the view cannot be
  built or summarized, Pi summarizes the raw history as before, and pi-clm appends
  `{ kind: "pi-compaction-raw", reason, why }`.

`off` cancels every automatic compaction; `on` leaves Pi alone. An accepted native compaction
resets the projection as before. Any compaction, the model's or Pi's, needs one more request
with room in it, so on small windows with large tool results Pi's `compaction.reserveTokens`
must exceed what one turn can add (about 27k tokens on a 64k window in one benchmark).

## 7b. Steering and observation cap

`src/steering.ts`: an optional markdown document (`PI_CLM_STEERING`) appended to the
system prompt after the protocol section as `## Context-management guidance (<name>)`.
Loaded when the setting is applied (startup, resume, or a change on the settings page),
hashed (SHA-256 prefix shown on the settings page), and never part of
the mirror. This is the only sanctioned channel for strategy; the harness text stays
protocol-only. `steering/house-brief.md` ships as an example brief.

**Paper-harness parity switches** (index.ts, CLM mode): `oneToolPerTurn` blocks every tool
call after the first in an assistant turn through the `tool_call` hook (the paper's harness
accepts exactly one bash command per turn); `sizeTrailer` appends
`[context: ~N of B tokens after this result]` to each tool result through the `tool_result`
hook, using the calibrated estimate of the last request plus the result itself (the paper
shows the current size in every observation). The observation cap accepts a head fraction
(`10000:0.5` = the paper's 5k+5k). The settings page shows each switch; `/clm status`
lists any that differ from the defaults.

`src/observation.ts`: an optional per-tool-result character cap (`PI_CLM_OBSERVATION_CAP`)
applied to the *effective* messages in the `context` hook, after Pi's own exclusions and
before rendering. Oversized results keep a head (80 %) and tail (20 %) with an omission
note and a marker stating how much was cut. Capped objects are cached per source message
so repeated context calls yield identical objects; the raw session entry is untouched, and
an unchanged capped block is persisted in its capped form when an edit is accepted.

## 7c. Settings

`src/settings.ts` is the one table of CLM settings — budget, reserve, reminders, overflow
Pi compaction, observation cap, steering, one tool per turn, size trailer, compact
prompt — with
each one's label, description, environment variable, formatting and parsing. Defaults come
from the extension options (the settings file `<agent dir>/pi-clm/settings.json`, read by
`src/settings-file.ts`, then the environment, both at load). A change from the panel or
`/clm config <setting> <value>` is validated, stored as a `pi-clm-settings` session entry
holding only the values that differ from the defaults, and only then applied to the running
hooks, so a change that cannot be saved never takes effect. Stored overrides are
branch-local and restored on resume, `/reload` and `/tree` like the projection; a stored
value that is malformed (another version, a hand edit) is ignored with a warning in
`/clm status` instead of breaking session start.
`/clm config reset` appends an empty override set. A steering change that fails to load is
rejected and the previous document stays active, as is a compact prompt that cannot be read.

## 7d. Model-driven compaction (`/clm-compact`)

`src/compact.ts`. `/clm-compact [instructions]` is a top-level command, so Pi's
completion lists it beside `/compact`. It waits until the agent is idle, then sends a
fixed prompt as an ordinary user message: compact the live context by editing the mirror,
keeping the task, decisions, open items and exact values, and dropping used tool output.
Text after the command is appended as "Also: …". The model decides how much to remove; its
edit is validated and committed at turn end like any other, and the harness removes
nothing itself. (Pi's `/compact` instead summarizes the raw history with a separate call
and resets the projection.) If the live context changes while it waits (branch switch,
reset, reload), nothing is sent; a second `/clm-compact` while one is waiting is refused.
Without a measured request (e.g. just after resume) the size in the prompt is estimated
from the reconstructed context. The `compact prompt` setting (`PI_CLM_COMPACT_PROMPT`;
`default` = built in) replaces the built-in text with a markdown template using
`{{mirror}}`, `{{current}}`, `{{budget}}` and `{{instructions}}` (typed instructions are
appended when the template has no `{{instructions}}`); the file is read on every use.

## 7e. Accounting records

`src/stats.ts`, registered only with `"stats": "on"` or `PI_CLM_STATS=on` (`stats: true`);
otherwise no hook exists. A `before_provider_request` handler reads the payload as sent (it
never returns a change) and splits it into prompt units: the tool definitions and system fields
outside the messages, then one unit per message, each keyed by a hash of its JSON. The
`message_end` of the assistant reply supplies the provider's prompt count. A trie of the unit
paths of earlier requests gives the longest reused prefix; each trie node holds the token
weight of its unit on that path, set when the node is created by splitting the request's newly
prefilled tokens across its new units by serialized length, so the weights along a request's
path sum to its prompt size. Each reply appends a `pi-clm-stats` entry (`v: 2`; `request`, or
`no-usage` without a prompt count) with the reply's timestamp, the latency from the payload
to the end of the reply, the reused tokens, the trie
nodes it added and which earlier request it extended, so `restore` rebuilds the trie on resume
and `/tree`. Nothing else is recorded: token counts, cached tokens, Pi's compactions and how a
run ended are in the session file already, and `docs/examples/clm_stats.py` computes the cost
from it (configuration.md).

## 8. Panel

`/clm` (`src/viewer.ts`, `src/timeline.ts`) opens the panel; it never enters model
context. `/clm <page>` opens a page directly, and outside the TUI the command prints that
page as text. `/clm status` prints three lines (next request against the budget, edits,
changed settings). Four pages:

- **overview** — a bar chart of the provider-reported prompt size (excluding output)
  of every request on the branch (one column per request), the budget as a dashed
  line, requests followed by an accepted edit marked, and the list of compaction
  points with per-message counts. It opens on **now** (the latest request, pinned to
  the right edge); `← →` step through
  compaction points and back to now. When the branch is wider than the terminal the
  window pans to keep the selected point centred, clamped so it never shows empty columns.
  `z` cycles the x axis (`TimelineZoom` in `src/timeline.ts`; shown to users as all /
  detail / turns): `fit` (the whole history of the current branch,
  consecutive requests bucketed to the width; the default), `requests` (one column per
  provider request, panning; skipped when fit already shows one request per column, so
  there is no zooming in below one request per column) and `turns` (one column per user turn — a user or hub message and every
  request it caused — grouped when there are more turns than columns). Bars show a
  bucket's peak; edit markers sit directly above their bar (`▿`, `▼` selected, or a count
  when several edits share a column; one headroom row only when an edited bar reaches the
  top); user turns are `•` landmarks on the baseline. The list under the chart is
  collapsed (`▸`) except the selected row (`▾`), which shows where the edit happened and
  what it changed, the time period its column covers when the column is a bucket (and
  how many edits share it), and what Enter opens. The chart stays fixed and the list
  shows a window around the selection (`⋯ N earlier` / `⋯ N later`), so the selected row
  and its details are always on screen; `← →`, `↑ ↓` and `g`/`G` all move the selection.
  Colors use Pi theme names: context bars `muted` (grey), edit events — edited columns,
  markers, accepted rows — `mdLink` (blue in the built-in themes), the selected column
  bold `text` (white), and `warning` (yellow) only for the budget line and rejected edits. Wall-clock buckets
  are deliberately not a mode: idle gaps become empty space and tool-call bursts collapse.
- **input** — the fraction of the raw transcript the model currently sees and the
  effective message list.
- **edits** — per-revision, per-message rows from the recorded edit trace; `Enter` expands a
  row into a side-by-side diff (`src/diff.ts`: LCS line diff with common prefix/suffix
  trimmed, replaced runs paired like `diff -y`, word-level emphasis inside changed pairs,
  unchanged runs folded to 3 lines of context, unified `-`/`+` below 60 columns, Pi's
  `toolDiff*` theme colors). The diff always runs on the full message text, so a change
  anywhere is found and identical text is only claimed when it is identical; the display
  is bounded instead (400 rows for edited messages, 60 for removed/added, 2k characters
  per line) with an explicit "diff preview truncated" row. Kept/restored rows stay one
  column. Laid-out rows are cached per width and cleared on theme invalidation.
- **settings** — sizes (calibrated next request, last provider count), how compaction runs,
  the steering hash and files above a Pi `SettingsList` of the settings in §7c: `Enter`
  cycles a setting's choices or opens a text prompt (budget, reserve, compact prompt); rejected values
  show a warning and keep the value in effect; changed settings are marked `•`. The list
  shows as many settings as fit with the (wrapped) summary and the selected setting's
  description; on a short terminal the page scrolls so the selected setting, or the open
  prompt, stays on screen.

The timeline is built from session entries alone (assistant usage and state entries), so it
is available on resume without extra persistence. Selected column descriptions show
reported generated tokens separately from the prompt size.

**First run.** On the first session after install (TUI only), pi-clm replaces Pi's startup
header with a banner (`src/banner.ts`): the name and version, and the three commands a new
user needs. A marker file, `<agent dir>/pi-clm/welcomed`, records that it was shown, so it
appears once per machine; `/clm about` puts it back in the header for the current session
(outside the TUI it prints the banner).

## 9. Storage and safety

- Mirror path: `<agent dir>/pi-clm/mirrors/pi-live-context-<session>-<hash>/LIVE_CONTEXT.md`
  (deterministic per session so resumes keep the system prompt byte-identical, falling back
  to a unique random directory when another live process or worker thread holds the atomic
  lock, and to `os.tmpdir()` when `<agent dir>` is read-only; PID liveness checks assume a
  shared PID namespace when multiple containers share one agent directory); directory `0700`,
  file `0600`, atomic temp-file-plus-rename writes; removed on `session_shutdown` after
  owner-token verification; stale directories older than seven days (including legacy
  `os.tmpdir()` mirrors) are swept at start.
- The mirror contains conversation data and should be treated as sensitive local data.
- Model-editable working memory is a prompt-injection surface: text that reaches the
  context can induce the model to rewrite its own constraints. pi-clm keeps the real system
  prompt outside the mirror and lowers every authored role to non-authoritative text, but it
  does not defend against a model that chooses to drop important context.
- Tool backends that run on another machine or in a container cannot see the local mirror.

## 10. Module map

```text
index.ts                     entry: CLM mode + defaults from the settings file and environment
src/index.ts                 Pi lifecycle: hooks, commands, tools, notices
src/context-document.ts      render / parse / apply, role lowering, tool-group repair
src/projection.ts            digests, prefix validation, suffix rebasing, resume recovery
src/state.ts                 revision schema, slim entries, branch reconstruction
src/continuity.ts            pin / continuity / archive annotations and recall
src/mirror-store.ts          private atomic mirror file lifecycle
src/mirror-guard.ts          classify tool calls that read or write the mirror
src/policy.ts                conservative-mode protection and pressure tiers
src/budget.ts                CLM budget, tiers, notice text
src/usage.ts                 prompt-only provider usage shared by calibration and timeline
src/stats.ts                 accounting records ("stats" / PI_CLM_STATS): reused prefix and latency per reply
src/observation.ts           per-tool-result cap in the effective context
src/steering.ts              steering document loading and prompt section
steering/                    shipped steering documents (house-brief.md)
src/presentation.ts          status text and system-prompt guidance
src/timeline.ts              context-size timeline model and ASCII chart
src/viewer.ts                /clm panel pages
src/settings.ts              CLM settings table, overrides, parsing
src/settings-file.ts         defaults from <agent dir>/pi-clm/settings.json
src/compact.ts               /clm-compact prompt and template loading
src/skills/live-context/     conservative-mode editing recipes (not loaded in CLM mode)
src/__tests__/               unit and lifecycle tests
```

## 11. Design notes

**Validity is the harness's job; strategy is the model's.** pi-clm gives the model
unrestricted write access to the context of its next request, following
[Context Language Models](https://github.com/RulinShao/Context-Language-Model). The harness
guarantees only that the result is *valid* — it can be sent to a provider, raw history is
never lost, revisions are atomic and attributable — and that the model is *budget-aware*:
it always knows how much room it has. When to compact, what to keep, whether to grow a
scratchpad or invent a role belongs to the model, or to a steering document the user
chooses, never to the validator.

**Two editing modes.** One engine, two policies, selected by `editingMode`:

| concern         | conservative                          | clm (the default entry)                               |
|-----------------|---------------------------------------|-------------------------------------------------------|
| size            | an edit must shrink estimated tokens  | any size; growth accepted                             |
| protected turns | first and latest user message         | none                                                  |
| order           | source order enforced                 | document order followed                               |
| new blocks      | rejected                              | `id=new-*` inserts; any role label                    |
| guidance        | surgical-edit skill loaded            | short protocol-only system text, no strategy          |
| reminders       | 50/75% of the model window            | token budget with reserve; 50/75/90% + budget−reserve |
| commands        | `/live-context`, `/live-context-view` | `/clm` panel, `/clm status`, `/clm config`            |

Everything else — the append-only JSONL as source of truth, branch-local revisions rebuilt
on resume, fork and `/tree`, exact preservation of untouched message objects, tool-call
group repair, the private mirror with atomic writes, persist-before-activate, annotations —
is shared and covered by the same tests. Conservative mode is for users who want the
harness to hold the line, and serves as a baseline when comparing policies.

**Commit at `turn_end`, last write wins.** The model may write the mirror as often as it
likes during a turn; only the final content is validated. Staleness is detected through
the revision and nonce in the metadata line, not by counting writes.

**Authored roles are lowered to non-authoritative text.** A `role=notes` block (or
`system`, or any other label) becomes a Pi `custom` message that reaches the provider as
user-role text. The real system prompt is never part of the mirror. Trackers, ledgers and
notes can therefore exist without inventing API roles or granting them authority.

**Two size numbers, never conflated.** The harness estimate is available before a request;
the provider's own count arrives one request late. Both are shown and labelled, and the
estimate is calibrated against the count (§7a).

**The timeline is derived, not stored.** Context size per request comes from assistant
usage already in the session file, and compaction points from revision entries, so the
panel works on resume without extra persistence.

### Known limitations

- The turn that performs an edit — the tool call that wrote the mirror, and its result —
  stays in the context after the edit is accepted, until the model removes it in a later
  edit.
- Editing the body of a tool result turns its paired assistant message into text; the
  structured tool call is not kept.
- Notices injected at the tail of a request (edit outcomes, budget reminders, continuity
  size warnings, pin restorations, and automatic compaction prompts) are anchored to the
  assistant reply that follows them (`live-context-notices` session entries) and woven back
  immediately before that reply on subsequent requests (including after `/resume` or
  `/tree`) until the next accepted edit, reset, or native compaction advances the revision.
  This keeps request prefixes append-only for provider KV caches, Codex WebSocket
  `previous_response_id` delta continuation, and encrypted reasoning verification; as with
  the frozen continuity header, resolving a pin does not strip an already-anchored pin
  restoration notice until the next edit or compaction.
- Pi's `/compact` summarizes the raw transcript and resets the projection, and the branch
  summarizer reads the raw branch (§6).
- Tool backends on another machine or in a container cannot see the mirror (§9).
