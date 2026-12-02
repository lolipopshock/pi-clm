# Using pi-clm rollouts for RL training

pi-clm can serve as the rollout harness for reinforcement learning of context management:
the model edits its own context through the mirror, and every rollout leaves the two files a
trainer needs.

| file | what the trainer takes from it |
|------|--------------------------------|
| `<session>.jsonl` | the trajectory: every request, response and tool result, and which turns edited the mirror |
| `<session>.clm-stats.json` | the cost of the trajectory: prefix-reuse FLOPs, tokens, peak context, how the run ended ([fields](configuration.md#trajectory-stats-file)) |

The task reward comes from your own grader; pi-clm does not know whether a rollout solved the
task. This page shows how to combine that reward with the cost in the stats file into the
**success-gated efficiency advantage** of
[Context Language Models](https://arxiv.org/abs/2609.37725) (section "Reinforcement Learning
for CLMs"; training patches in the
[research codebase](https://github.com/facebookresearch/context-language-models/tree/main/clm/clm_rl)).

## 1. Collect rollouts

Sample a group of rollouts per prompt, as in GRPO: same task, same model, same budget and
the same pi-clm settings, one session directory per rollout. The stats file is on by default
and is written next to the session file. For training runs set:

| setting | why |
|---------|-----|
| `PI_CLM_FLOPS_MODEL=27b` / `9b`, or `PI_CLM_FLOPS_PER_TOKEN` + `PI_CLM_FLOPS_PER_PAIR` | a served model whose id does not name a preset gets token counts but `cost.flops: null` |
| `PI_CLM_STATS_STEPS=off` (optional) | drops the per-step columns when only the totals are read |

Both FLOP totals are always in the file: `cost.flopsPrefixMatch` and `cost.flopsServerCached`
(`cost.flops` is whichever the headline picked). **Use `cost.flopsPrefixMatch` as the
training cost.** It depends only on the rollout's own requests. The server's cached-token
count also reflects what else the server holds: the rollouts of a group start from the same
prompt, so the one that reaches the server first pays for the shared prefix and the others
can get it from the cache, and eviction under load changes the count again. That is the
right number for measuring a deployment, and noise for ranking rollouts within a group.

The cost covers every model call of the rollout, including the turns that edit the context
and Pi's own compaction summaries. An edit is therefore only rewarded when it saves more
compute afterwards than the edit and the re-prefill after it cost.

## 2. Success and a clean finish

A rollout enters the efficiency term only if it **solved the task** (your grader) **and
finished cleanly**:

- `final` is `true` and `endReason` is `"agent_end"`: the agent ended the run itself. A killed
  process leaves `final: false`, and a session closed before the agent ended has
  `endReason: "session_shutdown"`; in both cases the cost is the cost so far, not the cost of
  a finished run.
- `cost.flopsPrefixMatch` is a number (not `null`).

## 3. The advantage

For a group *g* with rollouts *i*, rewards *r_i* and costs *c_i* (prefix-reuse FLOPs), let
*G⁺* be the rollouts that solved the task and finished cleanly, and *c̄* the mean cost over
*G⁺*.

```text
A_out_i = r_i − mean_g(r)                         outcome term, every rollout
A_eff_i = clip((c̄ − c_i) / c̄, −1, 1)              if i ∈ G⁺ and |G⁺| ≥ 2
        = 0                                       otherwise
A_i     = A_out_i + w_eff · A_eff_i               paper: w_eff = 0.25
```

The efficiency term only re-ranks successful rollouts by cost: a failed rollout gets nothing
for being cheap, and a group with fewer than two successes has nothing to rank. It is a
fraction of the mean successful cost, so a rollout at half that cost gets `+0.5`, one at
twice that cost or more gets `−1`.

**Which tokens get which term.** The outcome term goes to every response token of the
rollout. In the released training code the efficiency term goes to the tokens of
context-management turns only, so it credits the edit decisions:

```text
A[i, t] = A_out_i + w_eff · A_eff_i · m_i[t]      m_i[t] = 1 on context-management turns
```

In a pi-clm session a context-management turn is an assistant message whose tool calls are
all `write` or `edit` calls on the mirror (`LIVE_CONTEXT.md`); the helper below reads that
from the session file. The stats file gives the counts (`contextManagement.editsApplied`,
`.editsRejected`) but not the per-turn flags.

### Recommended for new experiments: do not divide by the standard deviation

Standard GRPO turns the group's rewards into z-scores, `(r_i − mean) / (std + ε)`, and the
released training configuration uses that for the outcome term. For new experiments with the
two-term advantage we recommend **centring only**, as written above:

- `A_out_i = r_i − mean_g(r)`, with no division by the group's standard deviation;
- no standardisation of the costs or of `A_eff` (it is already relative and clipped);
- no per-batch normalisation of the summed advantage afterwards. If the trainer has a
  "normalize advantages" switch, turn it off for this advantage.

The reasons, for a 0/1 reward and a group of 32:

| successes in the group | z-score of a success | centred value of a success |
|-----------------------:|---------------------:|---------------------------:|
| 1  | 5.57 | 0.97 |
| 4  | 2.65 | 0.88 |
| 16 | 1.00 | 0.50 |
| 28 | 0.38 | 0.13 |
| 31 | 0.18 | 0.03 |

1. **`w_eff` keeps one meaning.** `w_eff · A_eff` is bounded by `w_eff` in every group. A
   z-scored outcome term changes size with the group's success rate (0.18 to 5.57 above), so
   the weight of the efficiency channel relative to the outcome channel would differ by a
   factor of about thirty between groups. Centred, both terms are on the reward scale:
   with `w_eff = 0.25`, a successful rollout at half the mean successful cost gets a bonus of
   an eighth of a solved task, in every group.
2. **Rare outcomes are not amplified.** With z-scores one success among 32 weighs more than
   five times a success in an evenly split group, and a group with a single failure pushes
   that failure down just as hard, so the rarest outcomes of a batch drive the update.
   Centred, no rollout weighs more than one reward unit.
3. **The gate stays exact.** Failed rollouts and tokens outside context-management turns are
   meant to receive exactly zero efficiency signal. Re-centring or rescaling the summed
   advantage over a batch moves those zeros. Costs are also heavy-tailed (a few long rollouts
   carry most of the compute), so a standard deviation over two or three successful rollouts
   is unstable, while the clipped ratio is bounded for any group.

Two things to check when switching: centred advantages are smaller than z-scores (at most 1
in size for a 0/1 reward), so a learning rate tuned for z-scores may need to go up; and a
trainer that drops groups with zero reward variance also drops the groups where every
rollout succeeded, which are the groups with the most successful rollouts to rank.

This is a recommendation for new runs, not a result: the two normalisations have not been
compared in a controlled experiment here.

## 4. Reference code

Python, standard library only. `rewards` come from your grader, in the same order as the
stats files of the group.

```python
import json


def rollout_cost(stats_path):
    """(prefix-reuse FLOPs, finished cleanly) of one rollout, from its stats file."""
    with open(stats_path) as f:
        s = json.load(f)
    flops = s["cost"]["flopsPrefixMatch"]
    clean = s["final"] is True and s["endReason"] == "agent_end" and flops is not None
    return flops, clean


def group_advantages(rewards, flops, clean, solved=lambda r: r >= 1.0):
    """Outcome and efficiency terms for the rollouts of one prompt.

    The outcome term is centred on the group mean and not divided by the group's
    standard deviation. The efficiency term is zero for rollouts that failed or did not
    finish cleanly, and for the whole group when fewer than two rollouts qualify.
    """
    n = len(rewards)
    mean_reward = sum(rewards) / n
    a_out = [r - mean_reward for r in rewards]
    a_eff = [0.0] * n
    good = [i for i in range(n) if solved(rewards[i]) and clean[i]]
    if len(good) >= 2:
        mean_cost = sum(flops[i] for i in good) / len(good)
        for i in good:
            a_eff[i] = max(-1.0, min(1.0, (mean_cost - flops[i]) / mean_cost))
    return a_out, a_eff


def context_management_turns(session_path):
    """One flag per assistant message of the session, in order: True when every tool
    call of that message writes or edits the mirror."""
    flags = []
    with open(session_path) as f:
        for line in f:
            entry = json.loads(line)
            message = entry.get("message") or {}
            if entry.get("type") != "message" or message.get("role") != "assistant":
                continue
            calls = [p for p in message.get("content") or []
                     if isinstance(p, dict) and p.get("type") == "toolCall"]
            flags.append(bool(calls) and all(
                c.get("name") in ("write", "edit")
                and str((c.get("arguments") or {}).get("path") or "").endswith("LIVE_CONTEXT.md")
                for c in calls))
    return flags


def token_advantage(a_out_i, a_eff_i, is_context_management_turn, w_eff=0.25):
    """Advantage for the response tokens of one turn of rollout i."""
    return a_out_i + (w_eff * a_eff_i if is_context_management_turn else 0.0)
```

Example for one group:

```python
costs = [rollout_cost(p) for p in stats_paths]
a_out, a_eff = group_advantages(rewards, [c[0] for c in costs], [c[1] for c in costs])
```

## 5. Notes

- **One assistant message is one turn.** `context_management_turns` lists every assistant
  message, including responses that failed before the provider reported usage; align the
  flags with the turns your trainer actually trains on. The flag marks an attempted edit:
  accepted, rejected by pi-clm, or failed in the tool (for example an `edit` whose old text
  did not match). Accepted ones are followed by a `live-context-state` entry whose
  `lastOutcome.kind` is `"applied"`.
- **Mixed turns.** A message that edits the mirror and also calls another tool is not a
  context-management turn under the rule above and gets the outcome term only. The same
  holds for `live_context_annotate` (marking a source before an edit); add it to the rule if
  those decisions should receive the efficiency term too.
- **Linear sessions.** The helper reads the session file top to bottom, which is the
  trajectory for a headless rollout. After `/tree` or a resume the file holds several
  branches; follow the active branch instead.
- **Comparable groups.** Compare costs only between rollouts with the same model, FLOP
  constants (`cost.constants`), budget (`context.budget`) and prompt.
- **Other signals in the file.** `tokens.totalSum`, `context.peakPromptTokens`,
  `wallSeconds` and the `contextManagement` counts are there for logging and for other cost
  definitions; the advantage above uses the FLOPs only.
