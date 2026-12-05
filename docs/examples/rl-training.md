# Using pi-clm rollouts for RL training

pi-clm can serve as the rollout harness for reinforcement learning of context management:
the model edits its own context through the mirror, and every rollout's session file holds
Pi's usage counts of each model call. After the run,
[`docs/examples/clm_stats.py`](clm_stats.py) turns them into the stats file, so a
trainer reads two files.

| file | what the trainer takes from it |
|------|--------------------------------|
| `<session>.jsonl` | the trajectory: every request, response and tool result, and which turns edited the mirror |
| `<session>.clm-stats.json` | the cost of the trajectory, computed from the session file: decoded tokens, FLOPs, tokens, peak context, how the run ended ([fields](clm-stats.md#trajectory-stats-file)) |

The task reward comes from your own grader; pi-clm does not know whether a rollout solved the
task. This page shows how to combine that reward with the cost in the stats file into the
**success-gated efficiency advantage** of
[Context Language Models](https://arxiv.org/abs/2609.37725) (section "Reinforcement Learning
for CLMs"; training patches in the
[research codebase](https://github.com/facebookresearch/context-language-models/tree/main/clm/clm_rl)).

## 1. Collect rollouts

Sample a group of rollouts per prompt, as in GRPO: same task, same model, same budget and
the same pi-clm settings, one session directory per rollout, with `"stats": "on"` (for
prefix-match FLOPs, below). After the rollouts, write the stats files next to the session files:

```bash
python docs/examples/clm_stats.py runs/*/*.jsonl
```

| option | why |
|--------|-----|
| `--flops-model 27b` / `9b`, or `--per-token` + `--per-pair` | a served model whose id does not name a preset gets token counts but `cost.flops: null` |
| `--no-steps` (optional) | drops the per-step columns when only the totals are read |

`cost.flops` takes the reused prefix from the server's cached-token count, so it also
reflects what else the server holds: the rollouts of a group start from the same prompt, so
the one that reaches the server first pays for the shared prefix and the others can get it
from the cache, and eviction under load changes the count again. That is the right number for
measuring a deployment, and noise for ranking rollouts within a group. **For ranking, use
prefix-match FLOPs** (`cost.flopsPrefixMatch`): they depend only on the rollout's own requests.
Run the rollouts with `"stats": "on"` in the settings file (or `PI_CLM_STATS=on`), and
`clm_stats.py` takes them from pi-clm's records. For rollouts run without it, rebuild them
from the session file with [`clm_replay.ts`](clm_replay.ts):

```bash
node --import tsx docs/examples/clm_replay.ts runs/q17_a.jsonl > runs/q17_a.replay.jsonl
python docs/examples/clm_stats.py --replay runs/q17_a.replay.jsonl runs/q17_a.jsonl
```

`rl_advantage.py --cost prefix` uses them.

`cost.decodedTokens` is the tokens the model generated over all model calls, with system and
user input and tool results not counted. It depends only on the rollout's own calls and needs
no FLOP constants, so it also works for a hosted model. `rl_advantage.py --cost decoded` uses
it (section 4). It charges a run for every edit of the context but does not credit the edit's
payoff, the smaller prompts after it (in one pilot, half of all decoded tokens were spent in
turns that only wrote the mirror), so it works against eliciting context management: prefer
FLOPs when the model's constants are known.

The cost covers every model call of the rollout, including the turns that edit the context
and Pi's own compaction summaries. An edit is therefore only rewarded when it saves more
compute afterwards than the edit and the re-prefill after it cost.

## 2. Success and a clean finish

A rollout enters the efficiency term only if it **solved the task** (your grader) **and
finished cleanly**:

- `final` is `true`: the last model reply stopped normally (`endReason: "stop"`), so the run
  ended with a final answer. A run that died on an error, was aborted or was killed after a
  tool call has `final: false`; its cost is the cost so far, not the cost of a finished run.
- the chosen cost (`cost.flops`, `cost.flopsPrefixMatch` with `--cost prefix`, or `cost.decodedTokens` with `--cost decoded`) is a number (not `null`).

## 3. The advantage

For a group *g* with rollouts *i*, rewards *r_i* and costs *c_i* (FLOPs or decoded tokens), let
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

## 4. Script

[`docs/examples/rl_advantage.py`](rl_advantage.py) computes all of the above from
the stats files of `clm_stats.py`. Python, standard library only.

Write one line per rollout into a manifest; rollouts with the same `group` are the rollouts
of one prompt, and `reward` comes from your grader:

```json
{"group": "q17", "reward": 1.0, "stats": "runs/q17_a.clm-stats.json", "session": "runs/q17_a.jsonl"}
{"group": "q17", "reward": 0.0, "stats": "runs/q17_b.clm-stats.json", "session": "runs/q17_b.jsonl"}
```

```bash
python docs/examples/rl_advantage.py --manifest rollouts.jsonl --out advantages.jsonl
```

Options: `--cost` (`flops`, the default, uses `cost.flops`; `prefix` uses `cost.flopsPrefixMatch`; `decoded` uses
`cost.decodedTokens`), `--w-eff` (default 0.25) and `--solved-threshold` (default 1.0; a rollout solved
the task when its reward is at least this value). Relative paths are read from the
manifest's directory. A summary line with the number of groups, clean rollouts and groups
that have an efficiency ranking goes to stderr.

Each output line describes one rollout:

| Field | Meaning |
| --- | --- |
| `cost`, `cost_metric` | the rollout's cost (`cost.flops`, `cost.flopsPrefixMatch` or `cost.decodedTokens`) and which one (`flops` / `prefix` / `decoded`) |
| `clean` | the clean-finish check of section 2 |
| `qualifies` | solved and clean, i.e. the rollout is in G⁺ |
| `a_out`, `a_eff` | the two terms of section 3 |
| `advantage_task_turn` | advantage of a turn that is not a context-management turn (`a_out`) |
| `advantage_context_management_turn` | advantage of a context-management turn (`a_out + w_eff * a_eff`) |
| `context_management_turns` | with `session`: one flag per assistant message, in order |
| `turn_advantages` | with `session`: the advantage of each assistant message, in order |

In a headless rollout the per-turn lists have one entry per model request, in the same
order as the `steps` arrays of the stats file.

The four functions can also be imported:

```python
from rl_advantage import rollout_cost, group_advantages, context_management_turns, token_advantage

costs = [rollout_cost(p) for p in stats_paths]          # or rollout_cost(p, "decoded")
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
