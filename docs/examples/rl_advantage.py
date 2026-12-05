#!/usr/bin/env python3
"""Success-gated efficiency advantage for groups of pi-clm rollouts.

Reads a manifest of rollouts (one JSON object per line) and writes one JSON object per
rollout with its outcome term, its efficiency term and, when the session file is given,
the advantage of every assistant turn. Python standard library only. The definitions are
those of docs/examples/rl-training.md:

    A_out_i = r_i - mean_g(r)                      centred, NOT divided by the group's std
    A_eff_i = clip((c_bar - c_i) / c_bar, -1, 1)   if rollout i solved the task and finished
                                                   cleanly, and at least two rollouts of
                                                   its group did; 0 otherwise
    A[i, t] = A_out_i + w_eff * A_eff_i * m_i[t]   m_i[t] = 1 on context-management turns

c_i is the rollout's cost from its stats file (written from the session by
docs/examples/clm_stats.py): FLOPs with the server's cached tokens (`cost.flops`, the default;
open models with known constants), prefix-match FLOPs (`--cost prefix`, `cost.flopsPrefixMatch`
from a stats file written with `--replay`) or,
with `--cost decoded`, the tokens the model generated (`cost.decodedTokens`, available for
any model). c_bar is the mean over the qualifying rollouts of the group.

Manifest line:
    {"group": "<prompt id>", "reward": 1.0,
     "stats": "<path>.clm-stats.json", "session": "<path>.jsonl"}
`session` is optional; relative paths are resolved against the manifest's directory.

Usage:
    python docs/examples/rl_advantage.py --manifest rollouts.jsonl --out advantages.jsonl
"""
import argparse
import json
import os
import sys
from collections import OrderedDict

MIRROR_NAME = "LIVE_CONTEXT.md"


COST_FIELDS = {"flops": "flops", "prefix": "flopsPrefixMatch", "decoded": "decodedTokens"}


def rollout_cost(stats_path, metric="flops"):
    """(cost, finished cleanly) of one rollout, from its stats file. `metric` is "flops"
    (FLOPs with the server's cached tokens), "prefix" (prefix-match FLOPs, from a stats file
    written with --replay) or "decoded" (tokens the model generated)."""
    with open(stats_path) as f:
        s = json.load(f)
    cost = (s.get("cost") or {}).get(COST_FIELDS[metric])
    clean = s.get("final") is True and cost is not None
    return cost, clean


def group_advantages(rewards, costs, clean, solved=lambda r: r >= 1.0):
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
        mean_cost = sum(costs[i] for i in good) / len(good)
        if mean_cost > 0:
            for i in good:
                a_eff[i] = max(-1.0, min(1.0, (mean_cost - costs[i]) / mean_cost))
    return a_out, a_eff


def context_management_turns(session_path):
    """One flag per assistant message of the session, in order: True when every tool
    call of that message writes or edits the mirror."""
    flags = []
    with open(session_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            message = entry.get("message") or {}
            if entry.get("type") != "message" or message.get("role") != "assistant":
                continue
            calls = [p for p in message.get("content") or []
                     if isinstance(p, dict) and p.get("type") == "toolCall"]
            flags.append(bool(calls) and all(
                c.get("name") in ("write", "edit")
                and str((c.get("arguments") or {}).get("path") or "").endswith(MIRROR_NAME)
                for c in calls))
    return flags


def token_advantage(a_out_i, a_eff_i, is_context_management_turn, w_eff=0.25):
    """Advantage for the response tokens of one turn of rollout i."""
    return a_out_i + (w_eff * a_eff_i if is_context_management_turn else 0.0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", required=True, help="JSONL: group, reward, stats[, session]")
    ap.add_argument("--out", required=True, help="output JSONL, one line per rollout")
    ap.add_argument("--w-eff", type=float, default=0.25, help="weight of the efficiency term (default 0.25)")
    ap.add_argument("--cost", choices=sorted(COST_FIELDS), default="flops",
                    help="cost of a rollout: FLOPs with server-cached tokens (default), prefix-match FLOPs, or decoded (generated) tokens")
    ap.add_argument("--solved-threshold", type=float, default=1.0,
                    help="a rollout solved the task when reward >= this value")
    args = ap.parse_args(argv)

    base = os.path.dirname(os.path.abspath(args.manifest))
    resolve = lambda p: p if os.path.isabs(p) else os.path.join(base, p)
    groups = OrderedDict()
    with open(args.manifest) as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            for key in ("group", "reward", "stats"):
                if key not in row:
                    sys.exit(f"{args.manifest}:{n}: missing field {key!r}")
            groups.setdefault(str(row["group"]), []).append(row)

    solved = lambda r: r >= args.solved_threshold
    n_rollouts = n_clean = n_qualify = n_ranked_groups = n_cm_turns = n_turns = 0
    with open(args.out, "w") as out:
        for gid, rows in groups.items():
            rewards = [float(r["reward"]) for r in rows]
            costs = [rollout_cost(resolve(r["stats"]), args.cost) for r in rows]
            a_out, a_eff = group_advantages(
                rewards, [c[0] for c in costs], [c[1] for c in costs], solved)
            good = [i for i in range(len(rows)) if solved(rewards[i]) and costs[i][1]]
            n_rollouts += len(rows)
            n_clean += sum(1 for c in costs if c[1])
            n_qualify += len(good)
            n_ranked_groups += len(good) >= 2
            for i, row in enumerate(rows):
                rec = {
                    "group": gid,
                    "stats": row["stats"],
                    "reward": rewards[i],
                    "cost": costs[i][0],
                    "cost_metric": args.cost,
                    "clean": costs[i][1],
                    "qualifies": i in good,                 # solved and finished cleanly
                    "a_out": a_out[i],
                    "a_eff": a_eff[i],
                    "advantage_task_turn": token_advantage(a_out[i], a_eff[i], False, args.w_eff),
                    "advantage_context_management_turn": token_advantage(a_out[i], a_eff[i], True, args.w_eff),
                }
                if row.get("session"):
                    flags = context_management_turns(resolve(row["session"]))
                    rec["session"] = row["session"]
                    rec["context_management_turns"] = flags
                    rec["turn_advantages"] = [token_advantage(a_out[i], a_eff[i], m, args.w_eff) for m in flags]
                    n_turns += len(flags)
                    n_cm_turns += sum(flags)
                out.write(json.dumps(rec) + "\n")

    print(f"groups {len(groups)}  rollouts {n_rollouts}  finished cleanly {n_clean}  "
          f"solved and clean {n_qualify}  groups with an efficiency ranking (>= 2 such rollouts) {n_ranked_groups}",
          file=sys.stderr)
    if n_turns:
        print(f"assistant turns {n_turns}  context-management turns {n_cm_turns}", file=sys.stderr)


if __name__ == "__main__":
    main()
