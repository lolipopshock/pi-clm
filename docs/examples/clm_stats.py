#!/usr/bin/env python3
"""Trajectory stats of a pi-clm session, computed after the run from its session file.

With PI_CLM_STATS=on the extension records one small `pi-clm-stats` entry per provider
request, per native compaction and per end of run (docs/configuration.md). This script reads
those entries from a session .jsonl and writes `<session>.clm-stats.json` next to it: the
run's cost in prefix-reuse FLOPs, token counts, peak context, context-management counters and
per-step columns (schema in docs/configuration.md). Python standard library only.

Prefix-reuse FLOPs, as defined in Context Language Models (arXiv:2609.37725, Appendix
"Prefix-Reuse FLOPs Computation"; research code facebookresearch/context-language-models,
clm/clm_harness/flops_metrics/kv_cache_flops.py). At request t the prompt holds P_t tokens,
the model generates G_t, R_t prompt tokens are served from a reused prefix:

    F_t = C_token*(P_t - R_t + G_t) + C_attn*[(P_t^2 - R_t^2)/2 + G_t*P_t + G_t^2/2]

R_t comes from two sources, both computed for every request:
  - server cached tokens: the provider's count of prompt tokens served from its prefix cache
    (`usage.cacheRead`), recorded as `cachedTokens`;
  - prefix match: the longest run of leading prompt units (tool definitions and system fields,
    then each message) shared with an earlier request of the session, measured live by the
    extension and recorded as `reusedTokens`.
The headline (`cost.flops`) follows the research code: the server count when every request
reported one and at least one reported a positive value (Pi's OpenAI-compatible providers turn
a missing count into 0), else the prefix match; `--source` forces either.

A native compaction's summarization call counts as one more model call: prefix-match R = 0,
server R = its reported cached tokens (0 when absent). A compaction without reported usage is
counted in `summaries.withoutUsage` only.

Model constants: `--flops-model auto` (default) picks the preset whose size appears in a
Qwen3.5-or-later model id (`qwen3.6-27b`, `Qwen/Qwen3.8-27B`, `qwen35-9b`); `27b` / `9b` force
one; `--per-token` and `--per-pair` give explicit constants. Without constants, tokens are
counted and FLOPs are null.

Sessions recorded by the earlier live meter (`pi-clm-flops` entries) are read too.
Recorded there, but not in the session file: the time of the last stats write (`updatedAt`,
hence `wallSeconds`) and whether the session was closed; the script uses the time of the last
accounting entry and assumes a closed session. The budget and context window were never in
those sessions: pass `--budget` and `--context-window`.

Usage:
    python docs/examples/clm_stats.py SESSION.jsonl [SESSION.jsonl ...]
    python docs/examples/clm_stats.py --out-dir stats/ sessions/*.jsonl
    python docs/examples/clm_stats.py -o - SESSION.jsonl          # print to stdout
"""
import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone
from decimal import Decimal

STATS_ENTRY = "pi-clm-stats"
LEGACY_FLOPS_ENTRY = "pi-clm-flops"
LEGACY_SUMMARY_ENTRY = "pi-clm-flops-summary"
LIVE_CONTEXT_STATE = "live-context-state"
STATS_FILE_SUFFIX = ".clm-stats.json"

# The research codebase's constants (N_BODY_PARAMS, ATTN_GEOMETRY): C_token = 2 x non-embedding
# parameters, C_attn = 4 x full-attention layers x heads x head dim.
# 27b: Qwen3.5/3.6-27B and later 27B models of that architecture; 9b: Qwen3.5-9B.
FLOPS_PRESETS = {
    "27b": {"perToken": 2 * 24.3532e9, "perAttentionPair": 4 * 16 * 6144},
    "9b": {"perToken": 2 * 6.9196e9, "perAttentionPair": 4 * 8 * 4096},
}


def resolve_constants(config, model_id):
    """Explicit constants, else the named preset, else (auto) the preset named in a
    Qwen3.5-or-later model id; None for any other model."""
    if config["model"] == "off":
        return None
    if config.get("perToken") is not None and config.get("perAttentionPair") is not None:
        return {"perToken": config["perToken"], "perAttentionPair": config["perAttentionPair"], "source": "env"}
    if config["model"] != "auto":
        return dict(FLOPS_PRESETS[config["model"]], source=config["model"])
    model_id = model_id or ""
    if not re.search(r"qwen-?3(?:\.[5-9]|[5-9])", model_id, re.IGNORECASE):
        return None
    for size in FLOPS_PRESETS:
        if re.search(r"(?:^|[^0-9.])" + re.escape(size) + r"(?:$|[^a-z0-9])", model_id, re.IGNORECASE):
            return dict(FLOPS_PRESETS[size], source=size)
    return None


def request_flops(constants, prompt, reused, output):
    """(linear, attention, total) FLOPs of one model call."""
    P = prompt
    R = max(0, min(reused, P))
    G = output
    linear = constants["perToken"] * (P - R + G)
    attention = constants["perAttentionPair"] * ((P * P - R * R) / 2 + G * P + (G * G) / 2)
    return linear, attention, linear + attention


def parse_ms(iso):
    if not isinstance(iso, str):
        return None
    try:
        return round(datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp() * 1000)
    except ValueError:
        return None


def iso_from_ms(ms):
    when = datetime.fromtimestamp(ms / 1000, tz=timezone.utc)
    return when.strftime("%Y-%m-%dT%H:%M:%S.") + "%03dZ" % (ms % 1000)


def read_jsonl(path):
    entries = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # a line cut short by a killed process
    return entries


def active_branch(entries):
    """Header and the entries of the active branch (leaf = last entry), in order."""
    header = next((e for e in entries if e.get("type") == "session"), None)
    body = [e for e in entries if e.get("type") != "session"]
    by_id = {e.get("id"): e for e in body if e.get("id") is not None}
    if not body or body[-1].get("id") is None:
        return header, body
    branch, node, seen = [], body[-1], set()
    while node is not None and node.get("id") not in seen:
        seen.add(node.get("id"))
        branch.append(node)
        node = by_id.get(node.get("parentId"))
    branch.reverse()
    return header, branch


def is_live_context_state(data):
    return (isinstance(data, dict) and data.get("version") == 1 and isinstance(data.get("enabled"), bool)
            and isinstance(data.get("revision"), int) and not isinstance(data.get("revision"), bool))


def edit_counts(states):
    """Model edits, rejections and resets from live-context-state entries; each outcome once."""
    seen = set()
    counts = {"applied": 0, "rejected": 0, "resets": 0, "estimatedTokensRemoved": 0}
    for state in states:
        outcome = state.get("lastOutcome")
        if not outcome:
            continue
        key = (outcome.get("kind"), outcome.get("at"), outcome.get("message"))
        if key in seen:
            continue
        seen.add(key)
        kind = outcome.get("kind")
        if kind == "rejected":
            counts["rejected"] += 1
        elif kind == "reset":
            counts["resets"] += 1
        elif kind == "applied" and (state.get("checkpoint") or {}).get("editTrace"):
            counts["applied"] += 1
            counts["estimatedTokensRemoved"] += (outcome.get("beforeEstimate") or 0) - (outcome.get("afterEstimate") or 0)
    return counts


def events_of(branch):
    """Accounting events of the branch, in order, from `pi-clm-stats` entries and the legacy
    `pi-clm-flops` / `pi-clm-flops-summary` entries."""
    events = []
    for entry in branch:
        if entry.get("type") != "custom":
            continue
        kind, data, at = entry.get("customType"), entry.get("data"), entry.get("timestamp")
        if not isinstance(data, dict):
            continue
        if kind == STATS_ENTRY and data.get("v") == 1:
            events.append(dict(data, _at=at))
        elif kind == LEGACY_FLOPS_ENTRY and isinstance(data.get("promptTokens"), (int, float)) and isinstance(data.get("prefixMatch"), dict):
            served = data.get("serverCached")
            cached = served.get("cachedTokens") if isinstance(served, dict) else None
            if data.get("kind") == "compaction":
                events.append({"kind": "compaction", "model": data.get("model"), "_at": at,
                               "promptTokens": 0 if data.get("withoutUsage") else data["promptTokens"],
                               "outputTokens": data.get("outputTokens", 0), "cachedTokens": cached})
                continue
            stats = data.get("stats") if isinstance(data.get("stats"), dict) else {}
            event = {"kind": "request", "model": data.get("model"), "_at": at, "_legacy": True,
                     "promptTokens": data["promptTokens"], "outputTokens": data.get("outputTokens", 0),
                     "cachedTokens": cached, "reusedTokens": data["prefixMatch"].get("reusedTokens", 0),
                     "sentAt": stats.get("sentAt") or data.get("at")}
            if isinstance(stats.get("latencyMs"), (int, float)):
                event["latencyMs"] = stats["latencyMs"]
            if isinstance(stats.get("reminders"), list):
                event["reminders"] = [r for r in stats["reminders"] if isinstance(r, str)]
            if isinstance(stats.get("guardWithheldRequests"), (int, float)):
                event["guardWithheld"] = stats["guardWithheldRequests"]
            events.append(event)
        elif kind == LEGACY_SUMMARY_ENTRY:
            events.append({"kind": "end", "reason": "agent_end", "_at": at, "_legacy": True,
                           "_unmeasured": data.get("unmeasuredResponses")})
    return events


def empty_totals():
    return {
        "requests": 0, "promptTokens": 0, "outputTokens": 0,
        "prefixReusedTokens": 0, "prefixNewTokens": 0,
        "prefixMatchFlops": 0.0, "prefixMatchLinearFlops": 0.0, "prefixMatchAttentionFlops": 0.0,
        "serverCachedTokens": 0, "serverCachedFlops": 0.0, "serverCachedLinearFlops": 0.0, "serverCachedAttentionFlops": 0.0,
        "serverPositiveRequests": 0, "requestsWithoutFlops": 0,
        "compaction": {"count": 0, "withoutUsage": 0, "promptTokens": 0, "outputTokens": 0,
                       "serverCachedTokens": 0, "prefixMatchFlops": 0.0, "serverCachedFlops": 0.0},
    }


def headline(totals, mode):
    use_server = mode == "server" or (mode == "auto" and totals["serverCachedFlops"] is not None and totals["serverPositiveRequests"] > 0)
    source = "server-cached-tokens" if use_server else "prefix-match"
    if totals["requests"] > 0 and totals["requestsWithoutFlops"] == totals["requests"]:
        return source, None
    return source, totals["serverCachedFlops"] if use_server else totals["prefixMatchFlops"]


def session_stats(path, config, budget=None, context_window=None, steps=True, session_file=None):
    """The stats document of one session file, or None when nothing was recorded."""
    header, branch = active_branch(read_jsonl(path))
    events = events_of(branch)
    legacy = any(e.get("_legacy") for e in events)
    t = empty_totals()
    columns = {k: [] for k in ("kind", "promptTokens", "outputTokens", "prefixReusedTokens", "serverCachedTokens",
                               "flopsPrefixMatch", "flopsServerCached", "latencyMs")}
    last_constants = None
    last_model = None
    failed = 0
    legacy_unmeasured = None
    agent_runs = 0
    final, end_reason = False, None
    started_ms = None
    updated_ms = None
    peak = None  # [prompt, at, total]
    last_prompt = None
    guard = 0
    reminders = {}
    end_info = {}

    def step(kind, prompt, output, reused, cached, prefix_cost, server_cost, latency):
        for key, value in (("kind", kind), ("promptTokens", prompt), ("outputTokens", output), ("prefixReusedTokens", reused),
                           ("serverCachedTokens", cached), ("flopsPrefixMatch", prefix_cost[2] if prefix_cost else None),
                           ("flopsServerCached", server_cost[2] if server_cost else None), ("latencyMs", latency)):
            columns[key].append(value)

    for event in events:
        at_ms = parse_ms(event.get("_at"))
        if at_ms is not None:
            updated_ms = at_ms
        kind = event.get("kind")
        if event.get("model"):
            last_model = event["model"]
        for label in event.get("reminders") or []:
            reminders[label] = reminders.get(label, 0) + 1
        guard += event.get("guardWithheld") or 0
        if kind in ("request", "no-usage"):
            final, end_reason = False, None
            if started_ms is None:
                started_ms = parse_ms(event.get("sentAt"))
        if kind == "no-usage":
            failed += 1
        elif kind == "request":
            prompt, output = event["promptTokens"], max(0, event.get("outputTokens") or 0)
            reused = min(event.get("reusedTokens") or 0, prompt)
            raw_cached = event.get("cachedTokens")
            cached = None if not isinstance(raw_cached, (int, float)) else max(0, min(raw_cached, prompt))
            constants = resolve_constants(config, event.get("model"))
            prefix_cost = request_flops(constants, prompt, reused, output) if constants else None
            server_cost = request_flops(constants, prompt, cached, output) if constants and cached is not None else None
            server_valid = t["serverCachedFlops"] is not None and cached is not None

            def add(total, part):
                return None if total is None or not server_valid else total + (part or 0)
            t["requests"] += 1
            t["promptTokens"] += prompt
            t["outputTokens"] += output
            t["prefixReusedTokens"] += reused
            t["prefixNewTokens"] += prompt - reused
            t["prefixMatchFlops"] += prefix_cost[2] if prefix_cost else 0
            t["prefixMatchLinearFlops"] += prefix_cost[0] if prefix_cost else 0
            t["prefixMatchAttentionFlops"] += prefix_cost[1] if prefix_cost else 0
            t["serverCachedTokens"] = add(t["serverCachedTokens"], cached)
            t["serverCachedFlops"] = add(t["serverCachedFlops"], server_cost[2] if server_cost else None)
            t["serverCachedLinearFlops"] = add(t["serverCachedLinearFlops"], server_cost[0] if server_cost else None)
            t["serverCachedAttentionFlops"] = add(t["serverCachedAttentionFlops"], server_cost[1] if server_cost else None)
            t["serverPositiveRequests"] += 1 if cached is not None and cached > 0 else 0
            t["requestsWithoutFlops"] += 0 if constants else 1
            if constants:
                last_constants = constants
            latency = event.get("latencyMs")
            step("request", prompt, output, reused, cached, prefix_cost, server_cost, latency if isinstance(latency, (int, float)) else None)
            if peak is None:
                peak = [-1, 0, 0]
            if prompt > peak[0]:
                peak[0], peak[1] = prompt, t["requests"]
            peak[2] = max(peak[2], prompt + output)
            last_prompt = prompt
        elif kind == "compaction":
            prompt = event.get("promptTokens") or 0
            if prompt <= 0:
                t["compaction"]["withoutUsage"] += 1
                continue
            output = max(0, event.get("outputTokens") or 0)
            raw_cached = event.get("cachedTokens")
            cached = max(0, min(raw_cached, prompt)) if isinstance(raw_cached, (int, float)) else 0
            constants = resolve_constants(config, event.get("model"))
            prefix_cost = request_flops(constants, prompt, 0, output) if constants else None
            server_cost = request_flops(constants, prompt, cached, output) if constants else None

            def plus(total, part):
                return None if total is None else total + (part or 0)
            t["requests"] += 1
            t["promptTokens"] += prompt
            t["outputTokens"] += output
            t["prefixNewTokens"] += prompt
            t["prefixMatchFlops"] += prefix_cost[2] if prefix_cost else 0
            t["prefixMatchLinearFlops"] += prefix_cost[0] if prefix_cost else 0
            t["prefixMatchAttentionFlops"] += prefix_cost[1] if prefix_cost else 0
            t["serverCachedTokens"] = plus(t["serverCachedTokens"], cached)
            t["serverCachedFlops"] = plus(t["serverCachedFlops"], server_cost[2] if server_cost else None)
            t["serverCachedLinearFlops"] = plus(t["serverCachedLinearFlops"], server_cost[0] if server_cost else None)
            t["serverCachedAttentionFlops"] = plus(t["serverCachedAttentionFlops"], server_cost[1] if server_cost else None)
            t["requestsWithoutFlops"] += 0 if constants else 1
            c = t["compaction"]
            c["count"] += 1
            c["promptTokens"] += prompt
            c["outputTokens"] += output
            c["serverCachedTokens"] += cached
            c["prefixMatchFlops"] += prefix_cost[2] if prefix_cost else 0
            c["serverCachedFlops"] += server_cost[2] if server_cost else 0
            if constants:
                last_constants = constants
            step("summary", prompt, output, 0, cached, prefix_cost, server_cost, None)
        elif kind == "end":
            if event.get("_legacy"):
                legacy_unmeasured = event.get("_unmeasured")
            else:
                end_info = event
            if event.get("reason") == "agent_end":
                agent_runs += 1
                final, end_reason = True, "agent_end"
            elif not final:
                final, end_reason = True, "session_shutdown"

    if legacy:
        # The live meter kept failed responses only in its run summaries, and never recorded a
        # session close: assume the session was closed after its last event.
        if isinstance(legacy_unmeasured, int):
            failed = max(failed, legacy_unmeasured)
        if not final:
            final, end_reason = True, "session_shutdown"
    if t["requests"] == 0 and failed == 0 and t["compaction"]["withoutUsage"] == 0:
        return None

    source, flops = headline(t, config["source"])
    no_flops = t["requests"] == 0 or t["requestsWithoutFlops"] == t["requests"]
    reused_sum = t["serverCachedTokens"] if source == "server-cached-tokens" else t["prefixReusedTokens"]
    model_label = end_info.get("model")
    if not model_label:
        change = next((e for e in reversed(branch) if e.get("type") == "model_change" and e.get("modelId")), None)
        if change:
            model_label = "%s/%s" % (change["provider"], change["modelId"]) if change.get("provider") else change["modelId"]
    edits = edit_counts([e["data"] for e in branch if e.get("type") == "custom"
                         and e.get("customType") == LIVE_CONTEXT_STATE and is_live_context_state(e.get("data"))])
    budget_value = end_info.get("budget", budget)
    window_value = end_info.get("contextWindow", context_window)
    document = {
        "schemaVersion": 1,
        "final": final,
        "endReason": end_reason,
        "agentRuns": agent_runs,
        "sessionId": (header or {}).get("id"),
        "sessionFile": session_file if session_file is not None else os.path.abspath(path),
        "model": model_label or last_model,
        "startedAt": iso_from_ms(started_ms) if started_ms is not None else None,
        "updatedAt": iso_from_ms(updated_ms) if updated_ms is not None else None,
        "wallSeconds": max(0, updated_ms - started_ms) / 1000 if started_ms is not None and updated_ms is not None else None,
        "cost": {
            "flops": None if no_flops else flops,
            "flopsSource": source,
            "flopsPrefixMatch": None if no_flops else t["prefixMatchFlops"],
            "flopsServerCached": None if no_flops else t["serverCachedFlops"],
            # Tokens the model generated (provider output counts, reasoning included) over all
            # model calls, compaction summaries included; prompt input such as system and user
            # text and tool results is not counted. Needs no model constants.
            "decodedTokens": t["outputTokens"],
            "constants": last_constants,
        },
        "tokens": {
            "requests": t["requests"] - t["compaction"]["count"],
            "modelCalls": t["requests"],
            "failedRequests": failed,
            "promptSum": t["promptTokens"],
            "outputSum": t["outputTokens"],
            "totalSum": t["promptTokens"] + t["outputTokens"],
            "reusedSum": reused_sum,
            "prefilledSum": None if reused_sum is None else t["promptTokens"] - reused_sum,
            "prefixReusedSum": t["prefixReusedTokens"],
            "serverCachedSum": t["serverCachedTokens"],
        },
        "context": {
            "budget": budget_value,
            "contextWindow": window_value,
            "peakPromptTokens": peak[0] if peak else None,
            "peakAtRequest": peak[1] if peak else None,
            "peakTotalTokens": peak[2] if peak else None,
            "lastPromptTokens": last_prompt,
        },
        "summaries": {
            "count": t["compaction"]["count"],
            "promptTokens": t["compaction"]["promptTokens"],
            "outputTokens": t["compaction"]["outputTokens"],
            "flopsPrefixMatch": None if no_flops else t["compaction"]["prefixMatchFlops"],
            "flopsServerCached": None if no_flops else t["compaction"]["serverCachedFlops"],
            "withoutUsage": t["compaction"]["withoutUsage"],
        },
        "contextManagement": {
            "editsApplied": edits["applied"],
            "editsRejected": edits["rejected"],
            "resets": edits["resets"],
            "estimatedTokensRemovedByEdits": edits["estimatedTokensRemoved"],
            "guardWithheldRequests": guard,
            "reminders": reminders,
        },
    }
    if steps:
        document["steps"] = columns
    return document


def plain(value):
    """Integral floats as integers, as JavaScript prints them."""
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e21:
        return int(Decimal(repr(value)))  # shortest round-trip digits: 2.1e17 prints 210000000000000000
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [plain(v) for v in value]
    return value


def default_output(path):
    root, _ = os.path.splitext(path)
    return root + STATS_FILE_SUFFIX


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("sessions", nargs="+", help="session .jsonl files")
    out = parser.add_mutually_exclusive_group()
    out.add_argument("-o", "--out", help="output path for a single session ('-' for stdout); default: next to the session")
    out.add_argument("--out-dir", help="write <session name>.clm-stats.json into this directory")
    parser.add_argument("--flops-model", default="auto", choices=["auto", "off", *FLOPS_PRESETS], help="model constants (default: auto from the model id)")
    parser.add_argument("--per-token", type=float, help="explicit C_token (with --per-pair)")
    parser.add_argument("--per-pair", type=float, help="explicit C_attn (with --per-token)")
    parser.add_argument("--source", default="auto", choices=["auto", "server", "prefix"], help="headline reuse source (default: auto)")
    parser.add_argument("--budget", type=int, help="context budget, for sessions that did not record one")
    parser.add_argument("--context-window", type=int, help="context window, for sessions that did not record one")
    parser.add_argument("--no-steps", action="store_true", help="omit the per-step columns")
    args = parser.parse_args(argv)
    if (args.per_token is None) != (args.per_pair is None):
        parser.error("--per-token and --per-pair must be given together")
    if args.out and len(args.sessions) > 1:
        parser.error("-o takes a single session; use --out-dir")
    config = {"model": args.flops_model, "perToken": args.per_token, "perAttentionPair": args.per_pair, "source": args.source}
    status = 0
    for path in args.sessions:
        document = session_stats(path, config, args.budget, args.context_window, steps=not args.no_steps)
        if document is None:
            print("%s: no pi-clm accounting entries (run with PI_CLM_STATS=on)" % path, file=sys.stderr)
            status = 1
            continue
        text = json.dumps(plain(document), separators=(",", ":"), ensure_ascii=False) + "\n"
        if args.out == "-":
            sys.stdout.write(text)
            continue
        target = args.out or (os.path.join(args.out_dir, os.path.basename(default_output(path))) if args.out_dir else default_output(path))
        os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
        temporary = "%s.%d.tmp" % (target, os.getpid())
        with open(temporary, "w") as f:
            f.write(text)
        os.replace(temporary, target)
    return status


if __name__ == "__main__":
    sys.exit(main())
