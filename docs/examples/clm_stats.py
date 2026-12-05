#!/usr/bin/env python3
"""Trajectory stats of a pi session, computed after the run from its session file alone.

Pi stores the provider's usage on every assistant message (prompt input, cache read, cache
write, output) and the usage of its compaction's summary call on the compaction entry. This
script reads those from a session .jsonl and writes `<session>.clm-stats.json` next to it: the
run's cost in decoded tokens and, for models with known constants, FLOPs, plus token counts,
peak context, pi-clm's context-management counters and per-step columns (schema in
docs/examples/clm-stats.md). Python standard library only. Everything except the prefix-match
figure comes from what Pi stores anyway.

FLOPs, as defined in Context Language Models (arXiv:2609.37725, Appendix "Prefix-Reuse FLOPs
Computation"; research code facebookresearch/context-language-models,
clm/clm_harness/flops_metrics/kv_cache_flops.py). At model call t the prompt holds P_t tokens,
the model generates G_t, R_t prompt tokens are served from a reused prefix:

    F_t = C_token*(P_t - R_t + G_t) + C_attn*[(P_t^2 - R_t^2)/2 + G_t*P_t + G_t^2/2]

R_t is the server's count of prompt tokens served from its prefix cache (`usage.cacheRead`).
A provider that does not report it gives R_t = 0 (Pi's OpenAI-compatible providers turn a
missing count into 0), so FLOPs are then an upper bound; `cachedPositiveCalls` in the output
says whether any call reported a hit.

Model calls are the assistant messages that reported a prompt size, plus Pi's compaction
summaries with usage. An assistant message without a prompt size (provider error,
context-length error, abort) counts as a failed request. A compaction entry without usage is
counted in `summaries.withoutUsage` only.

Model constants: `--flops-model auto` (default) picks the preset whose size appears in a
Qwen3.5-or-later model id (`qwen3.6-27b`, `Qwen/Qwen3.8-27B`, `qwen35-9b`); `27b` / `9b` force
one; `--per-token` and `--per-pair` give explicit constants. Without constants (closed models),
tokens are counted and FLOPs are null; `cost.decodedTokens` needs no constants.

Prefix-match FLOPs: the research code's other source of R, the longest prefix a request
shares with an earlier request of the session. It needs the requests as sent. pi-clm records it
per request when `"stats": "on"` is set (docs/configuration.md); for a session recorded without
it, docs/examples/clm_replay.ts rebuilds the requests from the session file with pi-clm's own
code, and `--replay` passes its output. Either way the output gains `cost.flopsPrefixMatch` and
`prefixMatch` (with its `source`). Unlike the server's
count it does not depend on what else the server cached, so it ranks the rollouts of a group
fairly (docs/examples/rl-training.md).

Not in the session file, so not in the output: the latency of each request (unless pi-clm
recorded it with `"stats": "on"`), the reminders pi-clm sent, and the budget and context window (pass `--budget` and
`--context-window` to include them).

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

STATS_ENTRY = "pi-clm-stats"
LIVE_CONTEXT_COMPACTION = "live-context-compaction"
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
        return {"perToken": config["perToken"], "perAttentionPair": config["perAttentionPair"], "source": "explicit"}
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


def parse_ms(value):
    """Milliseconds from an ISO string or a number of milliseconds."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return round(value)
    if not isinstance(value, str):
        return None
    try:
        return round(datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp() * 1000)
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


def auto_compaction_counts(branch):
    """At Pi's threshold: how often pi-clm asked the model to compact, how often it then did (an
    edit accepted after the request, before Pi's compaction), how often Pi's summary ran
    instead, and how often a Pi compaction failed (any trigger)."""
    counts = {"requested": 0, "doneByModel": 0, "piFallback": 0, "piFailed": 0}
    pending_revision = None
    for e in branch:
        if e.get("type") != "custom":
            continue
        data = e.get("data")
        if e.get("customType") == LIVE_CONTEXT_COMPACTION and isinstance(data, dict) and data.get("version") == 1:
            if data.get("kind") == "clm-compact":
                counts["requested"] += 1
                pending_revision = data.get("revision") if isinstance(data.get("revision"), int) else -1
            elif data.get("kind") == "pi-compaction":
                counts["piFallback"] += 1
                pending_revision = None
            elif data.get("kind") == "pi-compaction-failed":
                counts["piFailed"] += 1
        elif (pending_revision is not None and e.get("customType") == LIVE_CONTEXT_STATE and is_live_context_state(data)
              and (data.get("lastOutcome") or {}).get("kind") == "applied" and data["revision"] > pending_revision):
            counts["doneByModel"] += 1
            pending_revision = None
    return counts


def count(value):
    return max(0, value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0


def usage_counts(usage):
    """(prompt, output, cached) of a Pi usage object; prompt = input + cache read + cache write."""
    if not isinstance(usage, dict):
        return 0, 0, 0
    cached = count(usage.get("cacheRead"))
    prompt = count(usage.get("input")) + cached + count(usage.get("cacheWrite"))
    return prompt, count(usage.get("output")), min(cached, prompt)


def model_calls(branch):
    """The branch's model calls, in order: assistant messages and compaction summaries."""
    calls = []
    for entry in branch:
        kind = entry.get("type")
        if kind == "message" and isinstance(entry.get("message"), dict) and entry["message"].get("role") == "assistant":
            message = entry["message"]
            prompt, output, cached = usage_counts(message.get("usage"))
            model = message.get("model")
            if model and message.get("provider"):
                model = "%s/%s" % (message["provider"], model)
            calls.append({"kind": "request" if prompt > 0 else "failed", "prompt": prompt, "output": output, "entryId": entry.get("id"),
                          "cached": cached, "model": model, "stopReason": message.get("stopReason"),
                          "timestamp": message.get("timestamp"), "at": parse_ms(message.get("timestamp")) or parse_ms(entry.get("timestamp"))})
        elif kind == "compaction":
            prompt, output, cached = usage_counts(entry.get("usage"))
            calls.append({"kind": "summary" if prompt > 0 else "summary-without-usage", "prompt": prompt,
                          "output": output, "cached": cached, "model": None, "at": parse_ms(entry.get("timestamp"))})
    return calls


def recorded_requests(branch, calls):
    """Per assistant message (by entry id): the reused prefix pi-clm recorded live (`"stats": "on"`),
    or None when the session has no such records.

    Version 2 entries name their reply by its timestamp (`replyAt`); a reply without a matching
    entry counts as missing. Version 1 entries (one per reply, in order) are matched by order,
    and only when their count equals the number of replies."""
    entries = [e["data"] for e in branch if e.get("type") == "custom" and e.get("customType") == STATS_ENTRY
               and isinstance(e.get("data"), dict) and e["data"].get("v") in (1, 2) and e["data"].get("kind") in ("request", "no-usage")]
    if not entries:
        return None
    replies = [c for c in calls if c["kind"] in ("request", "failed")]
    if all(entry.get("v") == 2 and entry.get("replyAt") is not None for entry in entries):
        by_time = {}
        for entry in entries:
            by_time.setdefault(entry["replyAt"], []).append(entry)
        matched = {}
        for reply in replies:
            queue = by_time.get(reply.get("timestamp"))
            if queue:
                matched[reply["entryId"]] = queue.pop(0)
        return matched
    if len(entries) != len(replies):
        return {}
    return {reply["entryId"]: entry for reply, entry in zip(replies, entries)}


def read_replay(path):
    """Per assistant message (by entry id): the reused prefix and projection status from
    clm_replay.ts's output."""
    return {line["entryId"]: line for line in read_jsonl(path) if line.get("kind") == "request"}


def session_stats(path, config, budget=None, context_window=None, steps=True, session_file=None, replay=None):
    """The stats document of one session file, or None when it holds no model call. `replay`
    is the path of clm_replay.ts's output for it, for the prefix-match FLOPs."""
    header, branch = active_branch(read_jsonl(path))
    calls = model_calls(branch)
    if not calls:
        return None
    # The reused prefix: from --replay when given, else as recorded live, else not computed.
    recorded = recorded_requests(branch, calls)
    rebuilt = read_replay(replay) if replay else recorded
    prefix_source = "replay" if replay else ("recorded" if recorded is not None else None)
    prefix = {"reused": 0, "flops": 0.0, "missing": 0, "inexact": 0}
    columns = {k: [] for k in ("kind", "promptTokens", "outputTokens", "cachedTokens", "flops")}
    if rebuilt is not None:
        columns.update(prefixReusedTokens=[], flopsPrefixMatch=[])
    totals = {"prompt": 0, "output": 0, "cached": 0, "flops": 0.0, "linear": 0.0, "attention": 0.0,
              "calls": 0, "withoutFlops": 0, "cachedPositive": 0}
    summaries = {"count": 0, "promptTokens": 0, "outputTokens": 0, "cachedTokens": 0, "flops": 0.0, "withoutUsage": 0}
    failed = 0
    peak = None  # [prompt, request number, prompt + output]
    requests = 0
    last_prompt = None
    last_model = None
    last_constants = None
    for call in calls:
        if call["kind"] == "failed":
            failed += 1
            continue
        if call["kind"] == "summary-without-usage":
            summaries["withoutUsage"] += 1
            continue
        if call["model"]:
            last_model = call["model"]
        # A summary call is made with the session's model.
        constants = resolve_constants(config, call["model"] or last_model)
        cost = request_flops(constants, call["prompt"], call["cached"], call["output"]) if constants else None
        totals["calls"] += 1
        totals["prompt"] += call["prompt"]
        totals["output"] += call["output"]
        totals["cached"] += call["cached"]
        totals["cachedPositive"] += 1 if call["cached"] > 0 else 0
        if cost:
            last_constants = constants
            totals["linear"] += cost[0]
            totals["attention"] += cost[1]
            totals["flops"] += cost[2]
        else:
            totals["withoutFlops"] += 1
        for key, value in (("kind", call["kind"]), ("promptTokens", call["prompt"]), ("outputTokens", call["output"]),
                           ("cachedTokens", call["cached"]), ("flops", cost[2] if cost else None)):
            columns[key].append(value)
        if rebuilt is not None:
            # A summary prompt is a different prompt: no reused prefix.
            line = rebuilt.get(call.get("entryId")) if call["kind"] == "request" else None
            if call["kind"] == "request" and (line is None or not isinstance(line.get("reusedTokens"), (int, float))):
                prefix["missing"] += 1
            if line is not None and line.get("projection") == "invalid" or (line or {}).get("unverified"):
                prefix["inexact"] += 1
            reused = min(count((line or {}).get("reusedTokens")), call["prompt"])
            prefix_cost = request_flops(constants, call["prompt"], reused, call["output"]) if constants else None
            prefix["reused"] += reused
            prefix["flops"] += prefix_cost[2] if prefix_cost else 0
            columns["prefixReusedTokens"].append(reused)
            columns["flopsPrefixMatch"].append(prefix_cost[2] if prefix_cost else None)
        if call["kind"] == "summary":
            summaries["count"] += 1
            summaries["promptTokens"] += call["prompt"]
            summaries["outputTokens"] += call["output"]
            summaries["cachedTokens"] += call["cached"]
            summaries["flops"] += cost[2] if cost else 0
            continue
        requests += 1
        if peak is None or call["prompt"] > peak[0]:
            peak = [call["prompt"], requests, peak[2] if peak else 0]
        peak[2] = max(peak[2], call["prompt"] + call["output"])
        last_prompt = call["prompt"]

    no_flops = totals["calls"] == 0 or totals["withoutFlops"] == totals["calls"]
    last_assistant = next((c for c in reversed(calls) if c["kind"] in ("request", "failed")), None)
    end_reason = last_assistant["stopReason"] if last_assistant else None
    times = [c["at"] for c in calls if c["at"] is not None]
    first_message = next((e for e in branch if e.get("type") == "message"), None)
    started_ms = None
    if first_message:
        started_ms = parse_ms((first_message.get("message") or {}).get("timestamp"))
        started_ms = started_ms if started_ms is not None else parse_ms(first_message.get("timestamp"))
    started_ms = started_ms if started_ms is not None else (min(times) if times else None)
    updated_ms = max(times) if times else None
    model_label = last_model
    if not model_label:
        change = next((e for e in reversed(branch) if e.get("type") == "model_change" and e.get("modelId")), None)
        if change:
            model_label = "%s/%s" % (change["provider"], change["modelId"]) if change.get("provider") else change["modelId"]
    edits = edit_counts([e["data"] for e in branch if e.get("type") == "custom"
                         and e.get("customType") == LIVE_CONTEXT_STATE and is_live_context_state(e.get("data"))])
    document = {
        "schemaVersion": 2,
        # The run ended with a final answer: its last model reply stopped normally.
        "final": end_reason == "stop",
        "endReason": end_reason,
        "sessionId": (header or {}).get("id"),
        "sessionFile": session_file if session_file is not None else os.path.abspath(path),
        "model": model_label,
        "startedAt": iso_from_ms(started_ms) if started_ms is not None else None,
        "updatedAt": iso_from_ms(updated_ms) if updated_ms is not None else None,
        "wallSeconds": max(0, updated_ms - started_ms) / 1000 if started_ms is not None and updated_ms is not None else None,
        "cost": {
            # Server-cached-tokens FLOPs over all model calls, compaction summaries included.
            "flops": None if no_flops else totals["flops"],
            "flopsLinear": None if no_flops else totals["linear"],
            "flopsAttention": None if no_flops else totals["attention"],
            # Tokens the model generated (provider output counts, reasoning included) over all
            # model calls, compaction summaries included. Needs no model constants.
            "decodedTokens": totals["output"],
            "constants": last_constants,
            "cachedPositiveCalls": totals["cachedPositive"],
        },
        "tokens": {
            "requests": requests,
            "modelCalls": totals["calls"],
            "failedRequests": failed,
            "promptSum": totals["prompt"],
            "outputSum": totals["output"],
            "totalSum": totals["prompt"] + totals["output"],
            "cachedSum": totals["cached"],
            "prefilledSum": totals["prompt"] - totals["cached"],
        },
        "context": {
            "budget": budget,
            "contextWindow": context_window,
            "peakPromptTokens": peak[0] if peak else None,
            "peakAtRequest": peak[1] if peak else None,
            "peakTotalTokens": peak[2] if peak else None,
            "lastPromptTokens": last_prompt,
        },
        "summaries": {
            "count": summaries["count"],
            "promptTokens": summaries["promptTokens"],
            "outputTokens": summaries["outputTokens"],
            "cachedTokens": summaries["cachedTokens"],
            "flops": None if no_flops else summaries["flops"],
            "withoutUsage": summaries["withoutUsage"],
        },
        "contextManagement": {
            "editsApplied": edits["applied"],
            "editsRejected": edits["rejected"],
            "resets": edits["resets"],
            "estimatedTokensRemovedByEdits": edits["estimatedTokensRemoved"],
            "autoCompactions": auto_compaction_counts(branch),
        },
    }
    if recorded is not None:
        latencies = [r["latencyMs"] for r in recorded.values() if isinstance(r.get("latencyMs"), (int, float))]
        document["latency"] = {"requests": len(latencies), "sumMs": sum(latencies),
                               "maxMs": max(latencies) if latencies else None}
    if rebuilt is not None:
        document["cost"]["flopsPrefixMatch"] = None if no_flops else prefix["flops"]
        document["prefixMatch"] = {
            "source": prefix_source,
            "reusedSum": prefix["reused"],
            # Requests the replay had no line for (count as no reuse), and requests whose
            # rebuild it marked invalid or unverified.
            "missingRequests": prefix["missing"],
            "inexactRequests": prefix["inexact"],
        }
    if steps:
        document["steps"] = columns
    return document


def default_output(path):
    base = path[:-len(".jsonl")] if path.endswith(".jsonl") else path
    return base + STATS_FILE_SUFFIX


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("sessions", nargs="+", help="session .jsonl files")
    out = parser.add_mutually_exclusive_group()
    out.add_argument("-o", "--out", help="output path for a single session ('-' for stdout); default: next to the session")
    out.add_argument("--out-dir", help="write <session name>.clm-stats.json into this directory")
    parser.add_argument("--flops-model", default="auto", choices=["auto", "off", *FLOPS_PRESETS], help="model constants (default: auto from the model id)")
    parser.add_argument("--per-token", type=float, help="explicit C_token (with --per-pair)")
    parser.add_argument("--per-pair", type=float, help="explicit C_attn (with --per-token)")
    parser.add_argument("--budget", type=int, help="context budget, recorded in the output as given")
    parser.add_argument("--context-window", type=int, help="context window, recorded in the output as given")
    parser.add_argument("--no-steps", action="store_true", help="omit the per-step columns")
    parser.add_argument("--replay", help="clm_replay.ts output for the (single) session: adds prefix-match FLOPs for a session recorded without \"stats\": \"on\" (backward compatibility; may be removed)")
    args = parser.parse_args(argv)
    if (args.per_token is None) != (args.per_pair is None):
        parser.error("--per-token and --per-pair go together")
    if args.out and len(args.sessions) > 1:
        parser.error("-o takes a single session; use --out-dir for several")
    if args.replay and len(args.sessions) > 1:
        parser.error("--replay takes a single session")
    config = {"model": args.flops_model, "perToken": args.per_token, "perAttentionPair": args.per_pair}
    status = 0
    for path in args.sessions:
        document = session_stats(path, config, budget=args.budget, context_window=args.context_window, steps=not args.no_steps,
                                 replay=args.replay)
        if document is None:
            print("%s: no model calls in this session" % path, file=sys.stderr)
            status = 1
            continue
        text = json.dumps(document, indent=2) + "\n"
        if args.out == "-":
            sys.stdout.write(text)
            continue
        target = args.out or (os.path.join(args.out_dir, os.path.basename(default_output(path))) if args.out_dir else default_output(path))
        with open(target, "w") as f:
            f.write(text)
    return status


if __name__ == "__main__":
    sys.exit(main())
