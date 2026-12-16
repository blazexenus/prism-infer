#!/usr/bin/env python3
"""Standalone zero-dependency real-model evaluation harness for `prism` HTTP server.

Suites:
  - niah: Needle-In-A-Haystack sweep across context lengths and 10%/50%/90% depths.
  - multi-turn: Mooncake-style N-turn growing session + shared-prefix multi-tenant replay.
  - kv-drift: Deterministic greedy completion regression comparison against a baseline JSON.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import http.client
import json
from pathlib import Path
import statistics
import sys
import time
import tomllib
import urllib.parse

DEFAULT_SUITES = "niah,multi-turn,kv-drift"
DEFAULT_CONTEXT_LENS = "1024,4096,16384,32768"
DEFAULT_DEPTHS = (0.1, 0.5, 0.9)
VALID_SUITES = ("niah", "multi-turn", "kv-drift")

HAYSTACK_SENTENCES = (
    "Local inference engines schedule attention blocks across heterogeneous accelerators.",
    "Continuous batching balances prefill latency and decode token throughput under load.",
    "Radix prefix trees reuse invariant system prompts and shared conversational history.",
    "Memory bandwidth constraints shape autoregressive generation speed for large models.",
    "Deterministic greedy decoding aids regression detection across quantization kernels.",
)

KV_DRIFT_PROMPTS: list[dict[str, str]] = [
    {"id": "arith_exact", "prompt": "Compute 23 * 19 + 7. Reply with only the integer result."},
    {"id": "list_order", "prompt": "List the first five prime numbers separated by commas, nothing else."},
    {
        "id": "json_extract",
        "prompt": 'Extract name and port as compact JSON from: "Service prism-gw listens on port 18100." Output only JSON.',
    },
    {
        "id": "prefix_summary",
        "prompt": "In one concise sentence, explain why KV cache reuse reduces TTFT for multi-turn chat workloads.",
    },
]


class EvalHttpError(RuntimeError):
    """Structured HTTP or transport error from the target `prism` server."""

    def __init__(self, status: int, code: str | None, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


def default_base_url() -> str:
    cfg_path = Path(__file__).resolve().parents[1] / "config" / "engine.example.toml"
    listen = "127.0.0.1:18100"
    if cfg_path.is_file():
        cfg = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
        raw_listen = str(cfg.get("server", {}).get("listen") or "").strip()
        if raw_listen:
            listen = raw_listen
    return listen if listen.startswith(("http://", "https://")) else urllib.parse.urlunsplit(("http", listen, "", "", ""))


def parse_csv_ints(raw: str, flag_name: str) -> list[int]:
    items: list[int] = []
    for part in raw.split(","):
        text = part.strip()
        if not text:
            raise ValueError(f"{flag_name} contains an empty entry")
        val = int(text)
        if val <= 0:
            raise ValueError(f"{flag_name} entries must be positive integers, got {val}")
        items.append(val)
    if not items:
        raise ValueError(f"{flag_name} cannot be empty")
    return items


def parse_suites(raw: str) -> list[str]:
    suites: list[str] = []
    for part in raw.split(","):
        name = part.strip().lower()
        if not name:
            continue
        if name not in VALID_SUITES:
            raise ValueError(f"unknown suite '{name}' (expected subset of: {', '.join(VALID_SUITES)})")
        if name not in suites:
            suites.append(name)
    if not suites:
        raise ValueError("--suites must select at least one suite")
    return suites


def build_base_url(raw_url: str) -> tuple[str, str, int, str]:
    parsed = urllib.parse.urlsplit(raw_url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"invalid --base-url '{raw_url}'")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    return parsed.scheme, parsed.hostname, port, parsed.path.rstrip("/")


def stream_chat_completion(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    timeout: float,
    api_key: str | None = None,
    cache_salt: str | None = None,
    no_disk_cache: bool = False,
) -> dict[str, object]:
    scheme, host, port, prefix = build_base_url(base_url)
    conn_cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(host, port, timeout=timeout)
    headers: dict[str, str] = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if cache_salt:
        headers["X-Prism-Cache-Salt"] = cache_salt
    if no_disk_cache:
        headers["X-Prism-No-Disk-Cache"] = "true"

    body_bytes = json.dumps(
        {
            "model": model,
            "messages": messages,
            "stream": True,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "enable_thinking": False,
            "seed": 7,
            "repetition_penalty": 1.0,
            "stream_options": {"include_usage": True},
        }
    ).encode("utf-8")

    try:
        started = time.perf_counter()
        conn.request("POST", f"{prefix}/v1/chat/completions", body=body_bytes, headers=headers)
        resp = conn.getresponse()
        if resp.status != 200:
            raw_err = resp.read()
            err_code: str | None = None
            err_msg = raw_err.decode("utf-8", errors="replace").strip()[:400]
            try:
                err_obj = json.loads(raw_err)
                if isinstance(err_obj, dict) and isinstance(err_obj.get("error"), dict):
                    err_code = err_obj["error"].get("code")
                    err_msg = str(err_obj["error"].get("message") or err_msg)
            except json.JSONDecodeError:
                pass
            raise EvalHttpError(resp.status, err_code, f"HTTP {resp.status}: {err_msg}")

        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        prompt_tokens = 0
        completion_tokens = 0
        cached_tokens = 0
        ttft_ms: float | None = None
        event_name: str | None = None
        data_lines: list[str] = []

        def process_event(ev: str | None, lines: list[str]) -> bool:
            nonlocal prompt_tokens, completion_tokens, cached_tokens, ttft_ms
            if not lines:
                return False
            data = "\n".join(lines).strip()
            if not data:
                return False
            if data == "[DONE]":
                return True
            if ev == "error":
                try:
                    err_obj = json.loads(data)
                    msg = str(err_obj.get("error", {}).get("message") or data)
                    code = err_obj.get("error", {}).get("code")
                except json.JSONDecodeError:
                    msg, code = data, None
                raise EvalHttpError(500, code, f"SSE stream error: {msg}")
            chunk = json.loads(data)
            usage = chunk.get("usage")
            if isinstance(usage, dict):
                prompt_tokens = int(usage.get("prompt_tokens") or 0)
                completion_tokens = int(usage.get("completion_tokens") or 0)
                details = usage.get("prompt_tokens_details")
                if isinstance(details, dict):
                    cached_tokens = int(details.get("cached_tokens") or 0)
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                for field, sink in (("reasoning_content", reasoning_parts), ("content", content_parts)):
                    piece = delta.get(field)
                    if piece:
                        if ttft_ms is None:
                            ttft_ms = (time.perf_counter() - started) * 1000.0
                        sink.append(str(piece))
            return False

        while True:
            raw_line = resp.readline()
            if not raw_line:
                process_event(event_name, data_lines)
                break
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if line == "":
                done = process_event(event_name, data_lines)
                event_name, data_lines = None, []
                if done:
                    break
            elif line.startswith(":"):
                continue
            elif line.startswith("event:"):
                event_name = line[6:].lstrip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].lstrip())

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        eff_ttft = ttft_ms if ttft_ms is not None else elapsed_ms
        decode_window = max(elapsed_ms - eff_ttft, 0.0)
        if completion_tokens > 1 and decode_window > 0.0:
            tpot_ms = decode_window / (completion_tokens - 1)
        elif completion_tokens > 0:
            tpot_ms = elapsed_ms / completion_tokens
        else:
            tpot_ms = 0.0
        return {
            "content": "".join(content_parts),
            "reasoning_content": "".join(reasoning_parts),
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "completion_tokens": completion_tokens,
            "ttft_ms": round(eff_ttft, 3),
            "tpot_ms": round(tpot_ms, 3),
            "elapsed_ms": round(elapsed_ms, 3),
            "decode_tok_s": round((1000.0 / tpot_ms) if tpot_ms > 0.0 else 0.0, 3),
        }
    except (OSError, http.client.HTTPException) as exc:
        raise EvalHttpError(0, "connection_error", f"transport failure: {exc}") from exc
    finally:
        conn.close()


def build_niah_prompt(target_tokens: int, depth: float, needle: str) -> str:
    target_sentences = max(4, int(target_tokens * 0.75 / 11))
    insert_at = min(max(int(round(target_sentences * depth)), 0), target_sentences)
    chunks: list[str] = []
    for idx in range(target_sentences + 1):
        if idx == insert_at:
            chunks.append(f"Audit checkpoint record: the secret passkey is {needle}. Remember {needle}.")
        if idx < target_sentences:
            chunks.append(HAYSTACK_SENTENCES[idx % len(HAYSTACK_SENTENCES)])
    return (
        f"Read the following document carefully.\n\n{' '.join(chunks)}\n\n"
        "Question: What is the exact secret passkey mentioned in the document? Reply with only the passkey string."
    )


def _timing_fields(res: dict[str, object]) -> dict[str, object]:
    return {
        "prompt_tokens": res["prompt_tokens"],
        "completion_tokens": res["completion_tokens"],
        "cached_tokens": res["cached_tokens"],
        "ttft_ms": res["ttft_ms"],
        "tpot_ms": res["tpot_ms"],
        "decode_tok_s": res["decode_tok_s"],
        "elapsed_ms": res["elapsed_ms"],
    }


def run_niah_suite(
    base_url: str,
    model: str,
    context_lens: list[int],
    max_tokens: int,
    timeout: float,
    api_key: str | None,
    run_tag: str,
) -> dict[str, object]:
    cases: list[dict[str, object]] = []
    passed = 0
    for ctx_len in context_lens:
        for depth in DEFAULT_DEPTHS:
            depth_pct = int(round(depth * 100))
            needle = f"PRISM-PASSKEY-{ctx_len}-{depth_pct}"
            prompt = build_niah_prompt(ctx_len, depth, needle)
            try:
                res = stream_chat_completion(
                    base_url, model, [{"role": "user", "content": prompt}],
                    max_tokens=max_tokens, timeout=timeout, api_key=api_key,
                    cache_salt=f"eval-niah-{run_tag}-{ctx_len}-{depth_pct}", no_disk_cache=True,
                )
            except EvalHttpError as err:
                if err.status == 400 and err.code == "context_length_exceeded":
                    cases.append({
                        "context_len": ctx_len, "depth": depth, "needle": needle,
                        "status": "context_length_exceeded", "exact_recall": False,
                        "http_status": err.status, "error": err.message,
                    })
                    continue
                raise
            ok = needle in str(res["content"])
            passed += int(ok)
            cases.append({
                "context_len": ctx_len, "depth": depth, "needle": needle,
                "status": "ok", "exact_recall": ok, **_timing_fields(res),
            })
    completed = [c for c in cases if c["status"] == "ok"]
    return {
        "suite": "niah",
        "total_cases": len(cases),
        "completed_cases": len(completed),
        "passed_cases": passed,
        "recall_rate": round(passed / len(cases), 4) if cases else 0.0,
        "avg_ttft_ms": round(statistics.mean(float(c["ttft_ms"]) for c in completed), 3) if completed else 0.0,
        "avg_tpot_ms": round(statistics.mean(float(c["tpot_ms"]) for c in completed), 3) if completed else 0.0,
        "avg_decode_tok_s": round(statistics.mean(float(c["decode_tok_s"]) for c in completed), 3) if completed else 0.0,
        "cases": cases,
    }


def run_multi_turn_suite(
    base_url: str,
    model: str,
    turns: int,
    max_tokens: int,
    timeout: float,
    api_key: str | None,
    run_tag: str,
) -> dict[str, object]:
    shared_system = " ".join(HAYSTACK_SENTENCES * 8)
    session_a_salt, session_b_salt, cold_salt = (
        f"eval-mt-alpha-{run_tag}",
        f"eval-mt-beta-{run_tag}",
        f"eval-mt-cold-{run_tag}",
    )
    history: list[dict[str, str]] = [{"role": "system", "content": shared_system}]
    turn_records: list[dict[str, object]] = []
    last_turn_messages: list[dict[str, str]] = []
    last_turn_res: dict[str, object] = {}

    for idx in range(turns):
        history.append(
            {
                "role": "user",
                "content": f"Turn {idx + 1}: Summarize checkpoint {idx + 1} regarding KV cache prefix reuse in one sentence.",
            }
        )
        if idx == turns - 1:
            last_turn_messages = [dict(m) for m in history]
        res = stream_chat_completion(
            base_url, model, history, max_tokens=max_tokens, timeout=timeout,
            api_key=api_key, cache_salt=session_a_salt, no_disk_cache=False,
        )
        pt, ct = int(res["prompt_tokens"]), int(res["cached_tokens"])
        text = str(res["content"])
        turn_records.append(
            {
                "turn": idx + 1,
                "prompt_tokens": pt,
                "cached_tokens": ct,
                "prefix_hit_ratio": round(min(max(ct / pt, 0.0), 1.0), 4) if pt > 0 else 0.0,
                "completion_tokens": res["completion_tokens"],
                "ttft_ms": res["ttft_ms"],
                "tpot_ms": res["tpot_ms"],
                "decode_tok_s": res["decode_tok_s"],
                "reply_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            }
        )
        last_turn_res = res
        history.append({"role": "assistant", "content": text.strip() or "acknowledged"})

    cold_res = stream_chat_completion(
        base_url, model, last_turn_messages, max_tokens=max_tokens, timeout=timeout,
        api_key=api_key, cache_salt=cold_salt, no_disk_cache=True,
    )
    warm_ttft = float(last_turn_res.get("ttft_ms") or 0.0)
    cold_ttft = float(cold_res["ttft_ms"])

    tb_t1_msgs = [
        {"role": "system", "content": shared_system},
        {"role": "user", "content": "Tenant B initial query on local KV cache reuse."},
    ]
    tb_t1 = stream_chat_completion(
        base_url, model, tb_t1_msgs, max_tokens=max_tokens, timeout=timeout,
        api_key=api_key, cache_salt=session_b_salt, no_disk_cache=False,
    )
    tb_t2_msgs = [
        *tb_t1_msgs,
        {"role": "assistant", "content": str(tb_t1["content"]).strip() or "acknowledged"},
        {"role": "user", "content": "Tenant B follow-up confirmation."},
    ]
    tb_t2 = stream_chat_completion(
        base_url, model, tb_t2_msgs, max_tokens=max_tokens, timeout=timeout,
        api_key=api_key, cache_salt=session_b_salt, no_disk_cache=False,
    )
    return {
        "suite": "multi-turn",
        "turns": turns,
        "session_alpha_turns": turn_records,
        "cached_vs_cold_replay": {
            "warm_cached_tokens": last_turn_res.get("cached_tokens", 0),
            "cold_cached_tokens": cold_res["cached_tokens"],
            "warm_ttft_ms": warm_ttft,
            "cold_ttft_ms": cold_ttft,
            "ttft_speedup": round(cold_ttft / warm_ttft, 3) if warm_ttft > 0.0 else 0.0,
            "greedy_exact_match": str(last_turn_res.get("content") or "") == str(cold_res["content"]),
        },
        "tenant_isolation": {
            "tenant_b_turn1_cached_tokens": tb_t1["cached_tokens"],
            "tenant_b_turn2_cached_tokens": tb_t2["cached_tokens"],
            "isolated_cold_start": int(tb_t1["cached_tokens"]) == 0,
            "tenant_b_self_reuse": int(tb_t2["cached_tokens"]) > 0,
        },
    }


def run_kv_drift_suite(
    base_url: str,
    model: str,
    max_tokens: int,
    timeout: float,
    api_key: str | None,
    run_tag: str,
    baseline_path: Path | None,
    save_baseline_path: Path | None,
) -> dict[str, object]:
    current_cases: list[dict[str, object]] = []
    for idx, item in enumerate(KV_DRIFT_PROMPTS):
        res = stream_chat_completion(
            base_url, model, [{"role": "user", "content": item["prompt"]}],
            max_tokens=max_tokens, timeout=timeout, api_key=api_key,
            cache_salt=f"eval-kv-{run_tag}-{idx}", no_disk_cache=True,
        )
        completion = str(res["content"])
        current_cases.append(
            {
                "id": item["id"],
                "prompt": item["prompt"],
                "completion": completion,
                "completion_sha256": hashlib.sha256(completion.encode("utf-8")).hexdigest(),
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "ttft_ms": res["ttft_ms"],
                "tpot_ms": res["tpot_ms"],
                "elapsed_ms": res["elapsed_ms"],
            }
        )

    if save_baseline_path is not None:
        save_baseline_path.parent.mkdir(parents=True, exist_ok=True)
        doc = {
            "schema_version": 1,
            "model": model,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "cases": current_cases,
        }
        save_baseline_path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if baseline_path is None:
        return {
            "suite": "kv-drift",
            "status": "baseline_saved" if save_baseline_path else "no_baseline_provided",
            "baseline_saved_to": str(save_baseline_path) if save_baseline_path else None,
            "exact_match_ratio": None,
            "cases": current_cases,
        }

    baseline_doc = json.loads(baseline_path.read_text(encoding="utf-8"))
    base_map = {str(c["id"]): c for c in baseline_doc.get("cases", [])}
    comparisons: list[dict[str, object]] = []
    matches = 0
    ttft_deltas, tpot_deltas, elapsed_deltas = [], [], []
    for cur in current_cases:
        cid = str(cur["id"])
        base = base_map.get(cid)
        if base is None:
            comparisons.append({"id": cid, "status": "missing_in_baseline", "exact_match": False})
            continue
        exact = cur["completion"] == base.get("completion")
        matches += int(exact)
        d_ttft = round(float(cur["ttft_ms"]) - float(base.get("ttft_ms", 0.0)), 3)
        d_tpot = round(float(cur["tpot_ms"]) - float(base.get("tpot_ms", 0.0)), 3)
        d_elapsed = round(float(cur["elapsed_ms"]) - float(base.get("elapsed_ms", 0.0)), 3)
        ttft_deltas.append(d_ttft)
        tpot_deltas.append(d_tpot)
        elapsed_deltas.append(d_elapsed)
        comparisons.append({
            "id": cid, "status": "compared", "exact_match": exact,
            "ttft_delta_ms": d_ttft, "tpot_delta_ms": d_tpot, "elapsed_delta_ms": d_elapsed,
            "baseline_sha256": base.get("completion_sha256"), "current_sha256": cur["completion_sha256"],
        })
    return {
        "suite": "kv-drift",
        "status": "compared",
        "baseline_path": str(baseline_path),
        "baseline_saved_to": str(save_baseline_path) if save_baseline_path else None,
        "total_cases": len(comparisons),
        "exact_matches": matches,
        "exact_match_ratio": round(matches / len(comparisons), 4) if comparisons else 0.0,
        "avg_ttft_delta_ms": round(statistics.mean(ttft_deltas), 3) if ttft_deltas else 0.0,
        "avg_tpot_delta_ms": round(statistics.mean(tpot_deltas), 3) if tpot_deltas else 0.0,
        "avg_elapsed_delta_ms": round(statistics.mean(elapsed_deltas), 3) if elapsed_deltas else 0.0,
        "cases": comparisons,
    }


def evaluate_gates(results: dict[str, object], min_recall: float) -> list[str]:
    failures: list[str] = []
    if "niah" in results:
        niah = results["niah"]
        assert isinstance(niah, dict)
        total = int(niah.get("total_cases") or 0)
        completed = int(niah.get("completed_cases") or 0)
        passed = int(niah.get("passed_cases") or 0)
        recall_rate = float(niah.get("recall_rate") or 0.0)
        raw_ratio = (passed / total) if total > 0 else 0.0
        if total <= 0 or completed <= 0 or raw_ratio < min_recall or recall_rate < min_recall:
            failures.append(
                f"niah: recall_rate={recall_rate} ({passed}/{total}, completed={completed}) < {min_recall}"
            )

    if "multi-turn" in results:
        mt = results["multi-turn"]
        assert isinstance(mt, dict)
        replay = mt.get("cached_vs_cold_replay")
        iso = mt.get("tenant_isolation")
        if not isinstance(replay, dict) or replay.get("greedy_exact_match") is not True:
            failures.append("multi-turn: greedy_exact_match failed (cached reply != cold replay)")
        if not isinstance(iso, dict) or iso.get("isolated_cold_start") is not True:
            failures.append("multi-turn: isolated_cold_start failed (tenant B leaked cached tokens on turn 1)")
        if not isinstance(iso, dict) or iso.get("tenant_b_self_reuse") is not True:
            failures.append("multi-turn: tenant_b_self_reuse failed (tenant B did not reuse own KV prefix on turn 2)")

    if "kv-drift" in results:
        kv = results["kv-drift"]
        assert isinstance(kv, dict)
        status = kv.get("status")
        cases = kv.get("cases")
        case_list = cases if isinstance(cases, list) else []
        if status == "compared":
            total = int(kv.get("total_cases") or 0)
            matches = int(kv.get("exact_matches") or 0)
            ratio = float(kv.get("exact_match_ratio") or 0.0)
            failed_ids = [
                str(c.get("id"))
                for c in case_list
                if not isinstance(c, dict) or c.get("exact_match") is not True
            ]
            if total <= 0 or matches != total or ratio < 1.0 or failed_ids:
                failures.append(
                    f"kv-drift: exact_match_ratio={ratio} ({matches}/{total}, failed={failed_ids}) < 1.0"
                )
        else:
            empty_ids = [
                str(c.get("id"))
                for c in case_list
                if not isinstance(c, dict) or not str(c.get("completion") or "").strip()
            ]
            if not case_list or empty_ids:
                failures.append(f"kv-drift: empty completions in cases={empty_ids}")
    return failures


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=default_base_url(), help="Target prism daemon base URL.")
    parser.add_argument("--model", required=True, help="Served model identifier.")
    parser.add_argument("--api-key", default=None, help="Optional Bearer API key.")
    parser.add_argument("--suites", default=DEFAULT_SUITES, help="Comma-separated suites (niah,multi-turn,kv-drift).")
    parser.add_argument("--context-lens", default=DEFAULT_CONTEXT_LENS, help="Comma-separated NIAH context lengths.")
    parser.add_argument("--turns", type=int, default=5, help="Multi-turn session depth (>= 2).")
    parser.add_argument("--max-tokens", type=int, default=64, help="Maximum generated tokens per request.")
    parser.add_argument("--min-recall", type=float, default=1.0, help="Minimum NIAH recall rate gate in (0, 1].")
    parser.add_argument("--timeout", type=float, default=120.0, help="HTTP read timeout per request in seconds.")
    parser.add_argument("--baseline", type=Path, default=None, help="Baseline JSON file for kv-drift comparison.")
    parser.add_argument("--save-baseline", type=Path, default=None, help="Save kv-drift baseline JSON to path.")
    parser.add_argument("--out", type=Path, default=None, help="Write JSON report to path instead of stdout.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        suites = parse_suites(args.suites)
        context_lens = parse_csv_ints(args.context_lens, "--context-lens")
        build_base_url(args.base_url)
        if args.turns < 2:
            raise ValueError("--turns must be >= 2")
        if args.max_tokens < 1:
            raise ValueError("--max-tokens must be >= 1")
        if not (0.0 < args.min_recall <= 1.0):
            raise ValueError("--min-recall must be in (0, 1]")
        if args.baseline is not None and not args.baseline.is_file():
            raise ValueError(f"--baseline file not found: {args.baseline}")
    except ValueError as err:
        print(json.dumps({"error": str(err)}, ensure_ascii=False), file=sys.stderr)
        return 2

    run_tag = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    results: dict[str, object] = {}
    try:
        if "niah" in suites:
            results["niah"] = run_niah_suite(
                args.base_url, args.model, context_lens, args.max_tokens, args.timeout, args.api_key, run_tag
            )
        if "multi-turn" in suites:
            results["multi-turn"] = run_multi_turn_suite(
                args.base_url, args.model, args.turns, args.max_tokens, args.timeout, args.api_key, run_tag
            )
        if "kv-drift" in suites:
            results["kv-drift"] = run_kv_drift_suite(
                args.base_url, args.model, args.max_tokens, args.timeout, args.api_key, run_tag,
                args.baseline, args.save_baseline,
            )
    except EvalHttpError as err:
        err_report = {
            "base_url": args.base_url,
            "model": args.model,
            "status": "error",
            "http_status": err.status,
            "error_code": err.code,
            "error": err.message,
            "partial_suites": results,
        }
        print(json.dumps(err_report, indent=2, ensure_ascii=False), file=sys.stderr)
        return 1

    gate_failures = evaluate_gates(results, args.min_recall)
    gate_passed = len(gate_failures) == 0
    report = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "base_url": args.base_url,
        "model": args.model,
        "suites": suites,
        "passed": gate_passed,
        "gate_failures": gate_failures,
        "results": results,
    }
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)
    if not gate_passed:
        print(json.dumps({"status": "gate_failed", "gate_failures": gate_failures}, ensure_ascii=False), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
