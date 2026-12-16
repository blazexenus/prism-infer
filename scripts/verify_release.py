"""Smoke-test an extracted local package. Optionally run a fixed chat benchmark."""
import argparse
import contextlib
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import secrets
import socket
import statistics
import subprocess
import sys
import tempfile
import time

HOST = "127.0.0.1"
OUTPUT_TOKENS = 32
CHAT = "/v1/chat/completions"


def request_raw(port, path, payload=None, headers=None, method=None, timeout=90):
    conn = http.client.HTTPConnection(HOST, port, timeout=timeout)
    try:
        req_method = method or ("GET" if payload is None else "POST")
        req_headers = dict(headers or {})
        body = None
        if payload is not None:
            body = payload if isinstance(payload, (bytes, str)) else json.dumps(payload)
            req_headers.setdefault("Content-Type", "application/json")
        conn.request(req_method, path, body, req_headers)
        response = conn.getresponse()
        data = response.read()
        resp_headers = {k.lower(): v for k, v in response.getheaders()}
        return response.status, resp_headers, data
    finally:
        conn.close()


def request(port, path, payload=None, headers=None, timeout=90):
    status, _, data = request_raw(port, path, payload=payload, headers=headers, timeout=timeout)
    if status != 200:
        raise RuntimeError(f"{path} returned {status}: {data[:300]!r}")
    return data


def _extract_error_code(data: bytes) -> str | None:
    try:
        parsed = json.loads(data)
    except json.JSONDecodeError:
        return None
    if isinstance(parsed, dict) and isinstance(parsed.get("error"), dict):
        code = parsed["error"].get("code")
        return str(code) if code is not None else None
    return None


FORBIDDEN_STARTUP_SCRIPTS = ("start.cmd", "start.sh", "start.command")


def assert_no_startup_scripts(folder: Path) -> None:
    """Fail fast if any deprecated wrapper startup script exists in the CLI package."""
    for name in FORBIDDEN_STARTUP_SCRIPTS:
        candidate = folder / name
        if candidate.is_symlink() or candidate.exists():
            raise RuntimeError(f"Unexpected startup script present in CLI package: {candidate}")


@contextlib.contextmanager
def serve(args):
    folder = args.package.resolve(strict=True)
    assert_no_startup_scripts(folder)
    exe = folder / ("prism.exe" if os.name == "nt" else "prism")
    config = folder / "engine.toml"
    subprocess.run([exe, "check-config", "--config", config], check=True, timeout=30, stdout=sys.stderr)
    doctor_proc = subprocess.run(
        [exe, "--json", "doctor"],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    doctor_report = json.loads(doctor_proc.stdout)
    selected_backend = doctor_report.get("selected_backend")
    backends = doctor_report.get("backends")
    if not selected_backend or not isinstance(backends, list) or not backends:
        raise RuntimeError(f"Invalid doctor report: {doctor_report!r}")
    available_backends = [
        b.get("id") for b in backends if isinstance(b, dict) and b.get("status") == "available"
    ]
    if not available_backends:
        raise RuntimeError(f"No available backend reported by doctor: {doctor_report!r}")
    doctor_summary = dict(
        selected_backend=selected_backend,
        selected_id=doctor_report.get("selected_id"),
        available_backends=available_backends,
    )
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    admin_key = f"prism-verify-admin-{secrets.token_hex(16)}"
    infer_key = f"prism-verify-infer-{secrets.token_hex(16)}"
    infer_sha256 = hashlib.sha256(infer_key.encode("utf-8")).hexdigest()
    with tempfile.TemporaryDirectory() as tmp:
        runtime_config = Path(tmp) / "engine.toml"
        base_toml = config.read_text(encoding="utf-8").rstrip()
        runtime_config.write_text(
            f"{base_toml}\n\n[[enterprise.api_keys]]\n"
            f'key_sha256 = "{infer_sha256}"\n'
            'role = "inference"\n'
            'scope = "verify-release-inference"\n',
            encoding="utf-8",
        )
        cmd = [exe, "serve", "--config", runtime_config, "--tcp", f"{HOST}:{port}",
               "--backend", args.backend, "--prism-cache-dir", tmp]
        if args.model:
            cmd += ["--model-dir", args.model.resolve(strict=True), "--served-model-name", "test",
                    "--max-model-len", "2048"]
        env = dict(os.environ)
        env["PRISM_ADMIN_API_KEY"] = admin_key
        begin = time.monotonic()
        proc = subprocess.Popen(cmd, cwd=tmp, env=env, stdout=sys.stderr)
        try:
            while proc.poll() is None and time.monotonic() - begin < 180:
                try:
                    status = json.loads(request(port, "/healthz", timeout=2))
                    break
                except (ConnectionError, TimeoutError):
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        proc.wait(timeout=0.1)
            else:
                raise RuntimeError(f"Startup failed or timed out, exit code {proc.poll()}")
            if status["version"] != (folder / "VERSION").read_text().strip():
                raise ValueError("Binary and VERSION disagree")
            yield port, round(time.monotonic() - begin, 3), admin_key, infer_key, doctor_summary
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=25)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                    raise


def payload(text, thinking=False):
    return dict(model="test", messages=[dict(role="user", content=text)],
                max_tokens=OUTPUT_TOKENS, temperature=0, seed=7,
                repetition_penalty=1, enable_thinking=thinking)


def verify_security_and_no_disk_cache(port, admin_key, infer_key):
    admin_hdr = {"Authorization": f"Bearer {admin_key}"}
    infer_hdr = {"Authorization": f"Bearer {infer_key}"}

    # 1. 401 checks (missing / invalid API key)
    st_missing, _, body_missing = request_raw(port, "/v1/models")
    if st_missing != 401 or _extract_error_code(body_missing) != "missing_api_key":
        raise RuntimeError(f"Expected 401 missing_api_key on /v1/models, got {st_missing}: {body_missing[:200]!r}")

    st_invalid, _, body_invalid = request_raw(
        port, "/v1/models", headers={"Authorization": "Bearer invalid-verify-release-key"}
    )
    if st_invalid != 401 or _extract_error_code(body_invalid) != "invalid_api_key":
        raise RuntimeError(f"Expected 401 invalid_api_key on /v1/models, got {st_invalid}: {body_invalid[:200]!r}")

    st_dash, _, _ = request_raw(port, "/dashboard/api/snapshot")
    if st_dash != 401:
        raise RuntimeError(f"Expected 401 on unauthenticated /dashboard/api/snapshot, got {st_dash}")

    # 2. 403 checks (role enforcement, cross-origin admin guard, no_disk_cache disk write block)
    st_role, _, body_role = request_raw(port, "/admin/v1/studio/runtime", headers=infer_hdr)
    if st_role != 403 or _extract_error_code(body_role) != "insufficient_api_key_role":
        raise RuntimeError(
            f"Expected 403 insufficient_api_key_role for inference key on /admin/v1/studio/runtime, "
            f"got {st_role}: {body_role[:200]!r}"
        )

    st_origin, _, body_origin = request_raw(
        port,
        "/admin/v1/studio/runtime",
        headers={**admin_hdr, "Origin": "https://untrusted.example"},
    )
    if st_origin != 403 or _extract_error_code(body_origin) != "cross_origin_admin_blocked":
        raise RuntimeError(
            f"Expected 403 cross_origin_admin_blocked on /admin/v1/studio/runtime, "
            f"got {st_origin}: {body_origin[:200]!r}"
        )

    st_files, _, body_files = request_raw(
        port,
        "/v1/files",
        payload={"filename": "verify.jsonl", "purpose": "batch", "content": "{}"},
        headers={**admin_hdr, "X-Prism-No-Disk-Cache": "true"},
    )
    if st_files != 403 or _extract_error_code(body_files) != "confidential_disk_write_blocked":
        raise RuntimeError(
            f"Expected 403 confidential_disk_write_blocked on /v1/files with X-Prism-No-Disk-Cache=true, "
            f"got {st_files}: {body_files[:200]!r}"
        )

    return dict(
        auth_401_missing=True,
        auth_401_invalid=True,
        admin_403_role=True,
        admin_403_origin=True,
        no_disk_cache_403_files=True,
    )


def benchmark(port, args, auth_headers):
    question = payload("Answer just the number. 17+25=?")
    answer = json.loads(request(port, CHAT, question, headers=auth_headers))["choices"][0]["message"]
    if answer["content"].strip() != "42" or answer.get("reasoning_content"):
        raise ValueError(f"Incorrect short answer or reasoning leak: {answer!r}")

    no_disk_headers = {**auth_headers, "X-Prism-No-Disk-Cache": "true"}
    for attempt in range(2):
        st_ndc, hdr_ndc, body_ndc = request_raw(port, CHAT, question, headers=no_disk_headers)
        if st_ndc != 200:
            raise RuntimeError(f"no_disk_cache chat failed on attempt {attempt + 1}: {st_ndc} {body_ndc[:200]!r}")
        if hdr_ndc.get("x-prism-zeroized") != "true":
            raise ValueError(f"Expected x-prism-zeroized=true, got {hdr_ndc.get('x-prism-zeroized')!r}")
        if hdr_ndc.get("x-prism-disk-write-bytes") != "0":
            raise ValueError(f"Expected x-prism-disk-write-bytes=0, got {hdr_ndc.get('x-prism-disk-write-bytes')!r}")
        if (hdr_ndc.get("x-prism-cache-status") or "").lower() != "bypass":
            raise ValueError(f"Expected x-prism-cache-status=BYPASS, got {hdr_ndc.get('x-prism-cache-status')!r}")
        ndc_msg = json.loads(body_ndc)["choices"][0]["message"]
        if ndc_msg["content"].strip() != "42" or ndc_msg.get("reasoning_content"):
            raise ValueError(f"Incorrect no_disk_cache answer or reasoning leak: {ndc_msg!r}")

    raw = request(port, CHAT, {**question, "stream": True}, headers=auth_headers).decode()
    events = [line[6:] for line in raw.splitlines() if line.startswith("data: ")]
    if not events or events[-1] != "[DONE]":
        raise ValueError("Incomplete response stream")
    pieces = [choice["delta"].get("content") or "" for event in events[:-1]
              for choice in json.loads(event)["choices"]]
    if "".join(pieces).strip() != "42":
        raise ValueError(f"Unexpected stream: {pieces!r}")
    query = payload("Write the numbers one to fifty in ascending order", args.thinking)
    samples = []
    for i in range(args.runs + 1):
        begin = time.perf_counter()
        out = json.loads(request(port, CHAT, query, headers=auth_headers))
        ms = (time.perf_counter() - begin) * 1000
        usage = out["usage"]
        if usage["prompt_tokens_details"]["cached_tokens"] or usage["completion_tokens"] != OUTPUT_TOKENS:
            raise ValueError(f"Unmatched work: {usage}")
        msg = out["choices"][0]["message"]
        text = (msg.get("reasoning_content") or "") + (msg.get("content") or "")
        if not text.strip():
            raise ValueError("Empty generation")
        if i:
            samples.append(dict(ms=round(ms, 2), prompt_tokens=usage["prompt_tokens"],
                                text_sha256=hashlib.sha256(text.strip().encode()).hexdigest()))
    return dict(thinking=args.thinking, output_tokens=OUTPUT_TOKENS, no_disk_cache_verified=True,
                samples=samples, median_ms=statistics.median(s["ms"] for s in samples))


def verify(args):
    with serve(args) as (port, seconds, admin_key, infer_key, doctor_summary):
        html = request(port, "/dashboard").decode()
        assets = re.findall(r"\./assets/([\w.-]+)", html)
        if len(assets) < 2 or any(len(request(port, "/assets/" + f)) < 500 for f in assets):
            raise ValueError("Missing Studio assets")
        security_checks = verify_security_and_no_disk_cache(port, admin_key, infer_key)
        auth_headers = {"Authorization": f"Bearer {infer_key}"}
        models = json.loads(request(port, "/v1/models", headers=auth_headers))["data"]
        result = dict(
            startup_seconds=seconds,
            doctor=doctor_summary,
            studio_assets=assets,
            security_checks=security_checks,
        )
        if not args.model:
            if not args.allow_no_model:
                raise ValueError("--model is required unless --allow-no-model is explicitly set")
            if models:
                raise ValueError("Expected an empty model list")
            result["model_verification_skipped"] = True
            return result
        if len(models) != 1 or models[0]["runtime_status"] != "ready":
            raise RuntimeError(f"Model unavailable: {models}")
        backend = models[0]["active_backend"]
        if args.backend != "auto" and backend != args.backend:
            raise RuntimeError(f"Requested {args.backend}, got {backend}")
        result.update(model=args.model.name, backend=backend, **benchmark(port, args, auth_headers))
        return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("package", type=Path)
    cli.add_argument("--model", type=Path)
    cli.add_argument("--allow-no-model", action="store_true",
                     help="Explicitly allow skipping model inference verification when --model is omitted")
    cli.add_argument("--backend", choices=["auto", "cpu", "metal", "cuda", "vulkan"], default="auto")
    cli.add_argument("--runs", type=int, default=3)
    cli.add_argument("--thinking", action="store_true", help="Enable reasoning for timing only")
    options = cli.parse_args()
    if options.runs < 1:
        cli.error("--runs must be positive")
    if options.model is None and not options.allow_no_model:
        cli.error("--model is required unless --allow-no-model is explicitly set")
    print(json.dumps(verify(options), ensure_ascii=False))
