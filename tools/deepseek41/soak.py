#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
import os
import pathlib
import random
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid
from typing import Any


def _read_proc_status(pid: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    try:
        txt = pathlib.Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return out
    for line in txt.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        v = v.strip()
        if k in ("VmRSS", "VmAnon", "RssAnon", "RssFile", "RssShmem", "VmSwap"):
            parts = v.split()
            if parts and parts[0].isdigit():
                out[k] = int(parts[0]) * 1024
        elif k == "Threads":
            if v.isdigit():
                out["threads"] = int(v)
    return out


def _read_proc_stat(pid: int) -> dict[str, int]:
    try:
        txt = pathlib.Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        rp = txt.rfind(")")
        if rp < 0:
            return {}
        fields = txt[rp + 2:].split()
        if len(fields) < 10:
            return {}
        return {
            "minflt": int(fields[7]),
            "majflt": int(fields[9]),
        }
    except (OSError, ValueError):
        return {}


def _read_proc_io(pid: int) -> dict[str, int]:
    out: dict[str, int] = {}
    try:
        txt = pathlib.Path(f"/proc/{pid}/io").read_text(encoding="utf-8", errors="replace")
        for line in txt.splitlines():
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            v = v.strip()
            if k in ("rchar", "read_bytes", "write_bytes") and v.isdigit():
                out[k] = int(v)
    except OSError:
        pass
    return out


def _read_fd_count(pid: int) -> int | None:
    try:
        return len(os.listdir(f"/proc/{pid}/fd"))
    except OSError:
        return None


def _find_child_pids(root_pid: int) -> list[int]:
    children: list[int] = []
    try:
        for entry in os.listdir("/proc"):
            if not entry.isdigit():
                continue
            pid = int(entry)
            if pid == root_pid:
                continue
            try:
                txt = pathlib.Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="replace")
                for line in txt.splitlines():
                    if line.startswith("PPid:"):
                        ppid = int(line.split(":", 1)[1].strip())
                        if ppid == root_pid:
                            children.append(pid)
                        break
            except (OSError, ValueError):
                continue
    except OSError:
        pass
    return sorted(children)


def _find_compute_pid(server_pid: int) -> int | None:
    seen = {server_pid}
    frontier = [server_pid]
    while frontier:
        cur = frontier.pop(0)
        for ch in _find_child_pids(cur):
            if ch in seen:
                continue
            seen.add(ch)
            try:
                cmd = pathlib.Path(f"/proc/{ch}/cmdline").read_text(encoding="utf-8", errors="replace")
                if "shelf-compute" in cmd:
                    return ch
            except OSError:
                pass
            frontier.append(ch)
    return None


def _read_meminfo() -> dict[str, int]:
    out: dict[str, int] = {}
    try:
        for line in pathlib.Path("/proc/meminfo").read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].rstrip(":") in ("MemTotal", "MemAvailable", "Buffers", "Cached", "SwapTotal", "SwapFree"):
                if parts[1].isdigit():
                    out[parts[0].rstrip(":")] = int(parts[1]) * 1024
    except OSError:
        pass
    return out


def _read_psi(kind: str) -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        txt = pathlib.Path(f"/proc/pressure/{kind}").read_text(encoding="utf-8", errors="replace")
        for line in txt.splitlines():
            parts = line.split()
            if not parts or parts[0] not in ("some", "full"):
                continue
            for item in parts[1:]:
                if item.startswith("total="):
                    out[f"{parts[0]}_total_us"] = float(item.split("=", 1)[1])
    except (OSError, ValueError):
        pass
    return out


def _read_gpu_vram() -> list[dict[str, Any]]:
    try:
        res = subprocess.run(
            ["rocm-smi", "--showmeminfo", "vram", "--json"],
            capture_output=True, text=True, timeout=5, check=False,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return []
        raw = json.loads(res.stdout)
        devs = []
        for k, v in sorted(raw.items()):
            if not isinstance(v, dict) or not k.startswith("card"):
                continue
            tot = v.get("VRAM Total Memory (B)")
            used = v.get("VRAM Total Used Memory (B)")
            devs.append({
                "card": k,
                "total_b": int(tot) if str(tot).isdigit() else None,
                "used_b": int(used) if str(used).isdigit() else None,
            })
        return devs
    except (OSError, subprocess.SubprocessError, ValueError):
        return []


def collect_resource_sample(server_pid: int | None, compute_pid: int | None) -> dict[str, Any]:
    sample: dict[str, Any] = {
        "ts": time.time(),
        "server_pid": server_pid,
        "compute_pid": compute_pid,
        "meminfo": _read_meminfo(),
        "psi_mem": _read_psi("memory"),
        "psi_io": _read_psi("io"),
        "gpus": _read_gpu_vram(),
    }
    if server_pid is not None:
        sample["server"] = {
            "status": _read_proc_status(server_pid),
            "stat": _read_proc_stat(server_pid),
            "io": _read_proc_io(server_pid),
            "fds": _find_fd_safe(server_pid),
        }
    else:
        sample["server"] = None
    if compute_pid is not None:
        sample["compute"] = {
            "status": _read_proc_status(compute_pid),
            "stat": _read_proc_stat(compute_pid),
            "io": _read_proc_io(compute_pid),
            "fds": _find_fd_safe(compute_pid),
        }
    else:
        sample["compute"] = None
    return sample


def _find_fd_safe(pid: int) -> int | None:
    return _read_fd_count(pid)


def delta_counters(before: dict[str, Any] | None, after: dict[str, Any] | None, role: str) -> dict[str, int | None]:
    keys = ("minflt", "majflt", "read_bytes", "write_bytes")
    if not before or not after:
        return {k: None for k in keys}
    pid_key = f"{role}_pid"
    if before.get(pid_key) is None or before.get(pid_key) != after.get(pid_key):
        return {k: None for k in keys}
    b_r = before.get(role) or {}
    a_r = after.get(role) or {}
    out: dict[str, int | None] = {}
    for k in ("minflt", "majflt"):
        bv = (b_r.get("stat") or {}).get(k)
        av = (a_r.get("stat") or {}).get(k)
        out[k] = (av - bv) if (bv is not None and av is not None and av >= bv) else None
    for k in ("read_bytes", "write_bytes"):
        bv = (b_r.get("io") or {}).get(k)
        av = (a_r.get("io") or {}).get(k)
        out[k] = (av - bv) if (bv is not None and av is not None and av >= bv) else None
    return out


class SSEParser:
    def __init__(self) -> None:
        self._buf = ""
        self._data_lines: list[str] = []

    def feed(self, chunk: str) -> list[str]:
        self._buf += chunk.replace("\r\n", "\n")
        events: list[str] = []
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            if line == "":
                if self._data_lines:
                    events.append("\n".join(self._data_lines))
                    self._data_lines.clear()
            elif line.startswith("data:"):
                val = line[5:]
                if val.startswith(" "):
                    val = val[1:]
                self._data_lines.append(val)
        return events

    def flush(self) -> list[str]:
        events: list[str] = []
        if self._buf.strip().startswith("data:"):
            val = self._buf.strip()[5:]
            if val.startswith(" "):
                val = val[1:]
            self._data_lines.append(val)
        self._buf = ""
        if self._data_lines:
            events.append("\n".join(self._data_lines))
            self._data_lines.clear()
        return events


def execute_chat_request(
    base_url: str,
    payload: dict[str, Any],
    *,
    stream: bool,
    ttft_timeout: float,
    idle_timeout: float,
    total_timeout: float,
    abort_after_content_events: int | None = None,
    abort_after_any_events: int | None = None,
    abort_after_seconds: float | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    prefix = parsed.path.rstrip("/")
    path = f"{prefix}/v1/chat/completions"
    body = json.dumps({**payload, "stream": stream}).encode("utf-8")
    headers = {"Content-Type": "application/json", "Content-Length": str(len(body))}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    t0 = time.monotonic()
    first_event_ms: float | None = None
    first_reasoning_ms: float | None = None
    first_content_ms: float | None = None
    http_status: int | None = None
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    prefix_reused: int | None = None
    any_events = 0
    content_events = 0
    aborted_expected = False
    error_msg: str | None = None
    malformed_events = 0
    done_seen = False

    conn = conn_cls(host, port, timeout=ttft_timeout)
    try:
        conn.request("POST", path, body=body, headers=headers)
        if abort_after_seconds is not None:
            conn.sock.settimeout(min(ttft_timeout, abort_after_seconds))
        resp = conn.getresponse()
        http_status = resp.status
        if not stream or resp.status != 200:
            raw = resp.read()
            total_ms = (time.monotonic() - t0) * 1000.0
            if resp.status != 200:
                error_msg = f"http_{resp.status}"
            else:
                try:
                    data = json.loads(raw.decode("utf-8", errors="replace"))
                    usage = data.get("usage") or {}
                    prompt_tokens = usage.get("prompt_tokens")
                    completion_tokens = usage.get("completion_tokens")
                    ch0 = (data.get("choices") or [{}])[0]
                    finish_reason = ch0.get("finish_reason")
                    msg = ch0.get("message") or {}
                    if msg.get("reasoning_content"):
                        first_reasoning_ms = total_ms
                    if msg.get("content"):
                        first_content_ms = total_ms
                    first_event_ms = total_ms
                    done_seen = True
                except ValueError:
                    malformed_events += 1
                    error_msg = "malformed_json"
            return {
                "http_status": http_status,
                "first_event_ms": first_event_ms,
                "first_reasoning_ms": first_reasoning_ms,
                "first_content_ms": first_content_ms,
                "total_ms": total_ms,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "prefix_reused": prefix_reused,
                "finish_reason": finish_reason,
                "any_events": any_events,
                "content_events": content_events,
                "malformed_events": malformed_events,
                "aborted_expected": aborted_expected,
                "done_seen": done_seen,
                "error": error_msg,
            }

        parser = SSEParser()
        got_first = False
        while True:
            elapsed = time.monotonic() - t0
            if abort_after_seconds is not None and elapsed >= abort_after_seconds:
                aborted_expected = True
                break
            if elapsed >= total_timeout:
                error_msg = "total_timeout"
                break
            rem_total = total_timeout - elapsed
            cur_to = min(rem_total, idle_timeout if got_first else ttft_timeout)
            if abort_after_seconds is not None:
                cur_to = min(cur_to, max(0.01, abort_after_seconds - elapsed))
            if conn.sock is not None:
                conn.sock.settimeout(cur_to)
            try:
                chunk = resp.read1(4096) if hasattr(resp, "read1") else resp.read(4096)
            except TimeoutError:
                if abort_after_seconds is not None and (time.monotonic() - t0) >= abort_after_seconds - 0.05:
                    aborted_expected = True
                    break
                error_msg = "idle_timeout" if got_first else "ttft_timeout"
                break
            except OSError as exc:
                error_msg = f"socket_error:{type(exc).__name__}"
                break
            if not chunk:
                break
            now_ms = (time.monotonic() - t0) * 1000.0
            for raw_ev in parser.feed(chunk.decode("utf-8", errors="replace")):
                if raw_ev == "[DONE]":
                    done_seen = True
                    break
                any_events += 1
                if not got_first:
                    got_first = True
                    first_event_ms = now_ms
                try:
                    obj = json.loads(raw_ev)
                except ValueError:
                    malformed_events += 1
                    continue
                if isinstance(obj.get("usage"), dict):
                    usage = obj["usage"]
                    if usage.get("prompt_tokens") is not None:
                        prompt_tokens = int(usage["prompt_tokens"])
                    if usage.get("completion_tokens") is not None:
                        completion_tokens = int(usage["completion_tokens"])
                    ptd = usage.get("prompt_tokens_details") or {}
                    if ptd.get("cached_tokens") is not None:
                        prefix_reused = int(ptd["cached_tokens"])
                choices = obj.get("choices") or []
                if choices:
                    ch0 = choices[0]
                    if ch0.get("finish_reason") is not None:
                        finish_reason = ch0["finish_reason"]
                    delta = ch0.get("delta") or {}
                    rc = delta.get("reasoning_content")
                    ct = delta.get("content")
                    if isinstance(rc, str) and len(rc) > 0 and first_reasoning_ms is None:
                        first_reasoning_ms = now_ms
                    if isinstance(ct, str) and len(ct) > 0:
                        content_events += 1
                        if first_content_ms is None:
                            first_content_ms = now_ms
                if abort_after_any_events is not None and any_events >= abort_after_any_events:
                    aborted_expected = True
                    break
                if abort_after_content_events is not None and content_events >= abort_after_content_events:
                    aborted_expected = True
                    break
            if done_seen or aborted_expected:
                break
        if not done_seen and not aborted_expected and error_msg is None:
            for raw_ev in parser.flush():
                if raw_ev == "[DONE]":
                    done_seen = True
                else:
                    try:
                        json.loads(raw_ev)
                    except ValueError:
                        malformed_events += 1
        if malformed_events > 0 and error_msg is None:
            error_msg = "malformed_sse_json"
        if not done_seen and not aborted_expected and error_msg is None:
            error_msg = "incomplete_stream"
    except TimeoutError:
        if abort_after_seconds is not None and (time.monotonic() - t0) >= abort_after_seconds - 0.05:
            aborted_expected = True
        else:
            error_msg = "ttft_timeout"
    except OSError as exc:
        error_msg = f"connect_error:{type(exc).__name__}"
    finally:
        try:
            conn.close()
        except Exception:
            pass
    total_ms = (time.monotonic() - t0) * 1000.0
    return {
        "http_status": http_status,
        "first_event_ms": round(first_event_ms, 2) if first_event_ms is not None else None,
        "first_reasoning_ms": round(first_reasoning_ms, 2) if first_reasoning_ms is not None else None,
        "first_content_ms": round(first_content_ms, 2) if first_content_ms is not None else None,
        "total_ms": round(total_ms, 2),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "prefix_reused": prefix_reused,
        "finish_reason": finish_reason,
        "any_events": any_events,
        "content_events": content_events,
        "malformed_events": malformed_events,
        "aborted_expected": aborted_expected,
        "done_seen": done_seen,
        "error": error_msg,
    }


def _stats_summary(vals: list[float]) -> dict[str, Any]:
    if not vals:
        return {"count": 0, "median": None, "min": None, "max": None, "p95": None}
    sv = sorted(vals)
    p95_idx = min(len(sv) - 1, max(0, int(math.ceil(0.95 * len(sv))) - 1))
    return {
        "count": len(sv),
        "median": round(statistics.median(sv), 2),
        "min": round(sv[0], 2),
        "max": round(sv[-1], 2),
        "p95": round(sv[p95_idx], 2),
    }


def _mem_slope_mib_per_req(samples: list[dict[str, Any]], role: str, field: str) -> float | None:
    pts: list[tuple[float, float]] = []
    for i, s in enumerate(samples):
        r = s.get(role) or {}
        st = r.get("status") or {}
        v = st.get(field)
        if v is not None:
            pts.append((float(i), float(v) / (1024.0 * 1024.0)))
    if len(pts) < 3:
        return None
    xm = sum(x for x, _ in pts) / len(pts)
    ym = sum(y for _, y in pts) / len(pts)
    num = sum((x - xm) * (y - ym) for x, y in pts)
    den = sum((x - xm) ** 2 for x, _ in pts)
    if den <= 0.0:
        return None
    return round(num / den, 4)


def build_summary(
    run_meta: dict[str, Any],
    records: list[dict[str, Any]],
    resources: list[dict[str, Any]],
) -> dict[str, Any]:
    ok_reqs = [r for r in records if r.get("ok") and not r.get("warmup") and not r.get("aborted_expected")]
    failed_reqs = [r for r in records if not r.get("ok") and not r.get("aborted_expected")]
    aborted_reqs = [r for r in records if r.get("aborted_expected")]
    by_label: dict[str, dict[str, Any]] = {}
    labels = sorted({r["label"] for r in ok_reqs})
    for lb in labels:
        grp = [r for r in ok_reqs if r["label"] == lb]
        ttfts = [r["first_content_ms"] for r in grp if r.get("first_content_ms") is not None]
        if not ttfts:
            ttfts = [r["first_event_ms"] for r in grp if r.get("first_event_ms") is not None]
        tots = [r["total_ms"] for r in grp if r.get("total_ms") is not None]
        by_label[lb] = {
            "count": len(grp),
            "ttft_ms": _stats_summary(ttfts),
            "total_ms": _stats_summary(tots),
        }
    return {
        "meta": run_meta,
        "total_requests": len(records),
        "ok_count": len(ok_reqs),
        "aborted_expected_count": len(aborted_reqs),
        "failed_count": len(failed_reqs),
        "pid_changes": sum(1 for r in records if r.get("pid_changed")),
        "by_label": by_label,
        "memory_slope_mib_per_sample": {
            "server_rss": _mem_slope_mib_per_req(resources, "server", "VmRSS"),
            "server_anon": _mem_slope_mib_per_req(resources, "server", "RssAnon"),
            "compute_rss": _mem_slope_mib_per_req(resources, "compute", "VmRSS"),
            "compute_anon": _mem_slope_mib_per_req(resources, "compute", "RssAnon"),
        },
        "failures": [{"rid": r.get("rid"), "label": r.get("label"), "error": r.get("error")} for r in failed_reqs[:20]],
    }


def compare_summaries(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    max_ttft_regression_pct: float = 15.0,
    max_total_regression_pct: float = 15.0,
    min_samples: int = 1,
) -> dict[str, Any]:
    bm = baseline.get("meta") or {}
    cm = candidate.get("meta") or {}
    for key in ("devices", "preset", "workload_sha"):
        if bm.get(key) != cm.get(key):
            return {
                "status": "incompatible",
                "reason": f"mismatch on {key}: baseline={bm.get(key)} candidate={cm.get(key)}",
                "labels": {},
            }
    verdicts: dict[str, Any] = {}
    overall = "pass"
    for lb, bstat in (baseline.get("by_label") or {}).items():
        cstat = (candidate.get("by_label") or {}).get(lb)
        if not cstat:
            verdicts[lb] = {"status": "inconclusive", "reason": "missing_in_candidate"}
            if overall == "pass":
                overall = "inconclusive"
            continue
        if bstat.get("count", 0) < min_samples or cstat.get("count", 0) < min_samples:
            verdicts[lb] = {"status": "inconclusive", "reason": "insufficient_samples"}
            if overall == "pass":
                overall = "inconclusive"
            continue
        bt = (bstat.get("ttft_ms") or {}).get("median")
        ct = (cstat.get("ttft_ms") or {}).get("median")
        bw = (bstat.get("total_ms") or {}).get("median")
        cw = (cstat.get("total_ms") or {}).get("median")
        t_pct = ((ct - bt) / bt * 100.0) if (bt and ct is not None and bt > 0) else None
        w_pct = ((cw - bw) / bw * 100.0) if (bw and cw is not None and bw > 0) else None
        st = "pass"
        if t_pct is not None and t_pct > max_ttft_regression_pct:
            st = "fail"
            overall = "fail"
        if w_pct is not None and w_pct > max_total_regression_pct:
            st = "fail"
            overall = "fail"
        verdicts[lb] = {
            "status": st,
            "ttft_pct": round(t_pct, 2) if t_pct is not None else None,
            "total_pct": round(w_pct, 2) if w_pct is not None else None,
        }
    return {"status": overall, "labels": verdicts}


def _wait_health(base_url: str, timeout_s: float, proc: subprocess.Popen[Any] | None = None) -> bool:
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    prefix = parsed.path.rstrip("/")
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if proc is not None and proc.poll() is not None:
            return False
        try:
            conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
            conn = conn_cls(host, port, timeout=2.0)
            conn.request("GET", f"{prefix}/health")
            resp = conn.getresponse()
            resp.read()
            conn.close()
            if resp.status == 200:
                return True
        except Exception:
            time.sleep(0.5)
    return False


def _default_workload() -> list[dict[str, Any]]:
    return [
        {"label": "anchor_short", "prompt": "Reply with OK only.", "max_tokens": 16, "temperature": 0.0, "thinking": False, "stream": True},
        {"label": "ja_chat", "prompt": "メモリ帯域とレイテンシの違いを日本語で3点にまとめてください。", "max_tokens": 96, "temperature": 0.7, "thinking": False, "stream": True},
        {"label": "en_tech", "prompt": "Explain why pinned host memory speeds up asynchronous H2D copies in 3 concise bullets.", "max_tokens": 96, "temperature": 0.0, "thinking": False, "stream": True},
        {"label": "cpp_code", "prompt": "Write a minimal C++20 ring buffer class with push and pop methods.", "max_tokens": 128, "temperature": 0.0, "thinking": False, "stream": True},
        {"label": "thinking_short", "prompt": "17 * 23 はいくつですか？手順を考えて答えてください。", "max_tokens": 128, "temperature": 0.0, "thinking": True, "stream": True},
        {"label": "stream_abort", "prompt": "List numbers from 1 to 100 separated by commas.", "max_tokens": 128, "temperature": 0.0, "thinking": False, "stream": True, "abort_after_content_events": 3},
        {"label": "recovery_after_abort", "prompt": "Reply with RECOVERED only.", "max_tokens": 16, "temperature": 0.0, "thinking": False, "stream": True},
    ]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="DeepSeek-V4.1 HTTP soak and regression harness")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--start-cmd", default=None)
    ap.add_argument("--model", default="deepseek-v4.1-flash-1214")
    ap.add_argument("--devices", default="unknown")
    ap.add_argument("--preset", default="manual")
    ap.add_argument("--workload-json", default=None)
    ap.add_argument("--requests", type=int, default=0)
    ap.add_argument("--duration-s", type=float, default=0.0)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--startup-timeout", type=float, default=300.0)
    ap.add_argument("--ttft-timeout", type=float, default=1800.0)
    ap.add_argument("--idle-timeout", type=float, default=120.0)
    ap.add_argument("--total-timeout", type=float, default=2400.0)
    ap.add_argument("--max-ttft-regression-pct", type=float, default=15.0)
    ap.add_argument("--max-total-regression-pct", type=float, default=15.0)
    ap.add_argument("--min-samples", type=int, default=1)
    ap.add_argument("--no-resource-sample", action="store_true")
    args = ap.parse_args(argv)

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    workload = json.loads(pathlib.Path(args.workload_json).read_text(encoding="utf-8")) if args.workload_json else _default_workload()
    workload_sha = hashlib.sha256(json.dumps(workload, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    run_id = uuid.uuid4().hex[:12]

    commit = "unknown"
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(pathlib.Path(__file__).resolve().parents[2]), "rev-parse", "--short", "HEAD"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        pass

    proc: subprocess.Popen[Any] | None = None
    lf = None
    server_log = out_dir / "server.log"
    if args.start_cmd:
        lf = open(server_log, "w", encoding="utf-8")
        proc = subprocess.Popen(
            args.start_cmd,
            shell=True,
            stdout=lf,
            stderr=lf,
            start_new_session=True,
        )

    try:
        if not _wait_health(args.url, args.startup_timeout, proc):
            sys.stderr.write("soak: server failed health check\n")
            return 2

        server_pid = proc.pid if proc is not None else None
        compute_pid = _find_compute_pid(server_pid) if server_pid is not None else None
        records: list[dict[str, Any]] = []
        resources: list[dict[str, Any]] = []
        rec_f = open(out_dir / "records.jsonl", "w", encoding="utf-8")
        res_f = open(out_dir / "resources.jsonl", "w", encoding="utf-8")
        t_start = time.monotonic()
        max_reqs = args.requests if args.requests > 0 else (len(workload) if args.duration_s <= 0 else 10**9)

        def run_one(rid: int, spec: dict[str, Any], is_warmup: bool) -> dict[str, Any]:
            nonlocal compute_pid
            prompt = spec["prompt"]
            prompt_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
            payload = {
                "model": args.model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": int(spec.get("max_tokens", 64)),
                "temperature": float(spec.get("temperature", 0.0)),
                "seed": args.seed + rid,
                "chat_template_kwargs": {"enable_thinking": bool(spec.get("thinking", False))},
            }
            if spec.get("stream", True):
                payload["stream_options"] = {"include_usage": True}

            before_res = None
            if not args.no_resource_sample:
                cur_comp = _find_compute_pid(server_pid) if server_pid is not None else None
                before_res = collect_resource_sample(server_pid, cur_comp)
                compute_pid = cur_comp

            res = execute_chat_request(
                args.url,
                payload,
                stream=bool(spec.get("stream", True)),
                ttft_timeout=float(spec.get("ttft_timeout", args.ttft_timeout)),
                idle_timeout=float(spec.get("idle_timeout", args.idle_timeout)),
                total_timeout=float(spec.get("total_timeout", args.total_timeout)),
                abort_after_content_events=spec.get("abort_after_content_events"),
                abort_after_any_events=spec.get("abort_after_any_events"),
                abort_after_seconds=spec.get("abort_after_seconds"),
            )

            pid_changed = False
            after_res = None
            comp_delta: dict[str, int | None] = {}
            if not args.no_resource_sample:
                after_comp = _find_compute_pid(server_pid) if server_pid is not None else None
                if compute_pid is not None and after_comp != compute_pid:
                    pid_changed = True
                after_res = collect_resource_sample(server_pid, after_comp)
                comp_delta = delta_counters(before_res, after_res, "compute")
                resources.append(after_res)
                res_f.write(json.dumps(after_res) + "\n")
                res_f.flush()

            ok = (res["error"] is None and res["http_status"] == 200) or res["aborted_expected"]
            rec = {
                "run_id": run_id,
                "rid": rid,
                "label": spec["label"],
                "warmup": is_warmup,
                "prompt_sha16": prompt_sha,
                "prompt_chars": len(prompt),
                "ok": ok,
                "pid_changed": pid_changed,
                "compute_delta": comp_delta,
                **res,
            }
            records.append(rec)
            rec_f.write(json.dumps(rec) + "\n")
            rec_f.flush()
            return rec

        for wi in range(args.warmup):
            run_one(-1 - wi, workload[0], True)

        rid = 1
        while rid <= max_reqs:
            if args.duration_s > 0.0 and (time.monotonic() - t_start) >= args.duration_s:
                break
            spec = workload[(rid - 1) % len(workload)]
            rec = run_one(rid, spec, False)
            if not rec["ok"]:
                print(json.dumps({"event": "req_fail", "rid": rid, "label": spec["label"], "error": rec["error"]}), flush=True)
            rid += 1

        rec_f.close()
        res_f.close()
        meta = {
            "run_id": run_id,
            "commit": commit,
            "devices": args.devices,
            "preset": args.preset,
            "workload_sha": workload_sha,
            "duration_s": round(time.monotonic() - t_start, 2),
            "resource_sampling": not args.no_resource_sample,
        }
        summary = build_summary(meta, records, resources)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

        exit_code = 0
        if summary["failed_count"] > 0 or summary["pid_changes"] > 0:
            exit_code = 1
        if args.baseline:
            base = json.loads(pathlib.Path(args.baseline).read_text(encoding="utf-8"))
            cmp_res = compare_summaries(
                base, summary,
                max_ttft_regression_pct=args.max_ttft_regression_pct,
                max_total_regression_pct=args.max_total_regression_pct,
                min_samples=args.min_samples,
            )
            summary["comparison"] = cmp_res
            (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            if cmp_res["status"] in ("fail", "incompatible"):
                exit_code = 1
        print(json.dumps(summary, indent=2))
        return exit_code
    finally:
        if proc is not None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
            try:
                os.killpg(proc.pid, 0)
                time.sleep(0.5)
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if lf is not None:
            lf.close()


if __name__ == "__main__":
    raise SystemExit(main())
