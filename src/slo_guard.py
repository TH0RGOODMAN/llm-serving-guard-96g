#!/usr/bin/env python3
"""
SLO-Guard: Non-Intrusive Dual-Lane Admission & KV-Waterline QoS Proxy for LLM Serving
=====================================================================================
Architecture Overview:
1. TelemetryMonitor (`_poll_vllm_metrics`):
   Asynchronously polls the upstream `/metrics` endpoint every 200 ms to track real-time
   `gpu_cache_usage_perc`, `num_requests_waiting`, and cumulative `num_preemptions_total`.
2. Token-Aware Dual-Lane Isolation (`fast_sem` vs `heavy_sem`):
   Routes interactive short prompts (estimated tokens <= `short_prompt_threshold`) through
   an isolated fast lane while bounding concurrent heavy prefill/decode requests (`max_heavy_inflight`)
   to prevent Head-of-Line (HoL) batch starvation.
3. Waterline & Backlog Graceful Degradation:
   - NORMAL   (KV < `degrade_kv_watermark` and low heavy backlog): pass-through.
   - DEGRADED (KV >= `degrade_kv_watermark` or heavy queue backlog >= 2): dynamically clamps
     per-request `max_tokens` on heavy jobs to accelerate queue drain and preserve KV headroom.
   - CRITICAL (KV >= `critical_kv_watermark` and deep heavy backlog): fast-fails excess heavy
     arrivals with HTTP 503 + `Retry-After` to protect interactive SLO attainment.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from dataclasses import dataclass, asdict
from typing import Any

import aiohttp
from aiohttp import web


def estimate_tokens(messages: list[dict[str, Any]]) -> int:
    """轻量估算输入消息 Token 数（不引入额外分词器阻塞事件循环，中英文混合约 3.2 字符/Token）。"""
    total_chars = 0
    for m in messages or []:
        content = m.get("content", "")
        if isinstance(content, str):
            total_chars += len(content)
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    total_chars += len(item["text"])
    return max(1, int(total_chars / 3.2))


@dataclass
class GuardConfig:
    backend_url: str = "http://127.0.0.1:8000"
    listen_host: str = "127.0.0.1"
    listen_port: int = 8080
    short_prompt_threshold: int = 1024
    max_fast_inflight: int = 24
    max_heavy_inflight: int = 2
    enable_waterline_degradation: bool = True
    degrade_kv_watermark: float = 0.70
    critical_kv_watermark: float = 0.88
    degraded_heavy_max_tokens: int = 128
    heavy_queue_timeout_s: float = 45.0


@dataclass
class GuardMetrics:
    total_requests: int = 0
    fast_lane_requests: int = 0
    heavy_lane_requests: int = 0
    degraded_requests: int = 0
    shed_requests: int = 0
    latest_kv_usage: float = 0.0
    peak_kv_usage: float = 0.0
    latest_waiting: int = 0
    latest_preemptions: int = 0


_RE_KV = re.compile(r"^vllm:(?:gpu_cache_usage_perc|kv_cache_usage_perc)\S*\s+([0-9.eE+-]+)", re.MULTILINE)
_RE_WAIT = re.compile(r"^vllm:num_requests_waiting\S*\s+([0-9.eE+-]+)", re.MULTILINE)
_RE_PREEMPT = re.compile(r"^vllm:num_preemptions_total\S*\s+([0-9.eE+-]+)", re.MULTILINE)


class SLOGuardProxy:
    def __init__(self, cfg: GuardConfig) -> None:
        self.cfg = cfg
        self.metrics = GuardMetrics()
        self.fast_sem = asyncio.Semaphore(cfg.max_fast_inflight)
        self.heavy_sem = asyncio.Semaphore(cfg.max_heavy_inflight)
        self.heavy_waiters = 0
        self._session: aiohttp.ClientSession | None = None
        self._poll_task: asyncio.Task[None] | None = None

    async def start(self, app: web.Application) -> None:
        timeout = aiohttp.ClientTimeout(total=300, connect=10, sock_read=240)
        connector = aiohttp.TCPConnector(limit=128, keepalive_timeout=60)
        self._session = aiohttp.ClientSession(timeout=timeout, connector=connector)
        self._poll_task = asyncio.create_task(self._poll_vllm_metrics())

    async def cleanup(self, app: web.Application) -> None:
        if self._poll_task:
            self._poll_task.cancel()
        if self._session:
            await self._session.close()

    async def _poll_vllm_metrics(self) -> None:
        url = f"{self.cfg.backend_url.rstrip('/')}/metrics"
        while True:
            try:
                assert self._session is not None
                async with self._session.get(url, timeout=aiohttp.ClientTimeout(total=2.0)) as resp:
                    if resp.status == 200:
                        txt = await resp.text()
                        m_kv = _RE_KV.search(txt)
                        if m_kv:
                            val = float(m_kv.group(1))
                            self.metrics.latest_kv_usage = val
                            if val > self.metrics.peak_kv_usage:
                                self.metrics.peak_kv_usage = val
                        m_w = _RE_WAIT.search(txt)
                        if m_w:
                            self.metrics.latest_waiting = int(float(m_w.group(1)))
                        m_p = _RE_PREEMPT.search(txt)
                        if m_p:
                            self.metrics.latest_preemptions = int(float(m_p.group(1)))
            except asyncio.CancelledError:
                break
            except Exception:
                pass
            await asyncio.sleep(0.2)

    async def handle_stats(self, request: web.Request) -> web.Response:
        return web.json_response({
            "config": asdict(self.cfg),
            "metrics": asdict(self.metrics),
            "heavy_waiters": self.heavy_waiters,
        })

    async def handle_reset(self, request: web.Request) -> web.Response:
        self.metrics = GuardMetrics(
            latest_kv_usage=self.metrics.latest_kv_usage,
            latest_preemptions=self.metrics.latest_preemptions,
        )
        return web.json_response({"ok": True})

    async def handle_chat_completions(self, request: web.Request) -> web.StreamResponse:
        try:
            body = await request.json()
        except Exception:
            return web.json_response(
                {"error": {"message": "Invalid JSON request body", "type": "invalid_request_error"}},
                status=400,
            )
        if not isinstance(body, dict):
            return web.json_response(
                {"error": {"message": "JSON body must be an object", "type": "invalid_request_error"}},
                status=400,
            )

        self.metrics.total_requests += 1

        est_prompt_toks = estimate_tokens(body.get("messages") or [])
        is_heavy = est_prompt_toks > self.cfg.short_prompt_threshold

        if is_heavy:
            self.metrics.heavy_lane_requests += 1
            # CRITICAL 状态过载快速保护（防止重型请求雪崩拖死整台实例）
            if (
                self.cfg.enable_waterline_degradation
                and self.metrics.latest_kv_usage >= self.cfg.critical_kv_watermark
                and self.heavy_waiters >= self.cfg.max_heavy_inflight * 4
            ):
                self.metrics.shed_requests += 1
                return web.json_response(
                    {"error": {"message": "SLO-Guard overload protection: KV cache critical", "type": "overload"}},
                    status=503,
                    headers={"Retry-After": "2"},
                )

            self.heavy_waiters += 1
            try:
                await asyncio.wait_for(self.heavy_sem.acquire(), timeout=self.cfg.heavy_queue_timeout_s)
            except asyncio.TimeoutError:
                self.metrics.shed_requests += 1
                return web.json_response(
                    {"error": {"message": "SLO-Guard heavy queue timeout", "type": "timeout"}},
                    status=503,
                )
            finally:
                self.heavy_waiters -= 1

            sem = self.heavy_sem
            # DEGRADED 状态优雅降级：动态收紧重型请求单次最大输出长度（兼容 max_tokens 与 max_completion_tokens）
            if self.cfg.enable_waterline_degradation and (
                self.metrics.latest_kv_usage >= self.cfg.degrade_kv_watermark or self.heavy_waiters >= 2
            ):
                tok_key = "max_completion_tokens" if "max_completion_tokens" in body else "max_tokens"
                orig_max = int(body.get(tok_key) or body.get("max_tokens") or 512)
                if orig_max > self.cfg.degraded_heavy_max_tokens:
                    body[tok_key] = self.cfg.degraded_heavy_max_tokens
                    if "max_tokens" in body and tok_key != "max_tokens":
                        body["max_tokens"] = min(int(body["max_tokens"]), self.cfg.degraded_heavy_max_tokens)
                    self.metrics.degraded_requests += 1
        else:
            self.metrics.fast_lane_requests += 1
            await self.fast_sem.acquire()
            sem = self.fast_sem

        try:
            assert self._session is not None
            upstream_url = f"{self.cfg.backend_url.rstrip('/')}/v1/chat/completions"
            headers = {"Content-Type": "application/json"}
            if "Authorization" in request.headers:
                headers["Authorization"] = request.headers["Authorization"]

            async with self._session.post(upstream_url, json=body, headers=headers) as up_resp:
                if not body.get("stream", False) or up_resp.status != 200:
                    raw = await up_resp.read()
                    return web.Response(body=raw, status=up_resp.status, content_type=up_resp.content_type)

                stream_resp = web.StreamResponse(
                    status=200,
                    reason="OK",
                    headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"},
                )
                await stream_resp.prepare(request)
                async for chunk in up_resp.content.iter_any():
                    if chunk:
                        await stream_resp.write(chunk)
                await stream_resp.write_eof()
                return stream_resp
        except aiohttp.ClientError as exc:
            return web.json_response(
                {"error": {"message": f"Upstream serving engine unreachable: {exc}", "type": "upstream_error"}},
                status=502,
            )
        finally:
            sem.release()


def create_app(cfg: GuardConfig) -> web.Application:
    proxy = SLOGuardProxy(cfg)
    app = web.Application()
    app.on_startup.append(proxy.start)
    app.on_cleanup.append(proxy.cleanup)
    app.router.add_get("/guard/stats", proxy.handle_stats)
    app.router.add_post("/guard/reset", proxy.handle_reset)
    app.router.add_post("/v1/chat/completions", proxy.handle_chat_completions)
    return app


def main() -> None:
    p = argparse.ArgumentParser(description="SLO-Guard Adaptive LLM Reverse Proxy")
    p.add_argument("--backend", default="http://127.0.0.1:8000")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--short-threshold", type=int, default=1024)
    p.add_argument("--max-fast", type=int, default=24)
    p.add_argument("--max-heavy", type=int, default=2)
    p.add_argument("--disable-degradation", action="store_true")
    p.add_argument("--degrade-kv", type=float, default=0.70)
    p.add_argument("--degraded-max-tokens", type=int, default=128)
    args = p.parse_args()

    cfg = GuardConfig(
        backend_url=args.backend,
        listen_host=args.host,
        listen_port=args.port,
        short_prompt_threshold=args.short_threshold,
        max_fast_inflight=args.max_fast,
        max_heavy_inflight=args.max_heavy,
        enable_waterline_degradation=not args.disable_degradation,
        degrade_kv_watermark=args.degrade_kv,
        degraded_heavy_max_tokens=args.degraded_max_tokens,
    )
    web.run_app(create_app(cfg), host=cfg.listen_host, port=cfg.listen_port, print=None)


if __name__ == "__main__":
    main()
