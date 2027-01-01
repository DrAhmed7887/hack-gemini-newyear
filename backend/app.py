"""FastAPI application for Say It My Way (contracts/api_contract.md + Round-2 hardening)."""

from __future__ import annotations

from collections import deque
import ipaddress
import json
from pathlib import Path
import threading
import time
from typing import Any, Callable

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.config import Settings, load_settings
from backend.confirmation import (
    UsedTokenStore,
    mint_candidate_set_token,
    mint_confirmation_token,
    verify_candidate_set_token,
    verify_confirmation_token,
)
from backend.demo_scenarios import get_starter_scenarios
from backend.gemini_service import GeminiService
from backend.schemas import (
    AnalysisResult,
    AnalyzeRequest,
    ConfirmRequest,
    ConfirmResponse,
    HealthModels,
    HealthResponse,
    LiveSessionRequest,
    LiveSessionResponse,
    RepairTurnRequest,
    RepairTurnResponse,
    ScenariosResponse,
    VoiceConfirmedRequest,
    VoiceConfirmedResponse,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
MAX_REQUEST_BODY_BYTES = 2_500_000


class MaxBodySizeMiddleware:
    """Pure ASGI middleware enforcing a strict request body cap (HTTP 413)."""

    def __init__(self, app: Any, max_bytes: int = MAX_REQUEST_BODY_BYTES) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        # Fast-path check on Content-Length header
        headers = scope.get("headers") or []
        for raw_key, raw_val in headers:
            if raw_key.lower() == b"content-length":
                try:
                    if int(raw_val.decode("ascii").strip()) > self.max_bytes:
                        await self._send_413(send)
                        return
                except ValueError:
                    pass
                break

        method = str(scope.get("method") or "GET").upper()
        if method in {"GET", "HEAD", "OPTIONS"}:
            await self.app(scope, receive, send)
            return

        # Read streamed body up to max_bytes + 1 before entering FastAPI
        chunks: list[bytes] = []
        total_bytes = 0
        more_body = True
        while more_body:
            message = await receive()
            msg_type = message.get("type")
            if msg_type == "http.disconnect":
                return
            if msg_type != "http.request":
                continue
            chunk = message.get("body") or b""
            total_bytes += len(chunk)
            if total_bytes > self.max_bytes:
                await self._send_413(send)
                return
            if chunk:
                chunks.append(chunk)
            more_body = bool(message.get("more_body", False))

        buffered = b"".join(chunks)
        body_sent = False

        async def replay_receive() -> dict[str, Any]:
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                return {"type": "http.request", "body": buffered, "more_body": False}
            return await receive()

        await self.app(scope, replay_receive, send)

    async def _send_413(self, send: Any) -> None:
        body = json.dumps(
            {"detail": f"Request body exceeds maximum allowed size of {self.max_bytes} bytes."}
        ).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


class PerIPRateLimiter:
    """Thread-safe per-IP sliding-window rate limiter for mutating and Live endpoints."""

    def __init__(
        self,
        *,
        mutating_rpm: int = 30,
        live_rpm: int = 3,
        live_rpd: int = 5,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.mutating_rpm = max(1, int(mutating_rpm))
        self.live_rpm = max(1, int(live_rpm))
        self.live_rpd = max(1, int(live_rpd))
        self._clock = clock or time.time
        self._lock = threading.Lock()
        self._mutating_minute: dict[str, deque[float]] = {}
        self._live_minute: dict[str, deque[float]] = {}
        self._live_day: dict[str, deque[float]] = {}

    @staticmethod
    def _prune(dq: deque[float], cutoff: float) -> None:
        while dq and dq[0] <= cutoff:
            dq.popleft()

    def check_mutating(self, client_ip: str) -> tuple[bool, str | None]:
        with self._lock:
            now = self._clock()
            dq = self._mutating_minute.setdefault(client_ip, deque())
            self._prune(dq, now - 60.0)
            if len(dq) >= self.mutating_rpm:
                return False, f"Rate limit exceeded ({self.mutating_rpm} requests/minute per IP)."
            dq.append(now)
            return True, None

    def check_live(self, client_ip: str) -> tuple[bool, str | None]:
        with self._lock:
            now = self._clock()
            m_dq = self._live_minute.setdefault(client_ip, deque())
            d_dq = self._live_day.setdefault(client_ip, deque())
            self._prune(m_dq, now - 60.0)
            self._prune(d_dq, now - 86400.0)
            if len(d_dq) >= self.live_rpd:
                return False, f"Live session daily per-IP limit exceeded ({self.live_rpd} requests/day)."
            if len(m_dq) >= self.live_rpm:
                return False, f"Live session per-IP rate limit exceeded ({self.live_rpm} requests/minute)."
            m_dq.append(now)
            d_dq.append(now)
            return True, None


def _is_internal_proxy_ip(candidate: str) -> bool:
    """Return True if candidate is an RFC1918/loopback/link-local internal ingress hop."""
    try:
        addr = ipaddress.ip_address(candidate)
    except ValueError:
        return False
    return addr.is_private or addr.is_loopback or addr.is_link_local


def _client_ip(request: Request, *, trust_proxy_headers: bool = False) -> str:
    """Resolve client IP safely: ignore XFF by default; behind Cloud Run / HF LB take last external hop."""
    if trust_proxy_headers:
        forwarded = request.headers.get("x-forwarded-for", "").strip()
        if forwarded:
            hops = [part.strip() for part in forwarded.split(",") if part.strip()]
            if hops:
                for hop in reversed(hops):
                    if not _is_internal_proxy_ip(hop):
                        return hop
                return hops[-1]
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


def create_app(
    settings: Settings | None = None,
    service: GeminiService | None = None,
    static_dist_dir: Path | None = None,
    ip_rate_limiter: PerIPRateLimiter | None = None,
    used_token_store: UsedTokenStore | None = None,
) -> FastAPI:
    """Create and configure the Say It My Way FastAPI application."""
    resolved_settings = settings or load_settings()
    resolved_service = service or GeminiService(resolved_settings)
    limiter = ip_rate_limiter or PerIPRateLimiter()
    used_tokens = used_token_store or UsedTokenStore()

    application = FastAPI(
        title="Say It My Way API",
        version="1.0.0",
        description=(
            "Everyday adult (18+) audio + 30-FPS lip-movement communication repair API. "
            "100% Free-Tier Gemini v1beta (`store=False`), cryptographically confirmation-gated "
            "voicing, strictly zero clinical diagnosis or medical advice."
        ),
    )

    application.add_middleware(MaxBodySizeMiddleware, max_bytes=MAX_REQUEST_BODY_BYTES)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(resolved_settings.cors_allowed_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
    )

    application.state.settings = resolved_settings
    application.state.gemini_service = resolved_service
    application.state.ip_rate_limiter = limiter
    application.state.used_token_store = used_tokens

    def _enforce_mutating_rate_limit(request: Request) -> str:
        ip = _client_ip(
            request,
            trust_proxy_headers=resolved_settings.trust_proxy_headers,
        )
        allowed, reason = limiter.check_mutating(ip)
        if not allowed:
            raise HTTPException(status_code=429, detail=reason)
        return ip

    @application.get("/api/health", response_model=HealthResponse)
    def get_health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            api_version="v1beta",
            gemini_key_configured=resolved_settings.gemini_key_configured,
            models=HealthModels(
                multimodal_candidates=resolved_settings.gemini_model,
                decision_gate=resolved_settings.decision_model,
                live_repair=resolved_settings.live_model,
                confirmed_tts=resolved_settings.tts_model,
            ),
            store_policy=False,
            live_quota_remaining_today=resolved_service.live_quota_remaining_today,
        )

    @application.get("/api/scenarios", response_model=ScenariosResponse)
    def get_scenarios() -> ScenariosResponse:
        signed_scenarios = []
        for sc in get_starter_scenarios():
            analysis = sc.precomputed_analysis
            cand_token, _ = mint_candidate_set_token(
                secret=resolved_settings.confirmation_hmac_secret,
                session_nonce=analysis.session_nonce,
                candidates=analysis.candidates,
                binary_repair_question=analysis.binary_repair_question,
                ttl_seconds=max(resolved_settings.confirmation_ttl_seconds, 3600),
            )
            signed_analysis = analysis.model_copy(update={"candidate_set_token": cand_token})
            signed_scenarios.append(sc.model_copy(update={"precomputed_analysis": signed_analysis}))
        return ScenariosResponse(scenarios=signed_scenarios)

    @application.post("/api/analyze", response_model=AnalysisResult)
    def post_analyze(req: AnalyzeRequest, request: Request) -> AnalysisResult:
        _enforce_mutating_rate_limit(request)
        try:
            return resolved_service.analyze(req)
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Gemini multimodal analysis failed: {type(exc).__name__}",
            ) from exc

    @application.post("/api/confirm", response_model=ConfirmResponse)
    def post_confirm(req: ConfirmRequest, request: Request) -> ConfirmResponse:
        _enforce_mutating_rate_limit(request)
        ok, reason, payload = verify_candidate_set_token(
            secret=resolved_settings.confirmation_hmac_secret,
            token=req.candidate_set_token,
            expected_session_nonce=req.session_nonce,
        )
        if not ok or payload is None:
            raise HTTPException(status_code=403, detail=reason)

        signed_candidates = payload["candidates"]
        matched = any(
            c["id"] == req.candidate_id and c["text"] == req.confirmed_text
            for c in signed_candidates
        )
        if not matched:
            raise HTTPException(
                status_code=403,
                detail="Confirmed candidate_id/text is not in the server-signed candidate set.",
            )

        token, issued_at = mint_confirmation_token(
            secret=resolved_settings.confirmation_hmac_secret,
            session_nonce=req.session_nonce,
            candidate_id=req.candidate_id,
            confirmed_text=req.confirmed_text,
            confirmation_method=req.confirmation_method,
            ttl_seconds=resolved_settings.confirmation_ttl_seconds,
        )
        return ConfirmResponse(
            confirmation_token=token,
            confirmed_text=req.confirmed_text,
            issued_at=issued_at,
            expires_in_seconds=resolved_settings.confirmation_ttl_seconds,
        )

    @application.post("/api/voice-confirmed", response_model=VoiceConfirmedResponse)
    def post_voice_confirmed(req: VoiceConfirmedRequest, request: Request) -> VoiceConfirmedResponse:
        _enforce_mutating_rate_limit(request)
        is_valid, reason = verify_confirmation_token(
            secret=resolved_settings.confirmation_hmac_secret,
            token=req.confirmation_token,
            expected_session_nonce=req.session_nonce,
            expected_confirmed_text=req.confirmed_text,
            used_token_store=used_tokens,
        )
        if not is_valid:
            raise HTTPException(status_code=403, detail=reason)

        try:
            return resolved_service.synthesize_confirmed_voice(req)
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Gemini TTS synthesis failed: {type(exc).__name__}",
            ) from exc

    @application.post("/api/live-session", response_model=LiveSessionResponse)
    def post_live_session(req: LiveSessionRequest, request: Request) -> LiveSessionResponse:
        ip = _enforce_mutating_rate_limit(request)
        live_allowed, live_reason = limiter.check_live(ip)
        if not live_allowed:
            raise HTTPException(status_code=429, detail=live_reason)

        ok, reason, payload = verify_candidate_set_token(
            secret=resolved_settings.confirmation_hmac_secret,
            token=req.candidate_set_token,
            expected_session_nonce=req.session_nonce,
        )
        if not ok or payload is None:
            raise HTTPException(status_code=403, detail=reason)

        verified_question = str(payload["binary_repair_question"])
        verified_candidates = [str(c["text"]) for c in payload["candidates"]]
        return resolved_service.create_live_session(
            req,
            verified_question=verified_question,
            verified_candidates=verified_candidates,
        )

    @application.post("/api/repair-turn", response_model=RepairTurnResponse)
    def post_repair_turn(req: RepairTurnRequest, request: Request) -> RepairTurnResponse:
        _enforce_mutating_rate_limit(request)
        ok, reason, payload = verify_candidate_set_token(
            secret=resolved_settings.confirmation_hmac_secret,
            token=req.candidate_set_token,
            expected_session_nonce=req.session_nonce,
        )
        if not ok or payload is None:
            raise HTTPException(status_code=403, detail=reason)

        verified_req = req.model_copy(
            update={
                "binary_repair_question": str(payload["binary_repair_question"]),
                "prior_candidates": [str(c["text"]) for c in payload["candidates"]],
            }
        )
        try:
            return resolved_service.repair_turn(verified_req)
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Gemini binary repair failed: {type(exc).__name__}",
            ) from exc

    # Static SPA serving when frontend/dist/index.html is built (Docker / Cloud Run)
    dist_dir = static_dist_dir or (REPO_ROOT / "frontend" / "dist")
    index_html = dist_dir / "index.html"
    if index_html.is_file():
        assets_dir = dist_dir / "assets"
        if assets_dir.is_dir():
            application.mount(
                "/assets",
                StaticFiles(directory=str(assets_dir)),
                name="frontend-assets",
            )

        @application.get("/{full_path:path}", include_in_schema=False)
        def serve_spa(full_path: str) -> FileResponse:
            if full_path == "api" or full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="API route not found.")
            candidate_file = (dist_dir / full_path).resolve()
            if (
                full_path
                and candidate_file.is_file()
                and dist_dir.resolve() in candidate_file.parents
            ):
                return FileResponse(str(candidate_file))
            return FileResponse(str(index_html))

    return application


app = create_app()
