"""FastAPI application for Say It My Way (contracts/api_contract.md)."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.config import Settings, load_settings
from backend.confirmation import mint_confirmation_token, verify_confirmation_token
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


def create_app(
    settings: Settings | None = None,
    service: GeminiService | None = None,
    static_dist_dir: Path | None = None,
) -> FastAPI:
    """Create and configure the Say It My Way FastAPI application."""
    resolved_settings = settings or load_settings()
    resolved_service = service or GeminiService(resolved_settings)

    application = FastAPI(
        title="Say It My Way API",
        version="1.0.0",
        description=(
            "Everyday adult (18+) audio + 30-FPS lip-movement communication repair API. "
            "100% Free-Tier Gemini v1beta (`store=False`), cryptographically confirmation-gated "
            "voicing, strictly zero clinical diagnosis or medical advice."
        ),
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.state.settings = resolved_settings
    application.state.gemini_service = resolved_service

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
        return ScenariosResponse(scenarios=get_starter_scenarios())

    @application.post("/api/analyze", response_model=AnalysisResult)
    def post_analyze(req: AnalyzeRequest) -> AnalysisResult:
        try:
            return resolved_service.analyze(req)
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Gemini multimodal analysis failed: {type(exc).__name__}",
            ) from exc

    @application.post("/api/confirm", response_model=ConfirmResponse)
    def post_confirm(req: ConfirmRequest) -> ConfirmResponse:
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
    def post_voice_confirmed(req: VoiceConfirmedRequest) -> VoiceConfirmedResponse:
        is_valid, reason = verify_confirmation_token(
            secret=resolved_settings.confirmation_hmac_secret,
            token=req.confirmation_token,
            expected_session_nonce=req.session_nonce,
            expected_confirmed_text=req.confirmed_text,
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
    def post_live_session(req: LiveSessionRequest) -> LiveSessionResponse:
        return resolved_service.create_live_session(req)

    @application.post("/api/repair-turn", response_model=RepairTurnResponse)
    def post_repair_turn(req: RepairTurnRequest) -> RepairTurnResponse:
        try:
            return resolved_service.repair_turn(req)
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
