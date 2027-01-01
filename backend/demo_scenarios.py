"""Five deterministic Click-1 starter scenarios with synthesized 16 kHz mono PCM WAV previews.

Strictly everyday adult (18+) communication repair: zero clinical diagnosis or medical advice.
"""

from __future__ import annotations

import base64
import hashlib
import io
import wave
from functools import lru_cache

import numpy as np

from backend.kinematics import synthesize_scenario_kinematics
from backend.schemas import (
    AnalysisResult,
    AudioOnlyBaseline,
    CandidateItem,
    DecisionGateResult,
    NoulGateScore,
    RoutingActionScore,
    ScenarioItem,
)

SAMPLE_RATE_HZ = 16000


def synthesize_speech_like_wav_b64(
    *,
    seed_key: str,
    duration_ms: int,
    f0_hz: float,
    formants_hz: tuple[float, float, float],
    bilabial_windows_ms: list[tuple[int, int]],
    noise_level: float = 0.035,
) -> str:
    """Synthesize a valid deterministic 16 kHz mono 16-bit PCM WAV using pure NumPy."""
    n_samples = max(1, int(SAMPLE_RATE_HZ * (duration_ms / 1000.0)))
    t = np.arange(n_samples, dtype=np.float64) / SAMPLE_RATE_HZ

    # Deterministic seed from scenario key
    seed_int = int.from_bytes(hashlib.sha256(seed_key.encode("utf-8")).digest()[:4], "little")
    rng = np.random.default_rng(seed_int)

    # Smooth F0 pitch contour + syllable amplitude modulation
    f0_contour = f0_hz * (1.0 + 0.08 * np.sin(2.0 * np.pi * 0.9 * t) - 0.06 * (t / max(t[-1], 1e-3)))
    phase = 2.0 * np.pi * np.cumsum(f0_contour) / SAMPLE_RATE_HZ

    # Voiced glottal source + 3 vowel formant resonances
    f1, f2, f3 = formants_hz
    f1_mod = f1 * (1.0 + 0.12 * np.sin(2.0 * np.pi * 2.1 * t))
    f2_mod = f2 * (1.0 + 0.15 * np.cos(2.0 * np.pi * 1.7 * t))
    f3_mod = f3 * (1.0 + 0.05 * np.sin(2.0 * np.pi * 1.3 * t))

    voiced = (
        0.42 * np.sin(phase)
        + 0.28 * np.sin(2.0 * np.pi * np.cumsum(f1_mod) / SAMPLE_RATE_HZ)
        + 0.18 * np.sin(2.0 * np.pi * np.cumsum(f2_mod) / SAMPLE_RATE_HZ)
        + 0.08 * np.sin(2.0 * np.pi * np.cumsum(f3_mod) / SAMPLE_RATE_HZ)
    )

    # Natural syllable phrasing envelope with fade-in/fade-out
    syllable_env = 0.55 + 0.45 * np.sin(2.0 * np.pi * 2.8 * t) ** 2
    fade_samples = min(int(0.04 * SAMPLE_RATE_HZ), n_samples // 4)
    edge_env = np.ones(n_samples, dtype=np.float64)
    if fade_samples > 0:
        ramp = np.linspace(0.0, 1.0, fade_samples)
        edge_env[:fade_samples] = ramp
        edge_env[-fade_samples:] = ramp[::-1]

    # Bilabial closure dips (quiet consonant airflow during lip seal windows)
    closure_env = np.ones(n_samples, dtype=np.float64)
    for start_ms, end_ms in bilabial_windows_ms:
        s_idx = max(0, int(SAMPLE_RATE_HZ * (start_ms / 1000.0)))
        e_idx = min(n_samples, int(SAMPLE_RATE_HZ * (end_ms / 1000.0)))
        if e_idx > s_idx:
            closure_env[s_idx:e_idx] = 0.14

    # Low-pass-ish room noise via simple 3-tap moving average
    raw_noise = rng.normal(0.0, noise_level, size=n_samples)
    room_noise = np.convolve(raw_noise, np.array([0.25, 0.5, 0.25]), mode="same")

    signal = 0.48 * voiced * syllable_env * edge_env * closure_env + room_noise
    peak = float(np.max(np.abs(signal)))
    if peak > 0.92:
        signal = signal * (0.92 / peak)

    pcm16 = np.clip(signal * 32767.0, -32768, 32767).astype("<i2")

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE_HZ)
        wf.writeframes(pcm16.tobytes())

    return base64.b64encode(buf.getvalue()).decode("ascii")


@lru_cache(maxsize=1)
def get_starter_scenarios() -> list[ScenarioItem]:
    """Build and cache the 5 Click-1 scripted illustrative scenarios."""
    scenarios: list[ScenarioItem] = []

    # Scenario 1: Chair & heel discomfort (flagship negation flip guard)
    s1_windows = [(420, 560), (980, 1080), (1560, 1650)]
    scenarios.append(
        ScenarioItem(
            id="chair_heel_negation",
            title="Chair & heel discomfort",
            is_honesty_limit_case=False,
            context_note="Adult speaker at home with quiet speech and background room noise",
            intended_meaning="Don't move my chair, my heel hurts.",
            audio_only_baseline=AudioOnlyBaseline(
                transcript="Move my chair.",
                failure_mode=(
                    "Weak nasal negation ('don't') dropped under noise -> polarity "
                    "inverted into opposite action."
                ),
            ),
            duration_ms=2400,
            bilabial_window_ms=(420, 560),
            kinematics=synthesize_scenario_kinematics(
                duration_ms=2400,
                bilabial_windows_ms=s1_windows,
                mouth_close_peak=0.81,
                mouth_pucker_peak=0.24,
                jaw_open_peak=0.46,
                head_shake=True,
                head_nod=False,
                spread_bias=0.48,
            ),
            sample_audio_wav_b64=synthesize_speech_like_wav_b64(
                seed_key="chair_heel_negation",
                duration_ms=2400,
                f0_hz=134.0,
                formants_hz=(520.0, 1840.0, 2550.0),
                bilabial_windows_ms=s1_windows,
                noise_level=0.045,
            ),
            precomputed_analysis=AnalysisResult(
                session_nonce="demo_chair_heel_negation",
                source="scripted_illustrative_trace",
                model_used="scripted-fixture",
                decision_model_used="scripted-fixture",
                candidates=[
                    CandidateItem(
                        id="cand_1",
                        rank=1,
                        text="Don't move my chair, my heel hurts.",
                        viseme_match_note=(
                            "Lateral head-shake negation + pre-bilabial nasal onset before shared "
                            "140 ms /m/ seals on 'move' / 'my' + unrounded spread vowel on 'heel'."
                        ),
                    ),
                    CandidateItem(
                        id="cand_2",
                        rank=2,
                        text="Don't move me yet, wait a minute.",
                        viseme_match_note=(
                            "Matches head-shake refusal and bilabial closure, alternative trailing phrase."
                        ),
                    ),
                    CandidateItem(
                        id="cand_3",
                        rank=3,
                        text="Move my chair closer, please.",
                        viseme_match_note=(
                            "Acoustic match without negation; shown for speaker choice, blocked from auto-voicing."
                        ),
                    ),
                ],
                viseme_rationale=(
                    "'Move my chair' and 'Don't move my chair' share the same 140 ms bilabial /m/ "
                    "seals on 'move' and 'my'; it is the lateral head-shake oscillation (headYaw) "
                    "plus pre-bilabial nasal negation onset that contradicts the affirmative guess."
                ),
                binary_repair_question="Are you asking us NOT to move your chair right now?",
                decision_gate=DecisionGateResult(
                    lip_audio_conflict=NoulGateScore(noul=0.91, confidence=0.91),
                    negation_flip_risk=NoulGateScore(noul=0.94, confidence=0.94),
                    routing_action=RoutingActionScore(
                        choice="highlight_negation_guard",
                        confidence=0.88,
                        probabilities={
                            "confirm_3_cards": 0.09,
                            "highlight_negation_guard": 0.88,
                            "binary_yes_no_first": 0.03,
                        },
                    ),
                    auto_voice_allowed=False,
                ),
            ),
        )
    )

    # Scenario 2: Water, not coffee (lip rounding /w/ + head shake)
    s2_windows = [(880, 990)]
    scenarios.append(
        ScenarioItem(
            id="water_not_coffee",
            title="Water, not coffee",
            is_honesty_limit_case=False,
            context_note="Kitchen table conversation with kettle noise and soft initial consonant",
            intended_meaning="Water, not coffee.",
            audio_only_baseline=AudioOnlyBaseline(
                transcript="Hot coffee.",
                failure_mode=(
                    "Soft rounded /w/ in 'water' and brief 'not' blurred into 'Hot coffee', "
                    "dropping the contrast negation."
                ),
            ),
            duration_ms=2100,
            bilabial_window_ms=(880, 990),
            kinematics=synthesize_scenario_kinematics(
                duration_ms=2100,
                bilabial_windows_ms=s2_windows,
                mouth_close_peak=0.64,
                mouth_pucker_peak=0.78,
                jaw_open_peak=0.52,
                pucker_window_ms=(180, 480),
                head_shake=True,
                head_nod=False,
                spread_bias=0.34,
            ),
            sample_audio_wav_b64=synthesize_speech_like_wav_b64(
                seed_key="water_not_coffee",
                duration_ms=2100,
                f0_hz=148.0,
                formants_hz=(570.0, 920.0, 2410.0),
                bilabial_windows_ms=s2_windows,
                noise_level=0.04,
            ),
            precomputed_analysis=AnalysisResult(
                session_nonce="demo_water_not_coffee",
                source="scripted_illustrative_trace",
                model_used="scripted-fixture",
                decision_model_used="scripted-fixture",
                candidates=[
                    CandidateItem(
                        id="cand_1",
                        rank=1,
                        text="Water, not coffee.",
                        viseme_match_note=(
                            "Strong early lip rounding (/w/, mouthPucker 0.78) plus head-shake "
                            "negation on the second phrase."
                        ),
                    ),
                    CandidateItem(
                        id="cand_2",
                        rank=2,
                        text="Warm water, please.",
                        viseme_match_note=(
                            "Matches initial lip rounding /w/ without contrast negation."
                        ),
                    ),
                    CandidateItem(
                        id="cand_3",
                        rank=3,
                        text="Hot coffee, please.",
                        viseme_match_note=(
                            "Audio-only baseline guess; conflicts with early /w/ rounding and head shake."
                        ),
                    ),
                ],
                viseme_rationale=(
                    "30-FPS lip landmarks recorded pronounced lip pucker (/w/) at onset and "
                    "a mid-utterance head shake, contradicting the audio-only 'Hot coffee' guess."
                ),
                binary_repair_question="Do you want water instead of coffee?",
                decision_gate=DecisionGateResult(
                    lip_audio_conflict=NoulGateScore(noul=0.89, confidence=0.89),
                    negation_flip_risk=NoulGateScore(noul=0.92, confidence=0.92),
                    routing_action=RoutingActionScore(
                        choice="highlight_negation_guard",
                        confidence=0.86,
                        probabilities={
                            "confirm_3_cards": 0.11,
                            "highlight_negation_guard": 0.86,
                            "binary_yes_no_first": 0.03,
                        },
                    ),
                    auto_voice_allowed=False,
                ),
            ),
        )
    )

    # Scenario 3: No, leave the light off (head-shake refusal + labiodental /f/)
    s3_windows = [(1460, 1580)]
    scenarios.append(
        ScenarioItem(
            id="light_off_headshake",
            title="Leave the light off",
            is_honesty_limit_case=False,
            context_note="Evening living room with quiet voice and TV hum",
            intended_meaning="No, leave the light off.",
            audio_only_baseline=AudioOnlyBaseline(
                transcript="Leave the light on.",
                failure_mode=(
                    "Quiet initial 'No' and final unvoiced /f/ in 'off' misheard as 'on', "
                    "reversing the requested room setting."
                ),
            ),
            duration_ms=2200,
            bilabial_window_ms=(1460, 1580),
            kinematics=synthesize_scenario_kinematics(
                duration_ms=2200,
                bilabial_windows_ms=s3_windows,
                mouth_close_peak=0.69,
                mouth_pucker_peak=0.41,
                jaw_open_peak=0.49,
                pucker_window_ms=(140, 380),
                head_shake=True,
                head_nod=False,
                spread_bias=0.42,
            ),
            sample_audio_wav_b64=synthesize_speech_like_wav_b64(
                seed_key="light_off_headshake",
                duration_ms=2200,
                f0_hz=128.0,
                formants_hz=(490.0, 1320.0, 2480.0),
                bilabial_windows_ms=s3_windows,
                noise_level=0.042,
            ),
            precomputed_analysis=AnalysisResult(
                session_nonce="demo_light_off_headshake",
                source="scripted_illustrative_trace",
                model_used="scripted-fixture",
                decision_model_used="scripted-fixture",
                candidates=[
                    CandidateItem(
                        id="cand_1",
                        rank=1,
                        text="No, leave the light off.",
                        viseme_match_note=(
                            "Clear lateral head-shake refusal + final lower-lip constriction for /f/ in 'off'."
                        ),
                    ),
                    CandidateItem(
                        id="cand_2",
                        rank=2,
                        text="Please dim the light down.",
                        viseme_match_note=(
                            "Preserves preference for darker room with lower-lip closure."
                        ),
                    ),
                    CandidateItem(
                        id="cand_3",
                        rank=3,
                        text="Leave the light on.",
                        viseme_match_note=(
                            "Audio-only guess; conflicts with head-shake negation cue."
                        ),
                    ),
                ],
                viseme_rationale=(
                    "Head-shake yaw oscillation and final lip constriction indicate a refusal "
                    "('off') rather than an affirmative 'on'."
                ),
                binary_repair_question="Do you want the light kept OFF?",
                decision_gate=DecisionGateResult(
                    lip_audio_conflict=NoulGateScore(noul=0.84, confidence=0.84),
                    negation_flip_risk=NoulGateScore(noul=0.95, confidence=0.95),
                    routing_action=RoutingActionScore(
                        choice="highlight_negation_guard",
                        confidence=0.91,
                        probabilities={
                            "confirm_3_cards": 0.07,
                            "highlight_negation_guard": 0.91,
                            "binary_yes_no_first": 0.02,
                        },
                    ),
                    auto_voice_allowed=False,
                ),
            ),
        )
    )

    # Scenario 4: Too loud, close the door please
    s4_windows = [(1720, 1840)]
    scenarios.append(
        ScenarioItem(
            id="too_loud_door",
            title="Too loud, close the door",
            is_honesty_limit_case=False,
            context_note="Home office doorway with hallway chatter",
            intended_meaning="Too loud, close the door please.",
            audio_only_baseline=AudioOnlyBaseline(
                transcript="Two hours more please.",
                failure_mode=(
                    "Hallway noise blurred 'loud, close the door' into 'hours more', "
                    "missing the lip rounding and jaw-opening transitions."
                ),
            ),
            duration_ms=2500,
            bilabial_window_ms=(1720, 1840),
            kinematics=synthesize_scenario_kinematics(
                duration_ms=2500,
                bilabial_windows_ms=s4_windows,
                mouth_close_peak=0.79,
                mouth_pucker_peak=0.74,
                jaw_open_peak=0.64,
                pucker_window_ms=(150, 420),
                head_shake=False,
                head_nod=False,
                spread_bias=0.45,
            ),
            sample_audio_wav_b64=synthesize_speech_like_wav_b64(
                seed_key="too_loud_door",
                duration_ms=2500,
                f0_hz=142.0,
                formants_hz=(610.0, 1180.0, 2500.0),
                bilabial_windows_ms=s4_windows,
                noise_level=0.05,
            ),
            precomputed_analysis=AnalysisResult(
                session_nonce="demo_too_loud_door",
                source="scripted_illustrative_trace",
                model_used="scripted-fixture",
                decision_model_used="scripted-fixture",
                candidates=[
                    CandidateItem(
                        id="cand_1",
                        rank=1,
                        text="Too loud, close the door please.",
                        viseme_match_note=(
                            "Rounded /u/ on 'too' + wide jaw opening on 'loud' + single "
                            "final bilabial /p/ on 'please' (no mid-phrase /m/ for 'more')."
                        ),
                    ),
                    CandidateItem(
                        id="cand_2",
                        rank=2,
                        text="Could you close the door please?",
                        viseme_match_note=(
                            "Matches door-closing request and final bilabial /p/."
                        ),
                    ),
                    CandidateItem(
                        id="cand_3",
                        rank=3,
                        text="Two hours more please.",
                        viseme_match_note=(
                            "Audio-only guess; lacks the mid-phrase bilabial seal expected for 'more'."
                        ),
                    ),
                ],
                viseme_rationale=(
                    "30-FPS lip landmarks show only one bilabial closure at the end ('please') "
                    "and no mid-utterance /m/ seal required by 'more', favoring 'close the door please'."
                ),
                binary_repair_question="Are you asking to close the door because it is too loud?",
                decision_gate=DecisionGateResult(
                    lip_audio_conflict=NoulGateScore(noul=0.82, confidence=0.82),
                    negation_flip_risk=NoulGateScore(noul=0.14, confidence=0.86),
                    routing_action=RoutingActionScore(
                        choice="confirm_3_cards",
                        confidence=0.84,
                        probabilities={
                            "confirm_3_cards": 0.84,
                            "highlight_negation_guard": 0.05,
                            "binary_yes_no_first": 0.11,
                        },
                    ),
                    auto_voice_allowed=False,
                ),
            ),
        )
    )

    # Scenario 5: Honesty limit case: intra-viseme bilabial /p, b, m/ ambiguity
    s5_windows = [(160, 290), (620, 740), (1080, 1220), (1540, 1660)]
    scenarios.append(
        ScenarioItem(
            id="bilabial_pill_bill_limit",
            title="A case our system got wrong: /p, b, m/ homophony",
            is_honesty_limit_case=True,
            context_note=(
                "Honesty limit case: desk request with intra-viseme bilabial stops "
                "('pill' vs 'bill' vs 'mill', same visual seal as 'pat / bat / mat')"
            ),
            intended_meaning="Bring my pill box.",
            audio_only_baseline=AudioOnlyBaseline(
                transcript="Bring my bill folder.",
                failure_mode=(
                    "Intra-viseme limit: /p/, /b/, and /m/ share an identical 30-FPS bilabial "
                    "lip seal (just like 'pat vs bat vs mat'). Visual lips alone cannot separate "
                    "voicing or nasality, so Say It My Way abstains and asks 1 binary question."
                ),
            ),
            duration_ms=2300,
            bilabial_window_ms=(1080, 1220),
            kinematics=synthesize_scenario_kinematics(
                duration_ms=2300,
                bilabial_windows_ms=s5_windows,
                mouth_close_peak=0.86,
                mouth_pucker_peak=0.21,
                jaw_open_peak=0.41,
                head_shake=False,
                head_nod=False,
                spread_bias=0.51,
            ),
            sample_audio_wav_b64=synthesize_speech_like_wav_b64(
                seed_key="bilabial_pill_bill_limit",
                duration_ms=2300,
                f0_hz=138.0,
                formants_hz=(430.0, 1980.0, 2610.0),
                bilabial_windows_ms=s5_windows,
                noise_level=0.055,
            ),
            precomputed_analysis=AnalysisResult(
                session_nonce="demo_bilabial_pill_bill_limit",
                source="scripted_illustrative_trace",
                model_used="scripted-fixture",
                decision_model_used="scripted-fixture",
                candidates=[
                    CandidateItem(
                        id="cand_1",
                        rank=1,
                        text="Bring my bill folder.",
                        viseme_match_note=(
                            "Ranked #1 erroneously under noise: /b/ shares the exact same "
                            "140 ms bilabial seal as /p/ and /m/ ('pat vs bat vs mat')."
                        ),
                    ),
                    CandidateItem(
                        id="cand_2",
                        rank=2,
                        text="Bring my pill box.",
                        viseme_match_note=(
                            "Identical 30-FPS bilabial lip seal (/p/ vs /b/); needs speaker "
                            "confirmation or 1-turn binary repair."
                        ),
                    ),
                    CandidateItem(
                        id="cand_3",
                        rank=3,
                        text="Bring my mail folder.",
                        viseme_match_note=(
                            "Third intra-viseme bilabial /m/ neighbor with identical lip closure."
                        ),
                    ),
                ],
                viseme_rationale=(
                    "Honesty limit detected: 30-FPS lip closure confirms a bilabial consonant "
                    "(/p, b, m/, as in 'pat vs bat vs mat'), but lips cannot see vocal-fold voicing "
                    "or velum nasality. Rather than guessing silently, Say It My Way routes to "
                    "binary yes/no repair before voicing."
                ),
                binary_repair_question="Do you mean your pill box (not a paper bill or mail)?",
                decision_gate=DecisionGateResult(
                    lip_audio_conflict=NoulGateScore(noul=0.68, confidence=0.74),
                    negation_flip_risk=NoulGateScore(noul=0.18, confidence=0.82),
                    routing_action=RoutingActionScore(
                        choice="binary_yes_no_first",
                        confidence=0.85,
                        probabilities={
                            "confirm_3_cards": 0.12,
                            "highlight_negation_guard": 0.03,
                            "binary_yes_no_first": 0.85,
                        },
                    ),
                    auto_voice_allowed=False,
                ),
            ),
        )
    )

    return scenarios
