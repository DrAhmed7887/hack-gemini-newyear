import { useCallback, useEffect, useRef, useState } from "react";
import { FaceLandmarker, FilesetResolver } from "@mediapipe/tasks-vision";
import { Camera, CameraOff, Mic, Radio, ShieldAlert, Square } from "lucide-react";
import {
  analyzeUtterance,
  confirmCandidate,
  createLiveSession,
  submitRepairTurn,
  voiceConfirmed,
} from "../services/api";
import {
  createAudioOnlyStream,
  startEphemeralLiveRepair,
  stopAndRemoveAllTracks,
  type LiveRepairHandle,
} from "../services/liveWebRtc";
import type {
  AnalysisPayload,
  CandidateItem,
  ConfirmationMethod,
  KinematicsFrame,
  VoiceConfirmedResponse,
} from "../types/api";
import {
  detectHeadGestures,
  extractHeadPoseFromMatrix,
  summarizeKinematics,
  type PoseSample,
} from "../utils/gestureDetector";
import {
  encodePcm16Wav,
  resampleLinear,
  TARGET_SAMPLE_RATE,
  uint8ArrayToBase64,
} from "../utils/wavEncoder";
import { ConfirmationDeck } from "./ConfirmationDeck";
import { DecisionGateMeters } from "./DecisionGateMeters";
import { VoicingBar } from "./VoicingBar";

export interface PendingLiveRepairContext {
  sessionNonce: string;
  question: string;
  candidates: string[];
  candidateSetToken: string;
}

interface LiveCaptureViewProps {
  pendingRepair: PendingLiveRepairContext | null;
}

const OUTER_LIP_INDICES = [
  61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146,
];

const MEDIAPIPE_WASM_LOCAL = "/mediapipe-wasm";
const MEDIAPIPE_WASM_CDN_PINNED =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.35/wasm";

interface MouthCropFrame {
  canvas: HTMLCanvasElement;
  mouthClose: number;
}

export function LiveCaptureView({ pendingRepair }: LiveCaptureViewProps) {
  const [cameraActive, setCameraActive] = useState(false);
  const [isRecording, setIsRecording] = useState(false);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [mpStatus, setMpStatus] = useState("Camera and microphone are off.");
  const [roughHint, setRoughHint] = useState("");
  const [telemetry, setTelemetry] = useState({
    mouthClose: 0,
    mouthPucker: 0,
    jawOpen: 0,
    headYawDeg: 0,
    headPitchDeg: 0,
    bilabialCount: 0,
    gestureLabel: "Neutral",
  });
  const [analysis, setAnalysis] = useState<AnalysisPayload | null>(null);
  const [lastRecordedWavB64, setLastRecordedWavB64] = useState<string | null>(null);
  const [confirmedCandidateId, setConfirmedCandidateId] = useState<string | null>(null);
  const [confirmedText, setConfirmedText] = useState<string | null>(null);
  const [voiceRes, setVoiceRes] = useState<VoiceConfirmedResponse | null>(null);
  const [isConfirming, setIsConfirming] = useState(false);
  const [voiceError, setVoiceError] = useState<string | null>(null);
  const [isRepairLoading, setIsRepairLoading] = useState(false);
  const [repairNote, setRepairNote] = useState<string | null>(null);
  const [liveSessionMsg, setLiveSessionMsg] = useState<string | null>(null);
  const [liveSessionActive, setLiveSessionActive] = useState(false);
  const [gestureEvent, setGestureEvent] = useState<"nod" | "shake" | null>(null);
  const [cancelDwellTick, setCancelDwellTick] = useState(0);

  const isMountedRef = useRef(true);
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const landmarkerRef = useRef<FaceLandmarker | null>(null);
  const rafRef = useRef<number | null>(null);
  const liveHandleRef = useRef<LiveRepairHandle | null>(null);

  // Recording buffers
  const isRecordingRef = useRef(false);
  const recordStartMsRef = useRef(0);
  const framesBufferRef = useRef<KinematicsFrame[]>([]);
  const poseWindowRef = useRef<PoseSample[]>([]);
  const lastGestureTriggerRef = useRef(0);
  const mouthCropsRef = useRef<MouthCropFrame[]>([]);
  const audioContextRef = useRef<AudioContext | null>(null);
  const scriptNodeRef = useRef<ScriptProcessorNode | null>(null);
  const pcmChunksRef = useRef<Float32Array[]>([]);
  const sampleRateRef = useRef(48000);
  const bilabialRef = useRef(0);
  const prevClosedRef = useRef(false);

  const confirmedAudioRef = useRef<HTMLAudioElement | null>(null);
  const originalAudioRef = useRef<HTMLAudioElement | null>(null);
  const remoteWebRtcAudioRef = useRef<HTMLAudioElement | null>(null);

  const stopAudioRecorder = useCallback(() => {
    if (scriptNodeRef.current) {
      scriptNodeRef.current.disconnect();
      scriptNodeRef.current = null;
    }
    if (audioContextRef.current) {
      audioContextRef.current.close().catch(() => {});
      audioContextRef.current = null;
    }
  }, []);

  const handleStopEverything = useCallback(async () => {
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    isRecordingRef.current = false;
    stopAudioRecorder();

    if (liveHandleRef.current) {
      const handle = liveHandleRef.current;
      liveHandleRef.current = null;
      await handle.stop();
      if (isMountedRef.current) {
        setLiveSessionActive(false);
        setLiveSessionMsg("Live voice repair session completed and media tracks removed.");
      }
    }

    stopAndRemoveAllTracks(streamRef.current);
    streamRef.current = null;

    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    if (overlayCanvasRef.current) {
      const ctx = overlayCanvasRef.current.getContext("2d");
      ctx?.clearRect(0, 0, overlayCanvasRef.current.width, overlayCanvasRef.current.height);
    }

    if (isMountedRef.current) {
      setIsRecording(false);
      setCameraActive(false);
      setMpStatus("Camera and microphone stopped. All audio and video tracks removed.");
    }
  }, [stopAudioRecorder]);

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
      void handleStopEverything();
    };
  }, [handleStopEverything]);

  const initMediaPipe = async () => {
    if (landmarkerRef.current) return landmarkerRef.current;
    setMpStatus("Loading MediaPipe FaceLandmarker WASM (30 to 60 FPS local)...");

    let vision;
    try {
      vision = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_LOCAL);
    } catch {
      vision = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_CDN_PINNED);
    }

    const landmarker = await FaceLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath:
          "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        delegate: "GPU",
      },
      outputFaceBlendshapes: true,
      outputFacialTransformationMatrixes: true,
      runningMode: "VIDEO",
      numFaces: 1,
    });
    landmarkerRef.current = landmarker;
    return landmarker;
  };

  const captureMouthCrop = (
    video: HTMLVideoElement,
    landmarks: { x: number; y: number }[],
    mouthClose: number
  ) => {
    const xs = OUTER_LIP_INDICES.map((i) => landmarks[i]?.x ?? 0.5);
    const ys = OUTER_LIP_INDICES.map((i) => landmarks[i]?.y ?? 0.5);
    const minX = Math.max(0, Math.min(...xs) - 0.04);
    const maxX = Math.min(1, Math.max(...xs) + 0.04);
    const minY = Math.max(0, Math.min(...ys) - 0.04);
    const maxY = Math.min(1, Math.max(...ys) + 0.04);

    const sx = minX * video.videoWidth;
    const sy = minY * video.videoHeight;
    const sw = Math.max(16, (maxX - minX) * video.videoWidth);
    const sh = Math.max(16, (maxY - minY) * video.videoHeight);

    const crop = document.createElement("canvas");
    crop.width = 74;
    crop.height = 112;
    const ctx = crop.getContext("2d");
    if (ctx) {
      ctx.drawImage(video, sx, sy, sw, sh, 0, 0, crop.width, crop.height);
      if (mouthCropsRef.current.length < 24) {
        mouthCropsRef.current.push({ canvas: crop, mouthClose });
      }
    }
  };

  const buildThreeFrameMouthStripBase64 = (): string | null => {
    const crops = mouthCropsRef.current;
    if (crops.length === 0) return null;

    const first = crops[0];
    let peak = crops[0];
    for (const c of crops) {
      if (c.mouthClose > peak.mouthClose) peak = c;
    }
    const last = crops[crops.length - 1];

    const strip = document.createElement("canvas");
    strip.width = 224;
    strip.height = 112;
    const ctx = strip.getContext("2d");
    if (!ctx) return null;

    ctx.fillStyle = "#0B1320";
    ctx.fillRect(0, 0, 224, 112);
    ctx.drawImage(first.canvas, 0, 0, 74, 112);
    ctx.drawImage(peak.canvas, 75, 0, 74, 112);
    ctx.drawImage(last.canvas, 150, 0, 74, 112);

    const dataUrl = strip.toDataURL("image/jpeg", 0.78);
    const commaIdx = dataUrl.indexOf(",");
    return commaIdx >= 0 ? dataUrl.slice(commaIdx + 1) : null;
  };

  const handleEnableCameraAndMic = async () => {
    try {
      setMpStatus("Requesting browser camera and microphone permission...");
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 360, frameRate: { ideal: 30 } },
        audio: { echoCancellation: true, noiseSuppression: true, channelCount: 1 },
      });

      // P1-4: If user navigated away while permission prompt was open, stop tracks immediately!
      if (!isMountedRef.current) {
        stopAndRemoveAllTracks(stream);
        return;
      }

      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      if (!isMountedRef.current) {
        stopAndRemoveAllTracks(stream);
        streamRef.current = null;
        return;
      }

      setCameraActive(true);

      const landmarker = await initMediaPipe();
      if (!isMountedRef.current || !streamRef.current) {
        return;
      }

      setMpStatus("30-FPS MediaPipe lip mesh active locally. Ready for push-to-speak.");

      const renderLoop = () => {
        if (!isMountedRef.current) return;
        const video = videoRef.current;
        const canvas = overlayCanvasRef.current;
        if (!video || !canvas || !streamRef.current) return;

        if (video.readyState >= 2) {
          canvas.width = video.videoWidth || 640;
          canvas.height = video.videoHeight || 360;
          const nowMs = performance.now();
          const results = landmarker.detectForVideo(video, nowMs);
          const ctx = canvas.getContext("2d");

          if (ctx) {
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            const lm = results.faceLandmarks?.[0];
            if (lm) {
              ctx.strokeStyle = "#1D4ED8";
              ctx.lineWidth = 3;
              ctx.fillStyle = "rgba(29, 78, 216, 0.16)";
              ctx.beginPath();
              OUTER_LIP_INDICES.forEach((idx, i) => {
                const pt = lm[idx];
                const x = pt.x * canvas.width;
                const y = pt.y * canvas.height;
                if (i === 0) ctx.moveTo(x, y);
                else ctx.lineTo(x, y);
              });
              ctx.closePath();
              ctx.fill();
              ctx.stroke();

              const upper = lm[13];
              const lower = lm[14];
              if (upper && lower) {
                ctx.strokeStyle = "#FBBF24";
                ctx.lineWidth = 2;
                ctx.beginPath();
                ctx.moveTo(upper.x * canvas.width, upper.y * canvas.height);
                ctx.lineTo(lower.x * canvas.width, lower.y * canvas.height);
                ctx.stroke();
              }
            }
          }

          const shapes = results.faceBlendshapes?.[0]?.categories ?? [];
          const score = (name: string) =>
            shapes.find((c) => c.categoryName === name)?.score ?? 0;

          const mouthClose = score("mouthClose");
          const mouthPucker = score("mouthPucker");
          const jawOpen = score("jawOpen");

          const lm = results.faceLandmarks?.[0];
          let lipAperture = Math.max(0, jawOpen * 0.65);
          let lipSpread = 0.5;
          if (lm && lm[13] && lm[14] && lm[33] && lm[263] && lm[78] && lm[308]) {
            const eyeWidth = Math.max(
              0.001,
              Math.hypot(lm[263].x - lm[33].x, lm[263].y - lm[33].y)
            );
            lipAperture = Math.hypot(lm[14].x - lm[13].x, lm[14].y - lm[13].y) / eyeWidth;
            lipSpread = Math.hypot(lm[308].x - lm[78].x, lm[308].y - lm[78].y) / eyeWidth;
          }

          const matrix = results.facialTransformationMatrixes?.[0]?.data;
          const pose = matrix
            ? extractHeadPoseFromMatrix(matrix)
            : { yawDeg: 0, pitchDeg: 0 };

          const isClosed = mouthClose >= 0.28 && lipAperture <= 0.14;
          if (isClosed && !prevClosedRef.current) {
            bilabialRef.current += 1;
          }
          prevClosedRef.current = isClosed;

          poseWindowRef.current.push({
            tMs: Math.round(nowMs),
            yawDeg: pose.yawDeg,
            pitchDeg: pose.pitchDeg,
          });
          if (poseWindowRef.current.length > 45) {
            poseWindowRef.current.shift();
          }

          const gesture = detectHeadGestures(poseWindowRef.current);
          if (!isRecordingRef.current) {
            if (Math.abs(pose.yawDeg) > 8) {
              setCancelDwellTick((c) => c + 1);
            }
            if (nowMs - lastGestureTriggerRef.current > 1500) {
              if (gesture.headShakeDetected) {
                lastGestureTriggerRef.current = nowMs;
                setGestureEvent("shake");
              } else if (gesture.headNodDetected) {
                lastGestureTriggerRef.current = nowMs;
                setGestureEvent("nod");
              }
            }
          }

          if (isRecordingRef.current && framesBufferRef.current.length < 180) {
            const relT = Math.round(nowMs - recordStartMsRef.current);
            framesBufferRef.current.push({
              t_ms: relT,
              mouth_close: Number(mouthClose.toFixed(3)),
              mouth_pucker: Number(mouthPucker.toFixed(3)),
              jaw_open: Number(jawOpen.toFixed(3)),
              lip_aperture: Number(lipAperture.toFixed(3)),
              lip_spread: Number(lipSpread.toFixed(3)),
              head_yaw_deg: Number(pose.yawDeg.toFixed(1)),
              head_pitch_deg: Number(pose.pitchDeg.toFixed(1)),
            });

            if (lm && framesBufferRef.current.length % 4 === 1) {
              captureMouthCrop(video, lm, mouthClose);
            }
          }

          setTelemetry({
            mouthClose,
            mouthPucker,
            jawOpen,
            headYawDeg: pose.yawDeg,
            headPitchDeg: pose.pitchDeg,
            bilabialCount: bilabialRef.current,
            gestureLabel: gesture.headShakeDetected
              ? "Head shake"
              : gesture.headNodDetected
                ? "Head nod"
                : "Neutral",
          });
        }

        rafRef.current = requestAnimationFrame(renderLoop);
      };

      rafRef.current = requestAnimationFrame(renderLoop);
    } catch (err) {
      if (isMountedRef.current) {
        setMpStatus(
          err instanceof Error
            ? `Camera and microphone unavailable: ${err.message}`
            : "Camera and microphone unavailable."
        );
      }
    }
  };

  const handleTogglePushToSpeak = async () => {
    if (!streamRef.current) return;

    if (isRecording) {
      isRecordingRef.current = false;
      setIsRecording(false);
      stopAudioRecorder();

      const totalLength = pcmChunksRef.current.reduce((acc, c) => acc + c.length, 0);
      const merged = new Float32Array(totalLength);
      let offset = 0;
      for (const chunk of pcmChunksRef.current) {
        merged.set(chunk, offset);
        offset += chunk.length;
      }

      const resampled = resampleLinear(merged, sampleRateRef.current, TARGET_SAMPLE_RATE);
      let wavBytes: Uint8Array;
      try {
        wavBytes = encodePcm16Wav(resampled, TARGET_SAMPLE_RATE, {
          enforceMinLength: true,
        });
      } catch (err) {
        setMpStatus(
          err instanceof Error
            ? err.message
            : "Recording was too short. Speak for at least 1 second."
        );
        return;
      }

      const wavB64 = uint8ArrayToBase64(wavBytes);
      setLastRecordedWavB64(wavB64);

      const kinematics = summarizeKinematics(framesBufferRef.current, 30);
      const mouthStrip = buildThreeFrameMouthStripBase64();

      setIsAnalyzing(true);
      setMpStatus(
        "Sending 16 kHz WAV, 30-FPS lip kinematics, and mouth strip to POST /api/analyze..."
      );
      try {
        const result = await analyzeUtterance({
          audio_wav_b64: wavB64,
          audio_mime_type: "audio/wav",
          mouth_strip_jpeg_b64: mouthStrip,
          kinematics,
          audio_only_hint: roughHint.trim() || null,
          scenario_id: null,
        });
        if (!isMountedRef.current) return;
        setAnalysis(result);
        setConfirmedCandidateId(null);
        setConfirmedText(null);
        setVoiceRes(null);
        setVoiceError(null);
        setRepairNote(null);

        const latencySuffix =
          typeof result.latency_ms === "number" ? ` in ${result.latency_ms} ms.` : ".";
        if (result.source === "live_gemini_api") {
          setMpStatus(
            `Analyzed via ${result.model_used} + ${result.decision_model_used}${latencySuffix}`
          );
        } else if (result.source === "deterministic_fallback") {
          setMpStatus(
            `Offline deterministic fallback returned (no server Gemini API key configured)${latencySuffix}`
          );
        } else {
          setMpStatus(`Scripted illustrative trace returned${latencySuffix}`);
        }
      } catch (err) {
        if (isMountedRef.current) {
          setMpStatus(
            err instanceof Error
              ? `Analysis failed: ${err.message}`
              : "Failed to reach /api/analyze."
          );
        }
      } finally {
        if (isMountedRef.current) {
          setIsAnalyzing(false);
        }
      }
      return;
    }

    // Start recording WebAudio 16 kHz PCM + kinematics
    framesBufferRef.current = [];
    mouthCropsRef.current = [];
    pcmChunksRef.current = [];
    bilabialRef.current = 0;
    recordStartMsRef.current = performance.now();

    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    if (AudioCtx) {
      const ctx = new AudioCtx();
      sampleRateRef.current = ctx.sampleRate;
      const source = ctx.createMediaStreamSource(streamRef.current);
      const processor = ctx.createScriptProcessor(4096, 1, 1);
      processor.onaudioprocess = (event) => {
        if (!isRecordingRef.current) return;
        const input = event.inputBuffer.getChannelData(0);
        pcmChunksRef.current.push(new Float32Array(input));
      };
      source.connect(processor);
      processor.connect(ctx.destination);
      audioContextRef.current = ctx;
      scriptNodeRef.current = processor;
    }

    isRecordingRef.current = true;
    setIsRecording(true);
    setMpStatus("Recording active (speak for 2 to 4 seconds, then press Stop speaking).");
  };

  const handleTryLiveVoiceRepair = async () => {
    const activeNonce =
      analysis?.session_nonce ?? pendingRepair?.sessionNonce ?? `live_${Date.now()}`;
    const activeQuestion =
      analysis?.binary_repair_question ??
      pendingRepair?.question ??
      "Did you mean the first option?";
    const activeCandidates =
      analysis?.candidates.map((c) => c.text) ?? pendingRepair?.candidates ?? [];
    const activeToken =
      analysis?.candidate_set_token ?? pendingRepair?.candidateSetToken ?? "";

    setLiveSessionMsg(
      "Requesting ephemeral gemini-live-1 session token from /api/live-session..."
    );
    try {
      const resp = await createLiveSession({
        session_nonce: activeNonce,
        binary_repair_question: activeQuestion,
        prior_candidates: activeCandidates,
        candidate_set_token: activeToken,
      });
      if (!isMountedRef.current) return;

      if (!resp.live_available || !resp.auth_token || !resp.interaction_id) {
        setLiveSessionMsg(
          resp.reason ??
            "Daily Free-Tier gemini-live-1 session budget conserved. Using instant HTTP binary repair."
        );
        return;
      }

      if (!streamRef.current) {
        setLiveSessionMsg(
          `Ephemeral token minted (${resp.model_used}, ${resp.live_quota_remaining_today} remaining today). Enable camera and mic to connect audio-only WebRTC.`
        );
        return;
      }

      // P1-5: Strictly pass audio-only MediaStream so camera video NEVER streams to gemini-live-1
      const audioOnlyStream = createAudioOnlyStream(streamRef.current);

      const handle = await startEphemeralLiveRepair({
        interactionId: resp.interaction_id,
        authToken: resp.auth_token,
        mediaStream: audioOnlyStream,
        audioElement: remoteWebRtcAudioRef.current,
      });
      if (!isMountedRef.current) {
        await handle.stop();
        return;
      }

      liveHandleRef.current = handle;
      setLiveSessionActive(true);
      setLiveSessionMsg(
        `Connected audio-only to ${resp.model_used} (${resp.api_version}) via ephemeral WebRTC token. Remaining daily sessions: ${resp.live_quota_remaining_today}.`
      );
    } catch (err) {
      if (isMountedRef.current) {
        setLiveSessionMsg(
          err instanceof Error
            ? `Live WebRTC repair unavailable (${err.message}). Use instant Yes or No buttons below.`
            : "Live WebRTC repair unavailable. Use instant Yes or No buttons below."
        );
      }
    }
  };

  const handleConfirmLive = useCallback(
    async (candidate: CandidateItem, method: ConfirmationMethod) => {
      if (!analysis) return;
      setIsConfirming(true);
      setVoiceError(null);
      setConfirmedCandidateId(candidate.id);
      setConfirmedText(candidate.text);
      setVoiceRes(null);
      try {
        const confirmData = await confirmCandidate({
          session_nonce: analysis.session_nonce,
          candidate_id: candidate.id,
          confirmed_text: candidate.text,
          confirmation_method: method,
          candidate_set_token: analysis.candidate_set_token ?? "",
        });
        const voiced = await voiceConfirmed({
          session_nonce: analysis.session_nonce,
          confirmed_text: confirmData.confirmed_text,
          confirmation_token: confirmData.confirmation_token,
          voice: "Kore",
        });
        setVoiceRes(voiced);
        if (voiced.audio_wav_b64 && confirmedAudioRef.current) {
          confirmedAudioRef.current.src = `data:${voiced.mime_type || "audio/wav"};base64,${voiced.audio_wav_b64}`;
          confirmedAudioRef.current.play().catch(() => {});
        }
      } catch (err) {
        setVoiceError(
          err instanceof Error
            ? `Speaker confirmed; TTS error: ${err.message}`
            : "Speaker confirmed; live TTS unavailable."
        );
      } finally {
        setIsConfirming(false);
      }
    },
    [analysis]
  );

  const handleRepairAnswer = useCallback(
    async (answer: "yes" | "no") => {
      if (!analysis) return;
      setIsRepairLoading(true);
      setRepairNote(null);
      try {
        const refined = await submitRepairTurn({
          session_nonce: analysis.session_nonce,
          binary_repair_question: analysis.binary_repair_question,
          yes_no_answer: answer,
          prior_candidates: analysis.candidates.map((c) => c.text),
          extra_hint: roughHint.trim() || null,
          candidate_set_token: analysis.candidate_set_token ?? "",
        });
        setAnalysis((prev) =>
          prev
            ? {
                ...prev,
                candidate_set_token: refined.candidate_set_token ?? prev.candidate_set_token,
                candidates: refined.candidates,
                binary_repair_question: refined.followup_yes_no_question,
              }
            : prev
        );
        setRepairNote(
          `Updated 3 candidates after "${answer}" response via ${refined.model_used}. Select a card to confirm.`
        );
      } catch (err) {
        setRepairNote(
          err instanceof Error ? err.message : "Unable to update binary repair turn."
        );
      } finally {
        setIsRepairLoading(false);
      }
    },
    [analysis, roughHint]
  );

  const routingChoice = analysis?.decision_gate.routing_action.choice;

  return (
    <div id="panel-live" role="tabpanel" aria-labelledby="tab-live" className="space-y-6">
      <audio ref={confirmedAudioRef} className="hidden" />
      <audio ref={originalAudioRef} className="hidden" />
      <audio ref={remoteWebRtcAudioRef} className="hidden" autoPlay />

      <div className="space-y-2 pt-2">
        <h1 className="hero-headline">Live camera and microphone repair</h1>
        <p className="type-body prose-measure m-0" style={{ color: "var(--text-muted)" }}>
          Camera landmarks run locally in your browser; when you analyze or repair, short audio and
          optional mouth crops are processed by the Gemini API (store=False, not stored by this
          app).
        </p>
      </div>

      {pendingRepair && !analysis && (
        <div
          className="rounded-xl p-4 space-y-2"
          style={{
            backgroundColor: "var(--state-gate-bg)",
            border: "1px solid var(--state-gate-border)",
          }}
        >
          <p className="type-body font-semibold m-0" style={{ color: "var(--state-gate-text)" }}>
            Pending binary repair question: {pendingRepair.question}
          </p>
          <p className="type-sm m-0" style={{ color: "var(--text-primary)" }}>
            Enable camera and microphone below or click Try live voice repair to continue.
          </p>
        </div>
      )}

      {/* Main Live Capture Stage */}
      <section
        aria-label="Opt-in camera and MediaPipe lip mesh"
        className="rounded-xl p-6 space-y-5"
        style={{
          backgroundColor: "var(--bg-surface)",
          border: "1px solid var(--border-hairline)",
        }}
      >
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="space-y-0.5">
            <h2 className="type-heading m-0" style={{ color: "var(--text-primary)" }}>
              Opt-in 30-FPS lip-movement capture
            </h2>
            <p className="type-sm m-0" style={{ color: "var(--text-muted)" }}>
              Press Stop at any time to immediately stop and remove every audio and video track.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            {!cameraActive ? (
              <button
                type="button"
                onClick={() => void handleEnableCameraAndMic()}
                className="ui-control inline-flex items-center gap-2 rounded-lg px-4 py-2.5 type-sm font-semibold cursor-pointer"
                style={{
                  backgroundColor: "var(--accent-primary)",
                  color: "#FFFFFF",
                  border: "1px solid transparent",
                }}
              >
                <Camera size={16} aria-hidden="true" />
                <span>Enable camera and mic</span>
              </button>
            ) : (
              <button
                type="button"
                onClick={() => void handleStopEverything()}
                className="ui-control inline-flex items-center gap-2 rounded-lg px-4 py-2.5 type-sm font-semibold cursor-pointer"
                style={{
                  backgroundColor: "var(--state-overwrite-text)",
                  color: "#FFFFFF",
                  border: "1px solid transparent",
                }}
              >
                <CameraOff size={16} aria-hidden="true" />
                <span>Stop</span>
              </button>
            )}
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Video + Lip-Contour Overlay */}
          <div className="lg:col-span-5 space-y-2">
            <div
              className="relative rounded-xl overflow-hidden aspect-video flex items-center justify-center"
              style={{
                backgroundColor: "var(--canvas-stage-bg)",
                border: isRecording
                  ? "2px solid var(--state-overwrite-border)"
                  : "1px solid var(--border-hairline)",
              }}
            >
              <video ref={videoRef} muted playsInline className="w-full h-full object-cover" />
              <canvas
                ref={overlayCanvasRef}
                className="absolute inset-0 w-full h-full pointer-events-none"
              />
              {!cameraActive && (
                <p
                  className="type-sm m-0 px-6 text-center"
                  style={{ color: "var(--canvas-stage-text)" }}
                >
                  Camera and microphone remain off until you explicitly opt in.
                </p>
              )}
            </div>

            {isRecording && (
              <p
                role="status"
                className="type-sm font-semibold m-0"
                style={{ color: "var(--state-overwrite-text)" }}
              >
                Recording audio and 30-FPS lip landmarks now. Press Stop speaking when finished.
              </p>
            )}
          </div>

          {/* Real-Time Telemetry & Push-to-Speak Controls */}
          <div className="lg:col-span-7 space-y-4">
            <div
              className="grid grid-cols-2 sm:grid-cols-3 gap-x-4 gap-y-3 pb-4 tabular-nums"
              style={{ borderBottom: "1px solid var(--border-hairline)" }}
            >
              <div>
                <div className="type-sm" style={{ color: "var(--text-muted)" }}>
                  mouthClose
                </div>
                <div className="type-heading" style={{ color: "var(--text-primary)" }}>
                  {telemetry.mouthClose.toFixed(2)}
                </div>
              </div>
              <div>
                <div className="type-sm" style={{ color: "var(--text-muted)" }}>
                  mouthPucker
                </div>
                <div className="type-heading" style={{ color: "var(--text-primary)" }}>
                  {telemetry.mouthPucker.toFixed(2)}
                </div>
              </div>
              <div>
                <div className="type-sm" style={{ color: "var(--text-muted)" }}>
                  jawOpen
                </div>
                <div className="type-heading" style={{ color: "var(--text-primary)" }}>
                  {telemetry.jawOpen.toFixed(2)}
                </div>
              </div>
              <div>
                <div className="type-sm" style={{ color: "var(--text-muted)" }}>
                  headYaw
                </div>
                <div className="type-heading" style={{ color: "var(--text-primary)" }}>
                  {telemetry.headYawDeg.toFixed(1)} deg
                </div>
              </div>
              <div>
                <div className="type-sm" style={{ color: "var(--text-muted)" }}>
                  Bilabial seals
                </div>
                <div className="type-heading" style={{ color: "var(--accent-primary)" }}>
                  {telemetry.bilabialCount}
                </div>
              </div>
              <div>
                <div className="type-sm" style={{ color: "var(--text-muted)" }}>
                  Head gesture
                </div>
                <div className="type-heading" style={{ color: "var(--text-primary)" }}>
                  {telemetry.gestureLabel}
                </div>
              </div>
            </div>

            <div className="space-y-3">
              <label
                htmlFor="live-audio-hint"
                className="block type-sm font-semibold"
                style={{ color: "var(--text-primary)" }}
              >
                Optional naive audio-only transcript hint
              </label>
              <input
                id="live-audio-hint"
                type="text"
                value={roughHint}
                onChange={(e) => setRoughHint(e.target.value)}
                placeholder="Example: Move my chair"
                className="w-full rounded-lg px-3.5 py-2.5 type-body"
                style={{
                  backgroundColor: "var(--bg-canvas)",
                  color: "var(--text-primary)",
                  border: "1px solid var(--border-strong)",
                }}
              />

              <div className="flex flex-wrap items-center gap-3 pt-1">
                <button
                  type="button"
                  disabled={!cameraActive || isAnalyzing}
                  onClick={() => void handleTogglePushToSpeak()}
                  className="ui-control inline-flex items-center gap-2 rounded-lg px-4 py-3 type-body font-semibold cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed"
                  style={{
                    backgroundColor: isRecording
                      ? "var(--state-overwrite-text)"
                      : "var(--text-primary)",
                    color: "var(--bg-surface)",
                    border: "1px solid transparent",
                  }}
                >
                  {isRecording ? (
                    <>
                      <Square size={17} aria-hidden="true" />
                      <span>Stop speaking and analyze</span>
                    </>
                  ) : (
                    <>
                      <Mic size={17} aria-hidden="true" />
                      <span>{isAnalyzing ? "Analyzing..." : "Push to speak (2 to 4 s)"}</span>
                    </>
                  )}
                </button>

                <button
                  type="button"
                  onClick={() => void handleTryLiveVoiceRepair()}
                  className="ui-control inline-flex items-center gap-2 rounded-lg px-4 py-3 type-sm font-semibold cursor-pointer"
                  style={{
                    backgroundColor: "var(--bg-surface)",
                    color: "var(--accent-primary)",
                    border: "2px solid var(--accent-primary)",
                  }}
                >
                  <Radio size={16} aria-hidden="true" />
                  <span>
                    {liveSessionActive
                      ? "Live repair active (gemini-live-1)"
                      : "Try live voice repair"}
                  </span>
                </button>
              </div>

              <p role="status" className="type-sm m-0" style={{ color: "var(--text-muted)" }}>
                {mpStatus}
              </p>

              {liveSessionMsg && (
                <p
                  role="status"
                  className="type-sm m-0 pt-2"
                  style={{
                    borderTop: "1px solid var(--border-hairline)",
                    color: "var(--accent-primary)",
                    fontWeight: 600,
                  }}
                >
                  {liveSessionMsg}
                </p>
              )}
            </div>
          </div>
        </div>
      </section>

      {analysis && (
        <div className="space-y-6">
          <section
            aria-label="Live Gemini decision gate"
            className="rounded-xl p-6 space-y-4"
            style={{
              backgroundColor: "var(--bg-surface)",
              border: "1px solid var(--border-hairline)",
            }}
          >
            <p className="type-body m-0" style={{ color: "var(--text-primary)" }}>
              {analysis.viseme_rationale}
            </p>
            <DecisionGateMeters
              gate={analysis.decision_gate}
              decisionModel={analysis.decision_model_used}
              source={analysis.source}
              modelUsed={analysis.model_used}
              latencyMs={analysis.latency_ms}
            />
          </section>

          {routingChoice === "highlight_negation_guard" && (
            <div
              role="region"
              aria-label="Negation polarity guard"
              className="rounded-xl p-4 flex items-start gap-3"
              style={{
                backgroundColor: "var(--state-overwrite-bg)",
                borderLeft: "4px solid var(--state-overwrite-border)",
                borderTop: "1px solid var(--state-overwrite-border)",
                borderRight: "1px solid var(--state-overwrite-border)",
                borderBottom: "1px solid var(--state-overwrite-border)",
              }}
            >
              <ShieldAlert
                size={20}
                className="shrink-0 mt-0.5"
                style={{ color: "var(--state-overwrite-text)" }}
                aria-hidden="true"
              />
              <div className="space-y-0.5">
                <p
                  className="type-body font-semibold m-0"
                  style={{ color: "var(--state-overwrite-text)" }}
                >
                  Negation polarity guard active
                </p>
                <p className="type-sm m-0" style={{ color: "var(--text-primary)" }}>
                  Verify whether your intended phrase is a refusal or affirmative request before
                  confirming.
                </p>
              </div>
            </div>
          )}

          <ConfirmationDeck
            candidates={analysis.candidates}
            binaryRepairQuestion={analysis.binary_repair_question}
            confirmedCandidateId={confirmedCandidateId}
            isSubmitting={isConfirming}
            onConfirm={(cand, method) => void handleConfirmLive(cand, method)}
            onRepairAnswer={handleRepairAnswer}
            isRepairLoading={isRepairLoading}
            repairStatusNote={repairNote}
            autoOpenBinaryRepair={routingChoice === "binary_yes_no_first"}
            onStartLiveVoiceRepair={() => void handleTryLiveVoiceRepair()}
            externalGestureEvent={gestureEvent}
            onExternalGestureConsumed={() => setGestureEvent(null)}
            cancelDwellTick={cancelDwellTick}
          />

          <VoicingBar
            confirmedText={confirmedText}
            voiceResponse={voiceRes}
            isLoadingVoice={isConfirming}
            onReplayConfirmedVoice={() => {
              if (voiceRes?.audio_wav_b64 && confirmedAudioRef.current) {
                confirmedAudioRef.current.src = `data:${voiceRes.mime_type || "audio/wav"};base64,${voiceRes.audio_wav_b64}`;
                confirmedAudioRef.current.play().catch(() => {});
              }
            }}
            onPlayOriginalAudio={() => {
              if (lastRecordedWavB64 && originalAudioRef.current) {
                originalAudioRef.current.src = `data:audio/wav;base64,${lastRecordedWavB64}`;
                originalAudioRef.current.play().catch(() => {});
              }
            }}
            hasOriginalAudio={Boolean(lastRecordedWavB64)}
            errorMessage={voiceError}
          />
        </div>
      )}
    </div>
  );
}
