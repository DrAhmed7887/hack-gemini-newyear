import { useEffect, useRef, useState } from "react";
import { FaceLandmarker, FilesetResolver } from "@mediapipe/tasks-vision";
import { Camera, CameraOff, Mic, Radio, Square, Volume2 } from "lucide-react";
import type { CandidateOption, DecisionGates, LipFrameCue, VoiceConfirmedResponse } from "../types";

interface Click2LiveProps {
  pendingRepairQuestion: string | null;
}

const OUTER_LIP_INDICES = [
  61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
];

export function Click2Live({ pendingRepairQuestion }: Click2LiveProps) {
  const [cameraActive, setCameraActive] = useState(false);
  const [recording, setRecording] = useState(false);
  const [mpReady, setMpReady] = useState(false);
  const [roughTranscript, setRoughTranscript] = useState("");
  const [liveTelemetry, setLiveTelemetry] = useState({
    mouthClose: 0,
    mouthPucker: 0,
    jawOpen: 0,
    headShake: false,
    headNod: false,
    bilabialCount: 0,
  });
  const [candidates, setCandidates] = useState<CandidateOption[]>([]);
  const [gates, setGates] = useState<DecisionGates | null>(null);
  const [yesNoQ, setYesNoQ] = useState<string | null>(pendingRepairQuestion);
  const [sessionId] = useState(() => `live-${Math.random().toString(36).slice(2, 10)}`);
  const [liveRepairInfo, setLiveRepairInfo] = useState<string | null>(null);
  const [voiceRes, setVoiceRes] = useState<VoiceConfirmedResponse | null>(null);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const landmarkerRef = useRef<FaceLandmarker | null>(null);
  const rafRef = useRef<number | null>(null);
  const framesBufferRef = useRef<LipFrameCue[]>([]);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const audioChunksRef = useRef<Blob[]>([]);
  const bilabialRef = useRef(0);
  const prevClosedRef = useRef(false);
  const audioOutRef = useRef<HTMLAudioElement | null>(null);

  useEffect(() => {
    if (pendingRepairQuestion) {
      setYesNoQ(pendingRepairQuestion);
    }
  }, [pendingRepairQuestion]);

  const stopCameraAndMic = () => {
    if (rafRef.current) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
      mediaRecorderRef.current.stop();
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setCameraActive(false);
    setRecording(false);
    setStatusMsg("Camera & microphone tracks stopped and released.");
  };

  useEffect(() => {
    return () => {
      stopCameraAndMic();
    };
  }, []);

  const initMediaPipe = async () => {
    if (landmarkerRef.current) {
      setMpReady(true);
      return landmarkerRef.current;
    }
    setStatusMsg("Loading MediaPipe FaceLandmarker WASM (30–60 FPS local)...");
    const vision = await FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm"
    );
    const landmarker = await FaceLandmarker.createFromOptions(vision, {
      baseOptions: {
        modelAssetPath:
          "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        delegate: "GPU",
      },
      outputFaceBlendshapes: true,
      runningMode: "VIDEO",
      numFaces: 1,
    });
    landmarkerRef.current = landmarker;
    setMpReady(true);
    return landmarker;
  };

  const startCamera = async () => {
    try {
      setStatusMsg("Requesting camera & mic permission...");
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 360, frameRate: { ideal: 30 } },
        audio: { echoCancellation: true, noiseSuppression: true },
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      setCameraActive(true);
      const landmarker = await initMediaPipe();
      setStatusMsg("30-FPS lip-movement mesh active locally in browser.");

      const renderLoop = () => {
        const video = videoRef.current;
        const canvas = canvasRef.current;
        if (!video || !canvas || !streamRef.current) return;

        if (video.readyState >= 2) {
          const ctx = canvas.getContext("2d");
          canvas.width = video.videoWidth || 640;
          canvas.height = video.videoHeight || 360;
          const results = landmarker.detectForVideo(video, performance.now());

          if (ctx) {
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            if (results.faceLandmarks?.[0]) {
              const lm = results.faceLandmarks[0];
              ctx.strokeStyle = "#14B8A6";
              ctx.lineWidth = 2.5;
              ctx.beginPath();
              OUTER_LIP_INDICES.forEach((idx, i) => {
                const pt = lm[idx];
                const x = pt.x * canvas.width;
                const y = pt.y * canvas.height;
                if (i === 0) ctx.moveTo(x, y);
                else ctx.lineTo(x, y);
              });
              ctx.closePath();
              ctx.stroke();
            }
          }

          const shapes = results.faceBlendshapes?.[0]?.categories || [];
          const score = (name: string) => shapes.find((c) => c.categoryName === name)?.score ?? 0;
          const mouthClose = score("mouthClose");
          const mouthPucker = score("mouthPucker");
          const jawOpen = score("jawOpen");
          const yaw = score("headYaw") || 0;
          const pitch = score("headPitch") || 0;

          const isClosed = mouthClose > 0.55 && jawOpen < 0.15;
          if (isClosed && !prevClosedRef.current) {
            bilabialRef.current += 1;
          }
          prevClosedRef.current = isClosed;

          if (framesBufferRef.current.length < 180) {
            framesBufferRef.current.push({
              t_ms: Math.round(performance.now()),
              mouth_close: Number(mouthClose.toFixed(3)),
              mouth_pucker: Number(mouthPucker.toFixed(3)),
              jaw_open: Number(jawOpen.toFixed(3)),
              head_yaw: Number(yaw.toFixed(3)),
              head_pitch: Number(pitch.toFixed(3)),
            });
          }

          setLiveTelemetry({
            mouthClose,
            mouthPucker,
            jawOpen,
            headShake: Math.abs(yaw) > 0.35,
            headNod: Math.abs(pitch) > 0.35,
            bilabialCount: bilabialRef.current,
          });
        }
        rafRef.current = requestAnimationFrame(renderLoop);
      };
      rafRef.current = requestAnimationFrame(renderLoop);
    } catch (err) {
      setStatusMsg(err instanceof Error ? err.message : "Camera/mic unavailable.");
    }
  };

  const handlePushToSpeak = () => {
    if (!streamRef.current) return;
    if (recording && mediaRecorderRef.current) {
      mediaRecorderRef.current.stop();
      setRecording(false);
      return;
    }

    framesBufferRef.current = [];
    bilabialRef.current = 0;
    audioChunksRef.current = [];

    const audioTrack = streamRef.current.getAudioTracks()[0];
    const audioStream = new MediaStream([audioTrack]);
    const recorder = new MediaRecorder(audioStream);
    mediaRecorderRef.current = recorder;

    recorder.ondataavailable = (e) => {
      if (e.data.size > 0) audioChunksRef.current.push(e.data);
    };

    recorder.onstop = async () => {
      setStatusMsg("Sending 2–4s audio + 30-FPS lip telemetry to Gemini...");
      const blob = new Blob(audioChunksRef.current, { type: recorder.mimeType || "audio/webm" });
      const fd = new FormData();
      fd.append("session_id", sessionId);
      fd.append("rough_transcript", roughTranscript);
      fd.append("context_hint", "live browser capture");
      fd.append(
        "lip_summary_json",
        JSON.stringify({
          fps: 30,
          bilabial_seal_events: bilabialRef.current,
          bilabial_seal_duration_ms: bilabialRef.current * 120,
          lip_rounding_peak: liveTelemetry.mouthPucker,
          head_shake_detected: liveTelemetry.headShake,
          head_nod_detected: liveTelemetry.headNod,
          frames: framesBufferRef.current.slice(0, 90),
        })
      );
      fd.append("audio_file", blob, "speech.webm");

      try {
        const res = await fetch("/api/analyze-upload", { method: "POST", body: fd });
        const data = await res.json();
        setCandidates(data.candidates || []);
        setGates(data.decision_gates || null);
        setYesNoQ(data.yes_no_question || null);
        setStatusMsg(`Analyzed via ${data.fusion_model} (${data.mode} mode) in ${data.latency_ms}ms.`);
      } catch {
        setStatusMsg("Failed to reach /api/analyze-upload.");
      }
    };

    recorder.start();
    setRecording(true);
    setStatusMsg("Recording push-to-speak clip... click Stop Speaking when done.");
  };

  const handleOpenLiveRepair = async () => {
    setStatusMsg("Minting ephemeral gemini-live-1 WebRTC auth_token...");
    try {
      const res = await fetch("/api/live-session", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: sessionId,
          yes_no_question: yesNoQ || "Did you mean the first option?",
          candidates: candidates.map((c) => c.text),
        }),
      });
      const data = await res.json();
      setLiveRepairInfo(
        `${data.model} (${data.mode}) · Interaction ${data.interaction_id} · ${data.note}`
      );
      setStatusMsg("Live 1-turn yes/no repair session ready.");
    } catch {
      setStatusMsg("Failed to mint live repair session.");
    }
  };

  const handleConfirmLiveCandidate = async (cand: CandidateOption) => {
    const res = await fetch("/api/voice-confirmed", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        session_id: sessionId,
        candidate_id: cand.id,
        text: cand.text,
        confirmation_token: cand.confirmation_token,
      }),
    });
    if (res.ok) {
      const data: VoiceConfirmedResponse = await res.json();
      setVoiceRes(data);
      if (data.audio_b64 && audioOutRef.current) {
        audioOutRef.current.src = `data:${data.mime_type};base64,${data.audio_b64}`;
        audioOutRef.current.play().catch(() => {});
      }
    }
  };

  return (
    <section
      aria-label="Click-2 Opt-In Live Mode"
      className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-5"
    >
      <audio ref={audioOutRef} className="hidden" />

      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-xl font-bold text-slate-900">
            Click-2 Opt-In Live Mode (30-FPS MediaPipe + Gemini Live Repair)
          </h2>
          <p className="text-sm text-slate-600">
            Camera &amp; mic are strictly opt-in. Explicit Stop immediately removes all media tracks.
          </p>
        </div>

        <div className="flex items-center gap-2">
          {!cameraActive ? (
            <button
              type="button"
              onClick={startCamera}
              className="inline-flex items-center gap-2 rounded-xl bg-teal-700 px-4 py-2.5 text-sm font-bold text-white hover:bg-teal-800 cursor-pointer"
            >
              <Camera className="h-4 w-4" />
              Enable Camera + Mic
            </button>
          ) : (
            <button
              type="button"
              onClick={stopCameraAndMic}
              className="inline-flex items-center gap-2 rounded-xl bg-red-600 px-4 py-2.5 text-sm font-bold text-white hover:bg-red-700 cursor-pointer"
            >
              <CameraOff className="h-4 w-4" />
              Stop &amp; Remove Tracks
            </button>
          )}
        </div>
      </div>

      <div className="grid gap-4 md:grid-cols-[320px_1fr]">
        <div className="relative rounded-xl overflow-hidden bg-slate-900 aspect-video flex items-center justify-center">
          <video ref={videoRef} muted playsInline className="w-full h-full object-cover" />
          <canvas ref={canvasRef} className="absolute inset-0 w-full h-full pointer-events-none" />
          {!cameraActive && (
            <span className="text-xs font-medium text-slate-400 px-4 text-center">
              Camera off by default (Privacy &amp; ToS compliant)
            </span>
          )}
        </div>

        <div className="space-y-3">
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs">
            <div className="rounded-lg bg-slate-50 border border-slate-200 p-2.5">
              <div className="text-slate-500 font-medium">mouthClose</div>
              <div className="text-base font-bold text-slate-900">
                {liveTelemetry.mouthClose.toFixed(2)}
              </div>
            </div>
            <div className="rounded-lg bg-slate-50 border border-slate-200 p-2.5">
              <div className="text-slate-500 font-medium">mouthPucker</div>
              <div className="text-base font-bold text-slate-900">
                {liveTelemetry.mouthPucker.toFixed(2)}
              </div>
            </div>
            <div className="rounded-lg bg-slate-50 border border-slate-200 p-2.5">
              <div className="text-slate-500 font-medium">Bilabial Seals</div>
              <div className="text-base font-bold text-teal-700">{liveTelemetry.bilabialCount}</div>
            </div>
            <div className="rounded-lg bg-slate-50 border border-slate-200 p-2.5">
              <div className="text-slate-500 font-medium">Head Cue</div>
              <div className="text-base font-bold text-slate-900">
                {liveTelemetry.headShake ? "Shake" : liveTelemetry.headNod ? "Nod" : "Neutral"}
              </div>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <input
              type="text"
              value={roughTranscript}
              onChange={(e) => setRoughTranscript(e.target.value)}
              placeholder="Optional noisy ASR baseline (e.g., Move me)"
              className="flex-1 min-w-[220px] rounded-lg border border-slate-300 px-3 py-2 text-sm"
            />
            <button
              type="button"
              disabled={!cameraActive}
              onClick={handlePushToSpeak}
              className={`inline-flex items-center gap-2 rounded-lg px-4 py-2 text-sm font-bold text-white cursor-pointer disabled:opacity-40 ${
                recording ? "bg-amber-600 hover:bg-amber-700" : "bg-slate-900 hover:bg-slate-800"
              }`}
            >
              {recording ? <Square className="h-4 w-4" /> : <Mic className="h-4 w-4" />}
              {recording ? "Stop Speaking" : "Push to Speak (2–4s)"}
            </button>
            <button
              type="button"
              onClick={handleOpenLiveRepair}
              className="inline-flex items-center gap-2 rounded-lg border border-teal-700 px-3.5 py-2 text-sm font-bold text-teal-800 hover:bg-teal-50 cursor-pointer"
            >
              <Radio className="h-4 w-4" />
              Try Live Repair (gemini-live-1)
            </button>
          </div>

          {statusMsg && (
            <p className="text-xs font-medium text-slate-600">
              {mpReady ? "MediaPipe Ready · " : ""}
              {statusMsg}
            </p>
          )}
          {liveRepairInfo && (
            <p className="text-xs font-semibold text-teal-800 bg-teal-50 border border-teal-200 rounded-lg px-3 py-2">
              {liveRepairInfo}
            </p>
          )}
        </div>
      </div>

      {gates && candidates.length > 0 && (
        <div className="pt-2 border-t border-slate-200 space-y-3">
          <div className="flex flex-wrap gap-2 text-xs font-bold">
            <span className="rounded bg-amber-100 text-amber-900 px-2.5 py-1">
              lip_audio_conflict: {(gates.lip_audio_conflict * 100).toFixed(0)}%
            </span>
            <span className="rounded bg-rose-100 text-rose-900 px-2.5 py-1">
              negation_flip_risk: {(gates.negation_flip_risk * 100).toFixed(0)}%
            </span>
          </div>
          <div className="grid gap-3 md:grid-cols-3">
            {candidates.map((c) => (
              <button
                key={c.id}
                type="button"
                onClick={() => handleConfirmLiveCandidate(c)}
                className="text-left rounded-xl border-2 border-slate-200 p-3.5 hover:border-teal-600 cursor-pointer"
              >
                <div className="text-base font-bold text-slate-900">“{c.text}”</div>
                <div className="text-xs text-slate-600 mt-1">{c.viseme_match_note}</div>
              </button>
            ))}
          </div>
        </div>
      )}

      {voiceRes && (
        <div className="inline-flex items-center gap-2 rounded-xl bg-emerald-700 px-4 py-2 text-sm font-bold text-white">
          <Volume2 className="h-4 w-4" />
          <span>
            Confirmed: “{voiceRes.confirmed_text}” ({voiceRes.ai_voiced_label})
          </span>
        </div>
      )}
    </section>
  );
}
