import {
  GoogleGenAI,
  InteractionWebRTCTransport,
  type InteractionWebRTCConnection,
} from "@google/genai";

/**
 * Ephemeral-token WebRTC controller for Click-2 opt-in gemini-live-1 1-turn repair.
 * Uses only short-lived server-minted auth_tokens (never a client-side static API key).
 * Explicit stop ALWAYS calls track.stop(), stream.removeTrack(track), and session.complete().
 */
export interface LiveRepairHandle {
  interactionId: string;
  stop: () => Promise<void>;
}

export function stopAndRemoveAllTracks(stream: MediaStream | null): number {
  if (!stream) return 0;
  const tracks = stream.getTracks();
  let stopped = 0;
  for (const track of tracks) {
    track.stop();
    if (typeof stream.removeTrack === "function") {
      stream.removeTrack(track);
    }
    stopped += 1;
  }
  return stopped;
}

export async function startEphemeralLiveRepair(params: {
  interactionId: string;
  authToken: string;
  mediaStream: MediaStream;
  audioElement?: HTMLAudioElement | null;
}): Promise<LiveRepairHandle> {
  const ai = new GoogleGenAI({
    apiKey: params.authToken,
    apiVersion: "v1beta",
  });

  const transport = new InteractionWebRTCTransport({
    mediaStream: params.mediaStream,
    audioElement: params.audioElement ?? null,
  });

  const connection: InteractionWebRTCConnection = await ai.interactions.connect(
    params.interactionId,
    { transport }
  );

  let closed = false;
  return {
    interactionId: params.interactionId,
    stop: async () => {
      if (closed) return;
      closed = true;
      try {
        await connection.complete();
      } catch {
        try {
          connection.detach();
        } catch {
          // Transport already torn down
        }
      }
      stopAndRemoveAllTracks(params.mediaStream);
    },
  };
}
