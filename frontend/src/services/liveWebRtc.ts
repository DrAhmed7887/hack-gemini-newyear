import {
  GoogleGenAI,
  InteractionWebRTCTransport,
  type InteractionWebRTCConnection,
} from "@google/genai";

/**
 * Ephemeral-token WebRTC controller for Click-2 opt-in gemini-live-1 1-turn repair.
 * Uses only short-lived server-minted auth_tokens (never a client-side static API key).
 * Passes ONLY audio tracks to WebRTC so camera video never streams to gemini-live-1.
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

export function createAudioOnlyStream(sourceStream: MediaStream): MediaStream {
  const audioTracks =
    typeof sourceStream.getAudioTracks === "function"
      ? sourceStream.getAudioTracks()
      : sourceStream.getTracks().filter((t) => t.kind === "audio");
  return new MediaStream(audioTracks);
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

  // Strictly strip any video tracks before WebRTC negotiation
  const audioOnlyStream = createAudioOnlyStream(params.mediaStream);

  const transport = new InteractionWebRTCTransport({
    mediaStream: audioOnlyStream,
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
      stopAndRemoveAllTracks(audioOnlyStream);
    },
  };
}
