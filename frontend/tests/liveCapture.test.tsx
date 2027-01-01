import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

const startEphemeralLiveRepairMock = vi.fn();

vi.mock("../src/services/liveWebRtc", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../src/services/liveWebRtc")>();
  return {
    ...actual,
    startEphemeralLiveRepair: (...args: unknown[]) => startEphemeralLiveRepairMock(...args),
  };
});

vi.mock("@mediapipe/tasks-vision", () => ({
  FilesetResolver: {
    forVisionTasks: vi.fn(async () => ({})),
  },
  FaceLandmarker: {
    createFromOptions: vi.fn(async () => ({
      detectForVideo: vi.fn(() => ({
        faceLandmarks: [],
        faceBlendshapes: [],
        facialTransformationMatrixes: [],
      })),
    })),
  },
}));

import { LiveCaptureView } from "../src/components/LiveCaptureView";

class FakeMediaStream {
  tracks: MediaStreamTrack[];
  removeTrack = vi.fn((track: MediaStreamTrack) => {
    this.tracks = this.tracks.filter((t) => t !== track);
  });

  constructor(tracks: MediaStreamTrack[] = []) {
    this.tracks = tracks;
  }

  getTracks() {
    return this.tracks;
  }

  getAudioTracks() {
    return this.tracks.filter((t) => t.kind === "audio");
  }

  getVideoTracks() {
    return this.tracks.filter((t) => t.kind === "video");
  }
}

describe("LiveCaptureView privacy, unmount cleanup, and audio-only WebRTC", () => {
  beforeEach(() => {
    startEphemeralLiveRepairMock.mockReset();
    vi.stubGlobal("MediaStream", FakeMediaStream);
  });

  it("never auto-starts camera or mic on mount and displays honest Gemini API consent copy", () => {
    const getUserMedia = vi.fn();
    Object.defineProperty(navigator, "mediaDevices", {
      configurable: true,
      value: { getUserMedia },
    });

    render(<LiveCaptureView pendingRepair={null} />);

    expect(getUserMedia).not.toHaveBeenCalled();
    expect(
      screen.getByText(
        "Camera landmarks run locally in your browser; when you analyze or repair, short audio and optional mouth crops are processed by the Gemini API (store=False, not stored by this app)."
      )
    ).toBeInTheDocument();
  });

  it("stops and removes all tracks if getUserMedia resolves after component unmounts (P1-4)", async () => {
    const user = userEvent.setup();
    let resolveStream!: (stream: MediaStream) => void;
    const pendingPromise = new Promise<MediaStream>((resolve) => {
      resolveStream = resolve;
    });

    const getUserMedia = vi.fn(() => pendingPromise);
    Object.defineProperty(navigator, "mediaDevices", {
      configurable: true,
      value: { getUserMedia },
    });

    const { unmount } = render(<LiveCaptureView pendingRepair={null} />);
    await user.click(screen.getByRole("button", { name: /Enable camera and mic/i }));
    expect(getUserMedia).toHaveBeenCalledTimes(1);

    // Unmount BEFORE permission prompt resolves
    unmount();

    const videoTrack = { kind: "video", stop: vi.fn() } as unknown as MediaStreamTrack;
    const audioTrack = { kind: "audio", stop: vi.fn() } as unknown as MediaStreamTrack;
    const lateStream = new FakeMediaStream([videoTrack, audioTrack]);

    resolveStream(lateStream as unknown as MediaStream);

    await waitFor(() => {
      expect(videoTrack.stop).toHaveBeenCalledTimes(1);
      expect(audioTrack.stop).toHaveBeenCalledTimes(1);
      expect(lateStream.removeTrack).toHaveBeenCalledWith(videoTrack);
      expect(lateStream.removeTrack).toHaveBeenCalledWith(audioTrack);
    });
  });

  it("passes an audio-only MediaStream (zero video tracks) to WebRTC and forwards candidate_set_token (P1-5)", async () => {
    const user = userEvent.setup();
    const videoTrack = { kind: "video", stop: vi.fn() } as unknown as MediaStreamTrack;
    const audioTrack = { kind: "audio", stop: vi.fn() } as unknown as MediaStreamTrack;
    const mixedStream = new FakeMediaStream([videoTrack, audioTrack]);

    Object.defineProperty(navigator, "mediaDevices", {
      configurable: true,
      value: {
        getUserMedia: vi.fn(async () => mixedStream),
      },
    });

    const onLiveSession = vi.fn();
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      const body = init?.body ? JSON.parse(String(init.body)) : undefined;
      if (url.endsWith("/api/live-session")) {
        onLiveSession(body);
        return new Response(
          JSON.stringify({
            live_available: true,
            interaction_id: "interactions/test-1",
            auth_token: "auth_tokens/ephemeral-test",
            model_used: "gemini-live-1",
            api_version: "v1beta",
            live_quota_remaining_today: 17,
            fallback_endpoint: "/api/repair-turn",
          }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }
      return new Response("{}", { status: 404 });
    });

    const stopLiveMock = vi.fn(async () => {});
    startEphemeralLiveRepairMock.mockResolvedValue({
      interactionId: "interactions/test-1",
      stop: stopLiveMock,
    });

    render(
      <LiveCaptureView
        pendingRepair={{
          sessionNonce: "sess_123",
          question: "Are you asking us NOT to move your chair?",
          candidates: ["Don't move my chair."],
          candidateSetToken: "signed_cand_token_xyz",
        }}
      />
    );

    await user.click(screen.getByRole("button", { name: /Enable camera and mic/i }));
    await waitFor(() => {
      expect(screen.getByRole("button", { name: /^Stop$/i })).toBeInTheDocument();
    });

    await user.click(screen.getByRole("button", { name: /Try live voice repair/i }));

    await waitFor(() => {
      expect(onLiveSession).toHaveBeenCalledWith(
        expect.objectContaining({
          candidate_set_token: "signed_cand_token_xyz",
        })
      );
      expect(startEphemeralLiveRepairMock).toHaveBeenCalledTimes(1);
    });

    const callArg = startEphemeralLiveRepairMock.mock.calls[0][0] as {
      mediaStream: MediaStream;
    };
    expect(callArg.mediaStream.getAudioTracks()).toHaveLength(1);
    expect(callArg.mediaStream.getVideoTracks()).toHaveLength(0);

    // Clicking Stop completes WebRTC session AND stops/removes every track
    await user.click(screen.getByRole("button", { name: /^Stop$/i }));
    await waitFor(() => {
      expect(stopLiveMock).toHaveBeenCalledTimes(1);
      expect(videoTrack.stop).toHaveBeenCalledTimes(1);
      expect(audioTrack.stop).toHaveBeenCalledTimes(1);
    });
  });
});
