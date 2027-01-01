/**
 * Imperative playhead timeline bus so 30-FPS requestAnimationFrame playback updates
 * WaveformCanvas and LipKinematicsCanvas directly without triggering React re-renders.
 */
export type TimelineListener = (timeMs: number) => void;

export interface TimelineBus {
  getTimeMs: () => number;
  setTimeMs: (ms: number) => void;
  subscribe: (fn: TimelineListener) => () => void;
}

export function createTimelineBus(initialMs: number = 0): TimelineBus {
  let currentMs = initialMs;
  const listeners = new Set<TimelineListener>();

  return {
    getTimeMs: () => currentMs,
    setTimeMs: (ms: number) => {
      currentMs = ms;
      for (const listener of listeners) {
        listener(ms);
      }
    },
    subscribe: (fn: TimelineListener) => {
      listeners.add(fn);
      return () => {
        listeners.delete(fn);
      };
    },
  };
}
