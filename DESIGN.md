# DESIGN.md — `Say It My Way`

Root design-system specification for `Say It My Way` (Audio + 30-FPS Lip-Movement Edition). Every frontend component and screen must adhere to these rules before and during implementation.

## 1. Visual Theme & Atmosphere

`Say It My Way` is an adult (18+) everyday assistive speech-clarity and speaker-controlled communication repair instrument. Its aesthetic draws from **tactile precision assistive hardware (Braun / Swiss architectural instrumentation)**: calm daylight stone surfaces, deep Baltic ink typography, generous motor-accessible touch targets, and surgical chromatic restraint where high-saturation red and emerald appear **only** to signify an intercepted silent overwrite or an explicitly speaker-confirmed phrase.

The opening viewport skips marketing fluff and opens directly into the live **Mute-Safe Side-by-Side Repair Workbench** so any judge or helper understands the problem and tries the confirmation loop within 5 seconds, even with sound muted.

## 2. Color Palette & Roles

All text/surface pairings meet or exceed **WCAG 2.2 AA (`>= 4.5:1`)**, with confirmation cards meeting **WCAG AAA (`>= 7:1`)**. Provide a daylight default theme and a low-glare evening ink theme toggled via a connected segmented switch (`[data-theme="daylight"]` and `[data-theme="ink"]`).

### Daylight Studio (Default)
- `--bg-canvas`: `#F3F5F8` (Cool architectural stone canvas, zero beige/cream)
- `--bg-surface`: `#FFFFFF` (Primary instrument card and stage surface)
- `--bg-subtle`: `#E8ECF2` (Recessed waveform well and segmented track)
- `--text-primary`: `#0B1320` (Deep Baltic ink, `17.4:1` on white)
- `--text-muted`: `#42526B` (Slate steel secondary prose, `7.6:1` on white)
- `--border-hairline`: `#D0D8E5` (`1px` structural separation)
- `--border-strong`: `#94A3B8` (High-visibility interactive control boundary)
- `--accent-primary`: `#1D4ED8` (Cobalt signal for active lip-contour mesh, focus rings, and primary CTA)
- `--accent-primary-soft`: `#EFF6FF` (Focused candidate tint)
- `--state-overwrite-text`: `#991B1B` / `--state-overwrite-bg`: `#FEF2F2` / `--state-overwrite-border`: `#F87171` (Audio-only silent overwrite alert)
- `--state-gate-text`: `#92400E` / `--state-gate-bg`: `#FFFBEB` / `--state-gate-border`: `#FBBF24` (`gemini-decision-2` conflict / negation guard)
- `--state-confirmed-text`: `#065F46` / `--state-confirmed-bg`: `#ECFDF5` / `--state-confirmed-border`: `#34D399` (Speaker-confirmed phrase & voicing active)

### Low-Glare Evening (`[data-theme="ink"]`)
- `--bg-canvas`: `#0B1320`
- `--bg-surface`: `#111C2E`
- `--bg-subtle`: `#1A2740`
- `--text-primary`: `#F8FAFC`
- `--text-muted`: `#A8B8D0`
- `--border-hairline`: `#243452`
- `--border-strong`: `#4B638A`
- `--accent-primary`: `#60A5FA`
- `--accent-primary-soft`: `#172554`
- `--state-overwrite-text`: `#FCA5A5` / `--state-overwrite-bg`: `#3B1219` / `--state-overwrite-border`: `#EF4444`
- `--state-gate-text`: `#FCD34D` / `--state-gate-bg`: `#36260B` / `--state-gate-border`: `#F59E0B`
- `--state-confirmed-text`: `#6EE7B7` / `--state-confirmed-bg`: `#083326` / `--state-confirmed-border`: `#10B981`

## 3. Typography Rules

- **Maximum 2 font families** loaded via Google Fonts `<link rel="preconnect">`:
  - **Display & Headings:** `'Plus Jakarta Sans', system-ui, sans-serif` (`weights: 600, 700`, tight display tracking `-0.03em`).
  - **Body, Controls & Telemetry:** `'Inter', system-ui, sans-serif` (`weights: 400, 500, 600`) with `font-variant-numeric: tabular-nums` applied to all millisecond timings, probabilities (`noul`), frame rates, and benchmark tables. Do **not** load a 3rd monospace font.
- **Strict 3-size body scale below the opening headline** (brand wordmark and opening `<h1>` exempt):
  1. `--text-heading`: `1.375rem` (`22px`, line-height `1.25`, weight `700`) — Section `<h2>`, candidate phrase text on confirmation cards.
  2. `--text-body`: `1.0625rem` (`17px`, line-height `1.55`, weight `400/500`, max-width `65ch`) — All body prose, bullet lists, rationales, and primary controls.
  3. `--text-sm`: `0.875rem` (`14px`, line-height `1.45`, weight `500`) — Secondary metadata, table cells, axis captions, and provenance notes. **Zero `< 13px` text anywhere above the fold.**
- ** opening `<h1>`:** `clamp(2.1rem, 3.8vw, 3.35rem)`, line-height `1.05`, tracking `-0.035em`, whole headline without italic `<br><em>` splits.
- **Case & punctuation:** Sentence case for all UI labels, tabs, and table headers (zero `ALL CAPS` tracked-out micro-kickers). Zero em-dashes or spaced en-dashes in generated UI headings, labels, or explanations (preserve quoted speaker utterances verbatim).

## 4. Component Stylings

- **Single-Line Top Masthead:** Compact `60px` height, bold `Say It My Way` wordmark on the left, connected segmented workspace switcher (`Sandbox replay` | `Live camera & mic` | `Offline benchmark`) in the center, and theme toggle on the right. Clean `1px` bottom hairline separation on scroll.
- **Side-by-Side "Silent Overwrite Caught" Workbench:**
  - **Left Column (`Audio-only baseline`):** Acoustic waveform canvas + red locked transcript panel demonstrating how audio-only top-1 commits a meaning-changing error without asking.
  - **Right Column (`Audio + 30-FPS lip movement`):** Real 6-frame privacy-cropped lower-face mouth-ROI strip + synchronized `mouthClose` / `mouthPucker` / `headYaw` trace zooming onto the bilabial closure window, paired with human-readable conflict and negation safety bars (with raw `gemini-decision-2` `noul` scores, model IDs, and `HMAC-SHA256` `jti` security details neatly tucked inside a collapsible `<details>` **Technical details** drawer) and the confirmation deck.
- **Motor-Accessible Confirmation Deck (4 Large Interactive Cards):**
  - 3 ranked candidate cards (`1`, `2`, `3` keyboard shortcuts) + 1 prominent **`None of these: ask one yes or no question`** card (`0` or `Escape` shortcut).
  - Minimum touch height `76px`, `12px` border radius, `2px` border (`--border-strong` at rest, `--accent-primary` on focus/hover, `--state-confirmed-border` once confirmed), `3px` high-visibility focus ring (`outline-offset: 2px`).
  - Head-nod / head-shake dwell progress indicator (`600 ms` fill bar) so hands-free speakers see exact visual feedback before confirmation commits.
- **Scenario & Honesty Switcher (Non-Button Control):**
  - Connected segmented radio bar above the replay stage with 4 real recorded audio-visual captures (`CREMA-D` `ODbL v1.0` + `GRID` `CC BY 4.0`) plus **`A case our system got wrong`** (honest `/p, b, m/` intra-viseme bilabial limit capture).
- **Confirmed Voicing Bar:**
  - Remains locked (`Voicing blocked until speaker confirms`) until a confirmation token is minted. Once confirmed, plays `gemini-3.8-flash-lite-tts` audio (or live fallback notice), displays `"AI-voiced via Gemini (SynthID preserved)"`, and offers `"Play original voice"` alongside it.

## 5. Layout & Spacing

- **Container:** `max-width: 1240px`, centered, `24px` horizontal padding on desktop (`16px` on `390px` mobile).
- **8px Spatial Grid:** `8px`, `16px`, `24px`, `32px`, `48px`.
- **Responsive Breakpoints:**
  - Desktop (`>= 1024px`): 12-column grid (`5` cols Audio-Only Baseline + Lip Kinematics viewport, `7` cols `gemini-decision-2` Gate + Confirmation Deck, or clean `50/50` comparison above full-width confirmation deck).
  - Tablet / Mobile (`< 1024px`, tested at `390x844`): Single-column vertical flow with sticky active confirmation bar, zero horizontal overflow, and `>= 56px` mobile tap targets.
- **No nested card cages:** Separate internal subsections using `1px` hairlines (`--border-hairline`) and whitespace rather than boxes inside boxes inside boxes.

## 6. Depth, Motion & States

- **Transitions:** Explicit properties only (`transition: border-color 160ms cubic-bezier(0.22, 1, 0.36, 1), background-color 160ms cubic-bezier(0.22, 1, 0.36, 1), transform 160ms cubic-bezier(0.22, 1, 0.36, 1)`). Never use `transition: all`.
- **Lip-Contour Canvas Animation:** Smooth `requestAnimationFrame` 30-FPS playback synchronized to the utterance timeline cursor, highlighting the `0.14s` bilabial closure window. Under `@media (prefers-reduced-motion: reduce)`, step cleanly to the peak keyframe without continuous oscillation.
- **Camera & Mic Privacy State:** Never auto-start camera or microphone on page load. Show a clear consent notice (`"Camera landmarks run locally in your browser; when you analyze or repair, short audio and optional mouth crops are processed by the Gemini API (store=False, not stored by this app). This demo uses the Gemini free tier. Google may use submitted audio and images to improve its products. Do not submit confidential or patient information."`), an active recording indicator when push-to-speak is pressed, and an immediate `Stop` action that calls `track.stop()` and removes video tracks.

## 7. Do's & Don'ts

- **DO** start every section directly with its `<h1>` or `<h2>` leading with user benefit.
- **DO** make Click 1 100% self-explanatory with sound muted and zero login, API key, or camera prompt.
- **DO** keep `"None of these: ask one yes or no question"` and `"A case our system got wrong"` first-class, visible controls.
- **DON'T** add `.eyebrow` kickers, decorative non-interactive pills/badges, `01`/`02` heading numbers, fake `"LIVE"` pulsing dots when no stream is active, or hero bottom stat strips.
- **DON'T** make any clinical, diagnostic, disease-grading, emergency, or medical-advice claim anywhere in copy, tooltips, or prompts (frame strictly as an everyday speech-clarity and communication repair aid for adults 18+).
