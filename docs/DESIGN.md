---
name: Obsidian Optical Instrument
product: Attn-Dist-Net v4 — Live Training Intelligence Console
domain: Digital Pathology · Real-Time ML Telemetry
colors:
  canvas-void: "#06070A"
  surface-carbon: "#0C0E14"
  surface-elevated: "#12151F"
  hairline-border: "rgba(255, 255, 255, 0.075)"
  hairline-strong: "rgba(255, 255, 255, 0.14)"
  specular-top: "rgba(255, 255, 255, 0.06)"
  ink-primary: "#F4F6FA"
  ink-secondary: "#8D96A8"
  ink-tertiary: "#555E70"
  accent-hematoxylin: "#6366F1"
  accent-eosin: "#F43F5E"
  accent-mint: "#10B981"
  accent-amber: "#F59E0B"
typography:
  display:
    fontFamily: "'Space Grotesk', -apple-system, BlinkMacSystemFont, 'SF Pro Display', sans-serif"
    letterSpacing: "-0.025em"
  mono:
    fontFamily: "'JetBrains Mono', 'SF Mono', ui-monospace, Menlo, monospace"
    fontVariantNumeric: "tabular-nums"
spacing:
  unit: 4px
  panel-padding: 16px
  grid-gap: 12px
radius:
  shell: 12px
  control: 7px
  pill: 999px
motion:
  ease-out-expo: "cubic-bezier(0.22, 1, 0.36, 1)"
  ease-spring: "cubic-bezier(0.34, 1.56, 0.64, 1)"
  micro-ms: 140
  panel-ms: 280
  gauge-ms: 520
  stagger-ms: 45
---

# Attn-Dist-Net v4 — UI/UX & Motion Design Specification (`DESIGN.md`)

## 1. Visual Philosophy — "Obsidian Optical Instrument"
Reject generic dark-slate-blue (`#0F172A`) rounded-box SaaS dashboards. This interface is modeled after **high-precision optical pathology instrumentation** (Zeiss / Leica Aperio) combined with **Linear / Vercel telemetry restraint**:

- **Near-black obsidian canvas (`#06070A`)** with a subtle `1px` architectural hairline grid — letting H&E histopathology tissue patches and live telemetry traces carry all the chromatic weight.
- **Domain-Derived Chromatic Restraint:**
  - **Hematoxylin Indigo (`#6366F1`)** — primary interactive focus, `mPQ`, HV vectors.
  - **Eosin Crimson (`#F43F5E`)** — validation loss, thermal alert, neoplastic highlights.
  - **Instrument Mint (`#10B981`)** — live WebSocket/Redis heartbeat, `bPQ` gains, positive deltas.
  - **Calibration Amber (`#F59E0B`)** — encoder freeze warmup, baseline reference lines.
- **Specular Depth, Zero Heavy Drop Shadows:** Panels separate via `1px` hairlines (`rgba(255,255,255,0.075)`) and a `1px` inner top highlight (`inset 0 1px 0 rgba(255,255,255,0.06)`).

## 2. Information Architecture (Above-the-Fold Hierarchy)
1. **48px Precision Telemetry Rail (Sticky Top):** Live transport badge (`REDIS PUB/SUB` or `WS DIRECT`) with measured **end-to-end latency in ms**, pulsing heartbeat, active model/encoder spec, M4 Thermal Pressure pill, Encoder Freeze state, throughput (`img/s`), and ETA.
2. **Asymmetric Hero Stage (60% / 40%):**
   - **Left — Live Microscope Stage:** The visual proof of model intelligence belongs *front and center*. Displays the fixed PanNuke validation patch across 4 channels (`H&E`, `Ground Truth`, `Predicted 5-Class`, `HV Gradient`), with an **interactive Epoch Scrubber**, **Play/Pause Timelapse**, and a **Drag-Curtain Comparator** (wipe between Epoch 1 and Latest). While awaiting Epoch 1, displays a calibrated optical reticle scan animation rather than a dead empty box.
   - **Right — Intelligence Core & Live Oscilloscope:**
     - **Animated Intelligence Ring Gauge** (`0.5·bPQ + 0.5·mPQ`) with smooth arc interpolation and live delta vs. v2 baseline (`0.3971` raw / `0.6029` calibrated).
     - **60fps Canvas Step-Loss Oscilloscope** streaming every optimizer step in real time with a glowing phosphor head.
     - **2×2 Tabular KPI Matrix** (`bPQ`, `mPQ`, `Val Dice / IoU`, `Best Checkpoint`).
3. **Analytical Charts & Collapsible Epoch Ledger:** Dual interactive SVG charts with magnetic crosshair tooltips, clickable legend filters, and a dense monospace epoch table.

## 3. Motion & Micro-Interaction Contract
Grounded in purposeful hardware-accelerated motion (`transform`, `opacity`, `stroke-dashoffset` only):
- **Tabular Number Tweening:** Every live KPI interpolates smoothly over `260ms` using `requestAnimationFrame` + `font-variant-numeric: tabular-nums` so numbers never jitter horizontally.
- **Snappy Tactile Controls:** Buttons respond with `transform: scale(0.97)` on `:active` (`140ms` `ease-out-expo`).
- **Live Data Pulse:** When a WebSocket/Redis packet arrives, the oscilloscope trace appends smoothly and the latency pill flashes a `180ms` specular ring.
- **Staggered Entrance:** Panels enter with `translateY(8px) -> 0` and `opacity: 0 -> 1` staggered by `45ms`.
- **Reduced Motion:** Full `@media (prefers-reduced-motion: reduce)` override disables all non-essential transitions and scanline animations.

## 4. Ultra-Low-Latency Transport Architecture
```text
PyTorch Trainer (M4 MPS)
  ├─► Redis Pub/Sub channel `attndist:telemetry:<run>`  (<0.3 ms)
  │     └─► FastAPI `/ws` async subscriber ──► Browser WebSocket (<2 ms E2E)
  └─► Atomic `logs/live_status.json` fallback (zero-config when Redis is off)
        └─► FastAPI `/ws` 100ms mtime watcher ──► Browser WebSocket
```
