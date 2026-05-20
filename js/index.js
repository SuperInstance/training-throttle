/**
 * training-throttle — System-aware training throttle with 4 load levels.
 *
 * @module training-throttle
 */

"use strict";

const os = require("os");
const { execSync } = require("child_process");

// ---------------------------------------------------------------------------
// ThrottleLevel
// ---------------------------------------------------------------------------

const ThrottleLevel = Object.freeze({
  FULL:    "full",
  REDUCED: "reduced",
  MINIMAL: "minimal",
  PAUSED:  "paused",
});

// ---------------------------------------------------------------------------
// Load zones: [lo, hi, level, batchMultiplier, numWorkers, gpuFraction, checkInterval]
// ---------------------------------------------------------------------------

const LEVELS = [
  { name: "idle",      lo: 0.0,  hi: 0.3,  level: "full",    batchMultiplier: 1.0,  numWorkers: 4, gpuFraction: 1.0,  checkInterval: 30 },
  { name: "light",     lo: 0.3,  hi: 0.6,  level: "reduced", batchMultiplier: 0.5,  numWorkers: 2, gpuFraction: 0.5,  checkInterval: 15 },
  { name: "busy",      lo: 0.6,  hi: 0.85, level: "minimal", batchMultiplier: 0.25, numWorkers: 1, gpuFraction: 0.25, checkInterval: 10 },
  { name: "saturated", lo: 0.85, hi: 1.0,  level: "paused",  batchMultiplier: 0.0,  numWorkers: 0, gpuFraction: 0.0,  checkInterval: 5  },
];

// ---------------------------------------------------------------------------
// Load detection
// ---------------------------------------------------------------------------

function getCpuLoad() {
  const cpus = os.cpus();
  if (!cpus || cpus.length === 0) return 0.5;
  const load = os.loadavg()[0];
  return Math.min(load / cpus.length, 1.0);
}

function getGpuLoad() {
  try {
    const out = execSync(
      'nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits',
      { encoding: "utf-8", timeout: 5000 }
    );
    const first = out.trim().split("\n")[0];
    return Math.min(parseFloat(first) / 8192, 1.0);
  } catch {
    return 0.0;
  }
}

// ---------------------------------------------------------------------------
// TrainingThrottle
// ---------------------------------------------------------------------------

class TrainingThrottle {
  /**
   * @param {Object} [opts]
   * @param {string} [opts.minLevel="full"] - Floor throttle level.
   * @param {boolean} [opts.preferGpu=true] - Include GPU load.
   * @param {function(): number} [opts.customLoadFn] - Override load detection.
   */
  constructor({ minLevel = "full", preferGpu = true, customLoadFn = null } = {}) {
    this.minLevel = minLevel;
    this.preferGpu = preferGpu;
    this.customLoadFn = customLoadFn;
    this._lastCheck = 0;
    this._lastState = null;
    this._history = [];
  }

  /** Return composite fleet load (0–1). */
  fleetLoad() {
    if (this.customLoadFn) return this.customLoadFn();
    const cpu = getCpuLoad();
    const gpu = this.preferGpu ? getGpuLoad() : 0.0;
    return Math.max(cpu, gpu);
  }

  /** Probe system load and return a throttle state object. */
  check() {
    const load = this.fleetLoad();
    let state = null;

    for (const z of LEVELS) {
      if ((load >= z.lo && load < z.hi) || (z.name === "saturated" && load >= z.hi)) {
        state = {
          level: z.level,
          batchMultiplier: z.batchMultiplier,
          numWorkers: z.numWorkers,
          gpuFraction: z.gpuFraction,
          checkInterval: z.checkInterval,
          reason: `fleet_load=${load.toFixed(2)} zone=${z.name}`,
          shouldTrain: z.level !== "paused",
        };
        break;
      }
    }

    if (!state) {
      state = {
        level: "full", batchMultiplier: 1.0, numWorkers: 4,
        gpuFraction: 1.0, checkInterval: 30,
        reason: `fleet_load=${load.toFixed(2)}`,
        shouldTrain: true,
      };
    }

    // Enforce minLevel
    const order = ["full", "reduced", "minimal", "paused"];
    const minIdx = order.indexOf(this.minLevel);
    const curIdx = order.indexOf(state.level);
    if (curIdx < minIdx) {
      state.level = this.minLevel;
      state.batchMultiplier = Math.min(state.batchMultiplier, 0.25);
      state.numWorkers = Math.min(state.numWorkers, 1);
      state.reason += " (clamped to minLevel)";
    }

    this._lastState = state;
    this._lastCheck = Date.now() / 1000;
    this._history.push({ ts: Date.now() / 1000, state });
    return state;
  }

  /** Whether enough time has elapsed for a new check. */
  shouldCheck() {
    if (!this._lastState) return true;
    return (Date.now() / 1000) - this._lastCheck >= this._lastState.checkInterval;
  }

  /**
   * Return a load-adjusted batch size (minimum 1).
   * @param {number} baseBatch
   */
  effectiveBatchSize(baseBatch) {
    if (this.shouldCheck()) this.check();
    if (!this._lastState) return baseBatch;
    return Math.max(1, Math.floor(baseBatch * this._lastState.batchMultiplier));
  }

  /** Return full check history. */
  history() { return [...this._history]; }

  /** One-line human-readable summary. */
  summary() {
    const s = this._lastState || this.check();
    return `[${s.level}] batch×${s.batchMultiplier.toFixed(2)} workers=${s.numWorkers} gpu=${Math.round(s.gpuFraction*100)}% | ${s.reason}`;
  }
}

module.exports = { TrainingThrottle, ThrottleLevel, LEVELS };
