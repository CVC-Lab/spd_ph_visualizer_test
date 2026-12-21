/**
 * sim_engine.js
 * Real-time simulation engine for the three SPD-pH-VI interactive walkthroughs.
 */
(function (global) {
  "use strict";

  const { createPRNG, stiefel2FrameMetrics } = global.MiniGLMath;

  class SPDSimulationEngine {
    constructor() {
      this.params = {
        probeAlternating: false,
        rOversample: 20,
        gammaOff: 4.5,
        muRatio: 2.0,
        thetaInitDeg: 48.0,
        dampingStiefel: 0.65,
        fiberSize: 36,
        tauH: 1.10,
        eucR: 4.10,
        epsDP: 1.0
      };
      this.resetAll();
    }

    resetAll() {
      this.time = 0.0;
      this._initTab1();
      this._initTab2();
      this._initTab3();
    }

    _initTab1() {
      const rng = createPRNG(101);
      this.tab1Particles = [];
      for (let i = 0; i < 36; i++) {
        this.tab1Particles.push({
          x: 0.04 + 0.05 * rng.normal(),
          y: 2.35 + 0.45 * rng.normal(),
          vx: 0.0,
          vy: 0.0,
          kind: i < 24 ? "ph" : "oja"
        });
      }
      this.tab1History = {
        t: [0],
        errPH: [0.999],
        errOja: [0.999],
        errDT: [0.995],
        errRTPM: [0.750],
        portContrast: 0.0625
      };
    }

    _initTab2() {
      this.thetaRad = (this.params.thetaInitDeg * Math.PI) / 180.0;
      this.omegaTheta = 0.0;
      this.tiltDeviation = 0.55;
      this.tiltVel = 0.0;
      this.tab2Trail = [];
    }

    _initTab3() {
      const rng = createPRNG(2026);
      this.tab3Points = [];
      for (let i = 0; i < 75; i++) {
        const ang = rng.uniform() * Math.PI * 2.0;
        const E = Math.max(1.35, Math.min(3.45, 2.4 + 0.36 * rng.normal()));
        this.tab3Points.push({
          ang, E,
          q: Math.sqrt((2.0 * E) / 1.35) * Math.cos(ang),
          p: Math.sqrt((2.0 * E) / 0.85) * Math.sin(ang),
          kind: "clean"
        });
      }
      for (let i = 0; i < 18; i++) {
        const q = 2.75 + 0.22 * rng.normal();
        const p = 2.58 + 0.22 * rng.normal();
        this.tab3Points.push({ q, p, ang: 0, E: 0.5 * (1.35 * q * q + 0.85 * p * p), kind: "stealth" });
      }
      const htCoords = [
        [3.6, -2.9], [0.12, 0.14], [-0.18, -0.11], [3.75, -2.45],
        [-3.5, 3.0], [-3.2, -2.8], [0.05, -0.08], [2.85, -3.15]
      ];
      for (const [q, p] of htCoords) {
        this.tab3Points.push({ q, p, ang: 0, E: 0.5 * (1.35 * q * q + 0.85 * p * p), kind: "heavytail" });
      }
    }

    step(dt) {
      this.time += dt;
      const rng = createPRNG(((this.time * 1000) | 0) + 17);
      const sTrue = 4.0;
      const signalGateFactor = Math.max(0.05, 1.0 - 0.72 * Math.sqrt(sTrue / Math.max(sTrue, this.params.rOversample)));
      const portBoost = this.params.probeAlternating ? 0.02 : 0.88;
      this.tab1History.portContrast = this.params.probeAlternating ? 0.001 : 0.0625;

      let meanOverlapPH = 0.0, countPH = 0, meanOverlapOja = 0.0, countOja = 0;
      for (const pt of this.tab1Particles) {
        if (pt.kind === "ph") {
          const fx = (1.15 * pt.x + portBoost) * signalGateFactor;
          const fy = -this.params.gammaOff * 0.45 * pt.y;
          pt.vx = Math.exp(-0.55 * dt) * pt.vx + fx * dt + 0.05 * rng.normal() * Math.sqrt(dt);
          pt.vy = Math.exp(-this.params.gammaOff * dt) * pt.vy + fy * dt + 0.04 * rng.normal() * Math.sqrt(dt);
          pt.x += pt.vx * dt;
          pt.y += pt.vy * dt;
          const norm = Math.hypot(pt.x, pt.y) || 1.0;
          if (norm > 3.2) { pt.x *= 3.2 / norm; pt.y *= 3.2 / norm; }
          meanOverlapPH += Math.abs(pt.x) / Math.max(0.5, Math.hypot(pt.x, pt.y));
          countPH++;
        } else {
          pt.x += (0.12 * pt.x + 0.08 * rng.normal()) * dt;
          pt.y += (0.25 * (2.8 - Math.abs(pt.y)) + 0.65 * rng.normal()) * dt;
          const norm = Math.hypot(pt.x, pt.y) || 1.0;
          pt.x *= Math.min(1.0, 3.2 / norm);
          pt.y *= Math.min(1.0, 3.2 / norm);
          meanOverlapOja += Math.abs(pt.x) / Math.max(0.5, Math.hypot(pt.x, pt.y));
          countOja++;
        }
      }

      if (this.tab1History.t.length < 240 && this.time - this.tab1History.t[this.tab1History.t.length - 1] >= 0.12) {
        const ovPH = Math.min(0.994, meanOverlapPH / Math.max(1, countPH));
        const ovOja = Math.min(0.45, meanOverlapOja / Math.max(1, countOja));
        const psiRTPM = (0.5 / Math.sqrt(0.75)) * Math.pow(1.22, this.time * 0.95);
        this.tab1History.t.push(this.time);
        this.tab1History.errPH.push(Math.max(0.009, 1.0 - ovPH * ovPH));
        this.tab1History.errOja.push(Math.max(0.78, 1.0 - ovOja * ovOja));
        this.tab1History.errDT.push(0.995);
        this.tab1History.errRTPM.push(Math.max(0.012, 1.0 / (1.0 + psiRTPM * psiRTPM)));
      }

      const m2 = stiefel2FrameMetrics(this.thetaRad, this.params.muRatio, 1.0);
      this.omegaTheta = Math.exp(-this.params.dampingStiefel * dt) * this.omegaTheta - 2.4 * m2.dV_dtheta * dt + 0.02 * rng.normal() * Math.sqrt(dt);
      this.thetaRad = Math.max(-1.52, Math.min(1.52, this.thetaRad + this.omegaTheta * dt));
      this.tiltVel = Math.exp(-1.4 * dt) * this.tiltVel - 3.2 * this.tiltDeviation * dt;
      this.tiltDeviation += this.tiltVel * dt;
      this.tab2Trail.push({ theta: this.thetaRad, tilt: this.tiltDeviation, V: m2.V_brockett });
      if (this.tab2Trail.length > 90) this.tab2Trail.shift();

      for (const pt of this.tab3Points) {
        if (pt.kind === "clean") {
          pt.ang -= 1.07 * dt;
          pt.q = Math.sqrt((2.0 * pt.E) / 1.35) * Math.cos(pt.ang);
          pt.p = Math.sqrt((2.0 * pt.E) / 0.85) * Math.sin(pt.ang);
        }
      }
    }

    getTab3Stats() {
      const E0 = 2.40, tauH = this.params.tauH, eucR = this.params.eucR;
      let cleanKept = 0, cleanTot = 0, stealthRejShell = 0, stealthMissedEuc = 0, stealthTot = 0;
      for (const pt of this.tab3Points) {
        const H = 0.5 * (1.35 * pt.q * pt.q + 0.85 * pt.p * pt.p);
        const inShell = Math.abs(H - E0) <= tauH;
        const inEuc = Math.hypot(pt.q, pt.p) <= eucR;
        if (pt.kind === "clean") {
          cleanTot++;
          if (inShell) cleanKept++;
        } else if (pt.kind === "stealth") {
          stealthTot++;
          if (!inShell) stealthRejShell++;
          if (inEuc) stealthMissedEuc++;
        }
      }
      const d = 1000.0, F = this.params.fiberSize, eps = this.params.epsDP;
      const densePower = (d * d) / (eps * eps * 1000.0);
      const sparsePower = (F * F) / (eps * eps * 1000.0);
      const reduction = (d * d) / Math.max(1.0, F * F);
      return { cleanKept, cleanTot, stealthRejShell, stealthMissedEuc, stealthTot, densePower, sparsePower, reduction };
    }
  }

  global.SPDSimulationEngine = SPDSimulationEngine;
})(window);
