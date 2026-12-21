/**
 * app.js
 * Main interactive WebGL + 2D Telemetry Studio controller.
 */
(function () {
  "use strict";

  const { Mat4, stiefel2FrameMetrics } = window.MiniGLMath;
  const { initWebGL, createProgram, resizeCanvasToDisplaySize, buildParametricGrid, exportCompositePNG } = window.GLShaderUtils;
  const Shaders = window.GLSLShaders;
  const Engine = new window.SPDSimulationEngine();

  let activeTab = 1, isPlaying = true, camYaw = 0.58, camPitch = 0.48, isDragging = false, lastMouseX = 0, lastMouseY = 0;
  const glCanvas = document.getElementById("glCanvas");
  const chartCanvas = document.getElementById("chartCanvas");
  const ctx2d = chartCanvas.getContext("2d");
  const gl = initWebGL(glCanvas);

  let quadProg = null, surfProg = null, ptProg = null;
  let quadBuf = null, gridUVBuf = null, gridTriBuf = null, gridLineBuf = null;
  let gridCounts = { tri: 0, line: 0 };
  let ptPosBuf = null, ptColBuf = null, ptSizeBuf = null;

  if (gl) {
    quadProg = createProgram(gl, Shaders.QUAD_VS, Shaders.PHASE_SPACE_FS);
    surfProg = createProgram(gl, Shaders.SURFACE_3D_VS, Shaders.SURFACE_3D_FS);
    ptProg = createProgram(gl, Shaders.PARTICLE_VS, Shaders.PARTICLE_FS);

    quadBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 1,-1, -1,1, -1,1, 1,-1, 1,1]), gl.STATIC_DRAW);

    const grid = buildParametricGrid(44, 32);
    gridCounts.tri = grid.triIndices.length;
    gridCounts.line = grid.lineIndices.length;

    gridUVBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, gridUVBuf);
    gl.bufferData(gl.ARRAY_BUFFER, grid.uv, gl.STATIC_DRAW);

    gridTriBuf = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gridTriBuf);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, grid.triIndices, gl.STATIC_DRAW);

    gridLineBuf = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gridLineBuf);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, grid.lineIndices, gl.STATIC_DRAW);

    ptPosBuf = gl.createBuffer();
    ptColBuf = gl.createBuffer();
    ptSizeBuf = gl.createBuffer();
  }

  glCanvas.addEventListener("mousedown", (e) => { isDragging = true; lastMouseX = e.clientX; lastMouseY = e.clientY; });
  window.addEventListener("mouseup", () => { isDragging = false; });
  window.addEventListener("mousemove", (e) => {
    if (!isDragging || activeTab !== 2) return;
    camYaw += (e.clientX - lastMouseX) * 0.008;
    camPitch = Math.max(0.15, Math.min(1.25, camPitch + (e.clientY - lastMouseY) * 0.008));
    lastMouseX = e.clientX; lastMouseY = e.clientY;
  });

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      activeTab = parseInt(btn.dataset.tab, 10);
      document.querySelectorAll(".control-panel").forEach(p => p.classList.add("hidden"));
      document.getElementById("controls-tab" + activeTab).classList.remove("hidden");
      updateTitles();
    });
  });

  function updateTitles() {
    const glTitle = document.getElementById("glPanelTitle");
    const chartTitle = document.getElementById("chartPanelTitle");
    if (activeTab === 1) {
      glTitle.textContent = "WebGL Phase Field: Coupled Signal Subspace S vs. 0.90 Distractor Subspace";
      chartTitle.textContent = "Live Subspace Error sin^2(v_hat, v_1) & Port Energy Contrast (d=10,000, s=4)";
    } else if (activeTab === 2) {
      glTitle.textContent = "WebGL 3D Brockett-Poisson Potential V(U) on Stiefel Cotangent Bundle (Drag to Orbit)";
      chartTitle.textContent = "Coupled Lattice Modes (Shared Masses {2,3}) & Column Support Spread";
    } else {
      glTitle.textContent = "WebGL Symplectic Energy Shell |H(q,p) - E_bar| <= tau_H vs. Euclidean Ball";
      chartTitle.textContent = "Sparse Dual Fiber (epsilon, delta)-DP Noise Power & Outlier Rejection";
    }
  }

  document.getElementById("btnPlayPause").addEventListener("click", (e) => {
    isPlaying = !isPlaying;
    e.target.textContent = isPlaying ? "Pause" : "Play";
  });
  document.getElementById("btnStep").addEventListener("click", () => {
    isPlaying = false;
    document.getElementById("btnPlayPause").textContent = "Play";
    Engine.step(0.08);
  });
  document.getElementById("btnReset").addEventListener("click", () => { Engine.resetAll(); });
  document.getElementById("btnExport").addEventListener("click", () => {
    const titles = {
      1: "SPD-pH-VI Walkthrough 1: Escaping the General-Covariance Trap (Conjecture 1)",
      2: "SPD-pH-VI Walkthrough 2A: Deflation-Free Brockett-Poisson Stiefel Flow (Open Problem 2)",
      3: "SPD-pH-VI Walkthrough 2B: Symplectic Energy-Shell Filtering & Sparse Fiber DP"
    };
    exportCompositePNG(glCanvas, chartCanvas, titles[activeTab], `SPD_pH_VI_Tab${activeTab}_Writeup.png`);
  });

  document.getElementById("btnProbeToggle").addEventListener("click", (e) => {
    Engine.params.probeAlternating = !Engine.params.probeAlternating;
    e.target.textContent = Engine.params.probeAlternating
      ? "Port Mode: Alternating (+,-,+,-) [Destructive]"
      : "Port Mode: Coherent (+,+,+,+) [Constructive]";
  });

  const bindSlider = (id, valId, prop, fmt) => {
    const el = document.getElementById(id), lbl = document.getElementById(valId);
    el.addEventListener("input", () => {
      const v = parseFloat(el.value);
      Engine.params[prop] = v;
      lbl.textContent = fmt ? fmt(v) : v.toFixed(2);
      if (prop === "thetaInitDeg") {
        Engine.thetaRad = (v * Math.PI) / 180.0;
        Engine.omegaTheta = 0.0;
        Engine.tiltDeviation = 0.48;
      }
    });
  };
  bindSlider("sliderROver", "valROver", "rOversample", v => `${v | 0} (s^2=16)`);
  bindSlider("sliderGammaOff", "valGammaOff", "gammaOff", v => v.toFixed(1));
  bindSlider("sliderMuRatio", "valMuRatio", "muRatio", v => v.toFixed(2));
  bindSlider("sliderTheta0", "valTheta0", "thetaInitDeg", v => `${v | 0} deg`);
  bindSlider("sliderFiber", "valFiber", "fiberSize", v => `|F|=${v | 0}`);
  bindSlider("sliderTauH", "valTauH", "tauH", v => v.toFixed(2));
  bindSlider("sliderEps", "valEps", "epsDP", v => v.toFixed(2));

  function renderWebGL() {
    if (!gl) return;
    resizeCanvasToDisplaySize(glCanvas, 2);
    gl.viewport(0, 0, glCanvas.width, glCanvas.height);
    gl.clearColor(0.045, 0.065, 0.11, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    const aspect = glCanvas.width / Math.max(1, glCanvas.height);

    if (activeTab === 1 || activeTab === 3) {
      gl.disable(gl.DEPTH_TEST);
      gl.useProgram(quadProg);
      const posLoc = gl.getAttribLocation(quadProg, "a_pos");
      gl.bindBuffer(gl.ARRAY_BUFFER, quadBuf);
      gl.enableVertexAttribArray(posLoc);
      gl.vertexAttribPointer(posLoc, 2, gl.FLOAT, false, 0, 0);

      gl.uniform1f(gl.getUniformLocation(quadProg, "u_mode"), activeTab === 1 ? 0.0 : 1.0);
      gl.uniform1f(gl.getUniformLocation(quadProg, "u_time"), Engine.time);
      gl.uniform1f(gl.getUniformLocation(quadProg, "u_tauH"), Engine.params.tauH);
      gl.uniform1f(gl.getUniformLocation(quadProg, "u_eucR"), Engine.params.eucR);
      gl.uniform1f(gl.getUniformLocation(quadProg, "u_probeAlt"), Engine.params.probeAlternating ? 1.0 : 0.0);
      gl.uniform1f(gl.getUniformLocation(quadProg, "u_aspect"), aspect);
      gl.drawArrays(gl.TRIANGLES, 0, 6);

      const positions = [], colors = [], sizes = [];
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      if (activeTab === 1) {
        for (const pt of Engine.tab1Particles) {
          positions.push(pt.x, pt.y, 0.0);
          if (pt.kind === "ph") { colors.push(0.12, 0.92, 0.64, 0.95); sizes.push(9.5 * dpr); }
          else { colors.push(0.95, 0.48, 0.14, 0.88); sizes.push(7.5 * dpr); }
        }
      } else {
        for (const pt of Engine.tab3Points) {
          positions.push(pt.q, pt.p, 0.0);
          const H = 0.5 * (1.35 * pt.q * pt.q + 0.85 * pt.p * pt.p);
          const inShell = Math.abs(H - 2.40) <= Engine.params.tauH;
          if (pt.kind === "clean") { colors.push(0.15, 0.88, 0.60, inShell ? 0.95 : 0.4); sizes.push(7.5 * dpr); }
          else if (pt.kind === "stealth") { colors.push(0.95, 0.20, 0.58, 0.95); sizes.push(10.5 * dpr); }
          else { colors.push(0.96, 0.56, 0.12, 0.85); sizes.push(8.5 * dpr); }
        }
      }
      drawPointSprites(positions, colors, sizes, Mat4.identity(), false, aspect);
    } else {
      gl.enable(gl.DEPTH_TEST);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      const radius = 4.3;
      const eye = [
        radius * Math.cos(camPitch) * Math.sin(camYaw),
        radius * Math.sin(camPitch),
        radius * Math.cos(camPitch) * Math.cos(camYaw)
      ];
      const mvp = Mat4.multiply(Mat4.perspective(0.68, aspect, 0.1, 25.0), Mat4.lookAt(eye, [0, -0.1, 0], [0, 1, 0]));

      gl.useProgram(surfProg);
      const uvLoc = gl.getAttribLocation(surfProg, "a_uv");
      gl.bindBuffer(gl.ARRAY_BUFFER, gridUVBuf);
      gl.enableVertexAttribArray(uvLoc);
      gl.vertexAttribPointer(uvLoc, 2, gl.FLOAT, false, 0, 0);
      gl.uniformMatrix4fv(gl.getUniformLocation(surfProg, "u_mvp"), false, mvp);
      gl.uniform1f(gl.getUniformLocation(surfProg, "u_muRatio"), Engine.params.muRatio);

      gl.uniform1f(gl.getUniformLocation(surfProg, "u_wire"), 0.0);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gridTriBuf);
      gl.drawElements(gl.TRIANGLES, gridCounts.tri, gl.UNSIGNED_SHORT, 0);

      gl.uniform1f(gl.getUniformLocation(surfProg, "u_wire"), 1.0);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gridLineBuf);
      gl.drawElements(gl.LINES, gridCounts.line, gl.UNSIGNED_SHORT, 0);

      const positions = [], colors = [], sizes = [];
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const mu1 = Engine.params.muRatio, V_center = -0.5 * (mu1 + 1.0) * 3.4;
      for (let i = 0; i < Engine.tab2Trail.length; i++) {
        const tr = Engine.tab2Trail[i];
        const dV = (tr.V - V_center) * 2.2 + 0.55 * tr.tilt * tr.tilt;
        positions.push((tr.theta / 1.5707963) * 1.85, dV + 0.04, tr.tilt * 1.35);
        const frac = (i + 1) / Engine.tab2Trail.length;
        colors.push(0.2, 0.96, 0.72, frac * 0.85);
        sizes.push((4.0 + 7.5 * frac) * dpr);
      }
      const mMin = stiefel2FrameMetrics(0.0, mu1, 1.0);
      positions.push(0.0, (mMin.V_brockett - V_center) * 2.2 + 0.05, 0.0);
      colors.push(1.0, 0.86, 0.25, 1.0);
      sizes.push(13.0 * dpr);
      drawPointSprites(positions, colors, sizes, mvp, true, aspect);
    }
  }

  function drawPointSprites(positions, colors, sizes, mvp, is3D, aspect) {
    if (positions.length === 0) return;
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(ptProg);

    const pLoc = gl.getAttribLocation(ptProg, "a_pos");
    gl.bindBuffer(gl.ARRAY_BUFFER, ptPosBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(positions), gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(pLoc);
    gl.vertexAttribPointer(pLoc, 3, gl.FLOAT, false, 0, 0);

    const cLoc = gl.getAttribLocation(ptProg, "a_color");
    gl.bindBuffer(gl.ARRAY_BUFFER, ptColBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(colors), gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(cLoc);
    gl.vertexAttribPointer(cLoc, 4, gl.FLOAT, false, 0, 0);

    const sLoc = gl.getAttribLocation(ptProg, "a_size");
    gl.bindBuffer(gl.ARRAY_BUFFER, ptSizeBuf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(sizes), gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(sLoc);
    gl.vertexAttribPointer(sLoc, 1, gl.FLOAT, false, 0, 0);

    gl.uniformMatrix4fv(gl.getUniformLocation(ptProg, "u_mvp"), false, mvp);
    gl.uniform1f(gl.getUniformLocation(ptProg, "u_is3D"), is3D ? 1.0 : 0.0);
    gl.uniform1f(gl.getUniformLocation(ptProg, "u_aspect"), aspect);
    gl.drawArrays(gl.POINTS, 0, positions.length / 3);
  }

  function renderTelemetry2D() {
    resizeCanvasToDisplaySize(chartCanvas, 2);
    const W = chartCanvas.width, H = chartCanvas.height;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    ctx2d.fillStyle = "#0F172A";
    ctx2d.fillRect(0, 0, W, H);
    if (activeTab === 1) drawTab1Chart(W, H, dpr);
    else if (activeTab === 2) drawTab2Chart(W, H, dpr);
    else drawTab3Chart(W, H, dpr);
  }

  function drawTab1Chart(W, H, dpr) {
    const padL = 58 * dpr, padR = 24 * dpr, padT = 32 * dpr, padB = 46 * dpr;
    const pw = W - padL - padR, ph = H - padT - padB;
    ctx2d.strokeStyle = "#1E293B"; ctx2d.lineWidth = 1 * dpr;
    ctx2d.fillStyle = "#94A3B8"; ctx2d.font = `${11 * dpr}px system-ui, sans-serif`;
    const logMin = -2.1, logMax = 0.1;
    const mapY = (val) => padT + ph * (1.0 - (Math.log10(Math.max(0.008, Math.min(1.2, val))) - logMin) / (logMax - logMin));
    [1.0, 0.3, 0.1, 0.03, 0.01].forEach((tick) => {
      const y = mapY(tick);
      ctx2d.beginPath(); ctx2d.moveTo(padL, y); ctx2d.lineTo(padL + pw, y); ctx2d.stroke();
      ctx2d.fillText(tick.toFixed(2), 10 * dpr, y + 4 * dpr);
    });
    const hist = Engine.tab1History;
    const tMax = Math.max(12.0, hist.t[hist.t.length - 1]);
    const mapX = (t) => padL + pw * (t / tMax);
    const plotSeries = (arr, color, dash) => {
      ctx2d.save(); ctx2d.strokeStyle = color; ctx2d.lineWidth = 2.4 * dpr;
      ctx2d.setLineDash(dash.map(d => d * dpr));
      ctx2d.beginPath();
      for (let i = 0; i < arr.length; i++) {
        const x = mapX(hist.t[i]), y = mapY(arr[i]);
        if (i === 0) ctx2d.moveTo(x, y); else ctx2d.lineTo(x, y);
      }
      ctx2d.stroke(); ctx2d.restore();
    };
    plotSeries(hist.errDT, "#A78BFA", [6, 4]);
    plotSeries(hist.errOja, "#F97316", [3, 3]);
    plotSeries(hist.errRTPM, "#38BDF8", [2, 4]);
    plotSeries(hist.errPH, "#10B981", []);

    const leg = [
      ["SPD-pH-VI (~1.7e8 ops)", "#10B981"],
      ["RTPM (d=10^4 restarts, 1.2e11 ops)", "#38BDF8"],
      ["Streaming Oja (0.90 trap)", "#F97316"],
      ["Diagonal Thresholding", "#A78BFA"]
    ];
    leg.forEach(([txt, col], idx) => {
      const lx = padL + 12 * dpr, ly = padT + ph - (76 - idx * 18) * dpr;
      ctx2d.fillStyle = col; ctx2d.fillRect(lx, ly - 8 * dpr, 14 * dpr, 4 * dpr);
      ctx2d.fillStyle = "#E2E8F0"; ctx2d.fillText(txt, lx + 20 * dpr, ly - 2 * dpr);
    });
    const curErr = hist.errPH[hist.errPH.length - 1];
    document.getElementById("hudMetric1").textContent = `sin^2 Err: ${curErr.toFixed(4)}`;
    document.getElementById("hudMetric2").textContent = `Delta H_port: +${hist.portContrast.toFixed(4)}`;
    document.getElementById("hudMetric3").textContent = `Speedup vs RTPM: ~700x`;
  }

  function drawTab2Chart(W, H, dpr) {
    const m = stiefel2FrameMetrics(Engine.thetaRad, Engine.params.muRatio, 1.0);
    const deg = (Engine.thetaRad * 180.0) / Math.PI;
    ctx2d.fillStyle = "#CBD5E1"; ctx2d.font = `bold ${12 * dpr}px system-ui, sans-serif`;
    ctx2d.fillText("Coupled Mass-Spring Chain (Overlapping Modes Share Masses 2 & 3)", 22 * dpr, 28 * dpr);
    const cy = H * 0.25, xStart = W * 0.14, xStep = (W * 0.72) / 4;
    for (let i = 0; i < 5; i++) {
      const disp = (i < 4 ? m.u1[i] : 0) * Math.sin(Engine.time * 4.0) * 26 * dpr;
      const mx = xStart + i * xStep + disp;
      if (i > 0) {
        const prevDisp = (i - 1 < 4 ? m.u1[i - 1] : 0) * Math.sin(Engine.time * 4.0) * 26 * dpr;
        ctx2d.strokeStyle = "#475569"; ctx2d.lineWidth = 2.2 * dpr;
        ctx2d.beginPath(); ctx2d.moveTo(xStart + (i - 1) * xStep + prevDisp, cy); ctx2d.lineTo(mx, cy); ctx2d.stroke();
      }
      ctx2d.fillStyle = (i === 1 || i === 2) ? "#10B981" : (i <= 3 ? "#38BDF8" : "#334155");
      ctx2d.beginPath(); ctx2d.arc(mx, cy, 16 * dpr, 0, Math.PI * 2); ctx2d.fill();
      ctx2d.fillStyle = "#0F172A"; ctx2d.fillText(`m${i + 1}`, mx - 9 * dpr, cy + 4 * dpr);
    }
    const barTop = H * 0.50, barH = H * 0.34;
    ctx2d.fillStyle = "#CBD5E1";
    ctx2d.fillText(`Frame Support Bars at Gauge Angle theta = ${deg.toFixed(1)} deg (Active Support: ${m.nnzAvg.toFixed(1)} coords/col)`, 22 * dpr, barTop - 10 * dpr);
    const labels = ["q1", "q2*", "q3*", "q4", "p1", "p2*", "p3*", "p4"];
    const bw = (W - 70 * dpr) / 8;
    for (let i = 0; i < 8; i++) {
      const bx = 36 * dpr + i * bw;
      const h1 = Math.abs(m.u1[i]) * barH * 1.45, h2 = Math.abs(m.u2[i]) * barH * 1.45;
      ctx2d.fillStyle = "#10B981"; ctx2d.fillRect(bx + 4 * dpr, barTop + barH - h1, bw * 0.36, h1);
      ctx2d.fillStyle = "#38BDF8"; ctx2d.fillRect(bx + 6 * dpr + bw * 0.36, barTop + barH - h2, bw * 0.36, h2);
      ctx2d.fillStyle = "#94A3B8"; ctx2d.font = `${10.5 * dpr}px system-ui, sans-serif`;
      ctx2d.fillText(labels[i], bx + 8 * dpr, barTop + barH + 16 * dpr);
    }
    document.getElementById("hudMetric1").textContent = `Gauge theta: ${deg.toFixed(1)} deg`;
    document.getElementById("hudMetric2").textContent = `Brockett V(U): ${m.V_brockett.toFixed(3)}`;
    document.getElementById("hudMetric3").textContent = `Support Spread: ${m.effSpread.toFixed(2)} (min 5.33)`;
  }

  function drawTab3Chart(W, H, dpr) {
    const st = Engine.getTab3Stats();
    ctx2d.fillStyle = "#E2E8F0"; ctx2d.font = `bold ${12.5 * dpr}px system-ui, sans-serif`;
    ctx2d.fillText("Total Injected (epsilon, delta)-DP Noise Power (Log10 Scale)", 24 * dpr, 30 * dpr);
    const bars = [
      { label: "Ambient Dense DP (d=1000)", val: st.densePower, col: "#3B82F6" },
      { label: "SPD-pH-VI (|F|=72 Oversampled)", val: (72 * 72) / (Engine.params.epsDP ** 2 * 1000), col: "#34D399" },
      { label: `Active Sparse Fiber (|F|=${Engine.params.fiberSize | 0})`, val: st.sparsePower, col: "#10B981" }
    ];
    const topY = 56 * dpr, rowH = 54 * dpr, maxW = W - 80 * dpr;
    bars.forEach((b, idx) => {
      const y = topY + idx * rowH;
      const logFrac = Math.max(0.04, (Math.log10(Math.max(0.1, b.val)) + 1.2) / 4.6);
      ctx2d.fillStyle = "#94A3B8"; ctx2d.font = `${11 * dpr}px system-ui, sans-serif`;
      ctx2d.fillText(`${b.label}: ${b.val.toFixed(2)} x 10^3`, 24 * dpr, y);
      ctx2d.fillStyle = "#1E293B"; ctx2d.fillRect(24 * dpr, y + 8 * dpr, maxW, 18 * dpr);
      ctx2d.fillStyle = b.col; ctx2d.fillRect(24 * dpr, y + 8 * dpr, maxW * Math.min(1.0, logFrac), 18 * dpr);
    });
    const boxY = H * 0.60;
    ctx2d.fillStyle = "#1E293B"; ctx2d.fillRect(24 * dpr, boxY, W - 48 * dpr, H - boxY - 22 * dpr);
    ctx2d.fillStyle = "#F8FAFC"; ctx2d.font = `bold ${12 * dpr}px system-ui, sans-serif`;
    ctx2d.fillText("Symplectic Energy-Shell vs. Naive Euclidean Ball Audit", 38 * dpr, boxY + 26 * dpr);
    ctx2d.font = `${11.5 * dpr}px system-ui, sans-serif`;
    ctx2d.fillStyle = "#34D399"; ctx2d.fillText(`Clean Orbit Points Retained in Shell: ${st.cleanKept} / ${st.cleanTot}`, 38 * dpr, boxY + 52 * dpr);
    ctx2d.fillStyle = "#F43F5E"; ctx2d.fillText(`Stealth alpha-Outliers Missed by Euclidean Ball (||x||<=R): ${st.stealthMissedEuc} / ${st.stealthTot}`, 38 * dpr, boxY + 76 * dpr);
    ctx2d.fillStyle = "#38BDF8"; ctx2d.fillText(`Stealth alpha-Outliers Rejected by Symplectic Energy Shell: ${st.stealthRejShell} / ${st.stealthTot}`, 38 * dpr, boxY + 100 * dpr);
    document.getElementById("hudMetric1").textContent = `DP Noise Reduction: ${st.reduction.toFixed(0)}x lower`;
    document.getElementById("hudMetric2").textContent = `Stealth Rejected: ${st.stealthRejShell}/${st.stealthTot}`;
    document.getElementById("hudMetric3").textContent = `Active Fiber |F_t|: ${Engine.params.fiberSize | 0}`;
  }

  let lastTS = performance.now();
  function frame(now) {
    const dt = Math.min(0.05, (now - lastTS) / 1000.0);
    lastTS = now;
    if (isPlaying) Engine.step(dt);
    renderWebGL();
    renderTelemetry2D();
    requestAnimationFrame(frame);
  }
  updateTitles();
  requestAnimationFrame(frame);
})();
