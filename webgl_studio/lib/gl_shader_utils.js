/**
 * gl_shader_utils.js
 * Lightweight WebGL shader compilation, mesh builder, and 2x-DPI writeup PNG exporter.
 */
(function (global) {
  "use strict";

  function initWebGL(canvas) {
    const opts = { antialias: true, preserveDrawingBuffer: true, alpha: false };
    return canvas.getContext("webgl", opts) || canvas.getContext("experimental-webgl", opts);
  }

  function compileShader(gl, type, source) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      const msg = gl.getShaderInfoLog(shader);
      gl.deleteShader(shader);
      throw new Error("GLSL Compile Error: " + msg);
    }
    return shader;
  }

  function createProgram(gl, vsSource, fsSource) {
    const vs = compileShader(gl, gl.VERTEX_SHADER, vsSource);
    const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSource);
    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      throw new Error("GLSL Link Error: " + gl.getProgramInfoLog(prog));
    }
    return prog;
  }

  function resizeCanvasToDisplaySize(canvas, dprCap) {
    const dpr = Math.min(window.devicePixelRatio || 1, dprCap || 2);
    const w = Math.max(1, Math.floor(canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(canvas.clientHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
      return true;
    }
    return false;
  }

  function buildParametricGrid(nx, nz) {
    const positions = [], triIndices = [], lineIndices = [];
    for (let j = 0; j <= nz; j++) {
      const v = -1.0 + (2.0 * j) / nz;
      for (let i = 0; i <= nx; i++) {
        positions.push(-1.0 + (2.0 * i) / nx, v);
      }
    }
    const stride = nx + 1;
    for (let j = 0; j < nz; j++) {
      for (let i = 0; i < nx; i++) {
        const a = j * stride + i, b = a + 1, c = a + stride, d = c + 1;
        triIndices.push(a, c, b, b, c, d);
        if (i % 2 === 0) lineIndices.push(a, c);
        if (j % 2 === 0) lineIndices.push(a, b);
      }
    }
    return {
      uv: new Float32Array(positions),
      triIndices: new Uint16Array(triIndices),
      lineIndices: new Uint16Array(lineIndices)
    };
  }

  function exportCompositePNG(glCanvas, chartCanvas, titleText, filename) {
    const pad = 36, headerH = 68;
    const totalW = glCanvas.width + chartCanvas.width + pad * 3;
    const totalH = Math.max(glCanvas.height, chartCanvas.height) + headerH + pad * 2;
    const out = document.createElement("canvas");
    out.width = totalW;
    out.height = totalH;
    const ctx = out.getContext("2d");
    ctx.fillStyle = "#0B101B";
    ctx.fillRect(0, 0, totalW, totalH);
    ctx.fillStyle = "#F1F5F9";
    ctx.font = "bold 26px system-ui, -apple-system, sans-serif";
    ctx.fillText(titleText, pad, 44);
    ctx.strokeStyle = "#1E293B";
    ctx.lineWidth = 2;
    ctx.strokeRect(pad - 2, headerH + pad - 2, glCanvas.width + 4, glCanvas.height + 4);
    ctx.drawImage(glCanvas, pad, headerH + pad);
    const x2 = pad * 2 + glCanvas.width;
    ctx.strokeRect(x2 - 2, headerH + pad - 2, chartCanvas.width + 4, chartCanvas.height + 4);
    ctx.drawImage(chartCanvas, x2, headerH + pad);
    const link = document.createElement("a");
    link.download = filename || "SPD_pH_VI_Snapshot.png";
    link.href = out.toDataURL("image/png");
    link.click();
  }

  global.GLShaderUtils = { initWebGL, createProgram, resizeCanvasToDisplaySize, buildParametricGrid, exportCompositePNG };
})(window);
