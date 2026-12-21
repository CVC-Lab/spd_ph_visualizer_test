/**
 * mini_gl_math.js
 * Self-contained 3D matrix, camera projection, deterministic PRNG, and
 * Stiefel / Symplectic mathematical supporting library for WebGL rendering.
 * Zero external dependencies.
 */
(function (global) {
  "use strict";

  const Mat4 = {
    identity() {
      return new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);
    },
    perspective(fovyRad, aspect, near, far) {
      const f = 1.0 / Math.tan(fovyRad * 0.5);
      const nf = 1.0 / (near - far);
      return new Float32Array([
        f / aspect, 0, 0, 0,
        0, f, 0, 0,
        0, 0, (far + near) * nf, -1,
        0, 0, (2 * far * near) * nf, 0
      ]);
    },
    lookAt(eye, center, up) {
      let zx = eye[0] - center[0], zy = eye[1] - center[1], zz = eye[2] - center[2];
      let len = Math.hypot(zx, zy, zz) || 1;
      zx /= len; zy /= len; zz /= len;
      let xx = up[1] * zz - up[2] * zy;
      let xy = up[2] * zx - up[0] * zz;
      let xz = up[0] * zy - up[1] * zx;
      len = Math.hypot(xx, xy, xz) || 1;
      xx /= len; xy /= len; xz /= len;
      const yx = zy * xz - zz * xy;
      const yy = zz * xx - zx * xz;
      const yz = zx * xy - zy * xx;
      return new Float32Array([
        xx, yx, zx, 0,
        xy, yy, zy, 0,
        xz, yz, zz, 0,
        -(xx * eye[0] + xy * eye[1] + xz * eye[2]),
        -(yx * eye[0] + yy * eye[1] + yz * eye[2]),
        -(zx * eye[0] + zy * eye[1] + zz * eye[2]),
        1
      ]);
    },
    multiply(a, b) {
      const out = new Float32Array(16);
      for (let c = 0; c < 4; c++) {
        for (let r = 0; r < 4; r++) {
          out[c * 4 + r] =
            a[0 * 4 + r] * b[c * 4 + 0] +
            a[1 * 4 + r] * b[c * 4 + 1] +
            a[2 * 4 + r] * b[c * 4 + 2] +
            a[3 * 4 + r] * b[c * 4 + 3];
        }
      }
      return out;
    }
  };

  function createPRNG(seed) {
    let s = seed >>> 0;
    function uniform() {
      s |= 0;
      s = (s + 0x6D2B79F5) | 0;
      let t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    }
    function normal() {
      const u1 = Math.max(1e-9, uniform());
      const u2 = uniform();
      return Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
    }
    return { uniform, normal };
  }

  function stiefel2FrameMetrics(thetaRad, mu1, mu2) {
    const v1 = [1, -2, 1, 0, 1, -2, 1, 0].map(x => x / Math.sqrt(12));
    const v2 = [0, 1, 2, -1, 0, 1, 2, -1].map(x => x / Math.sqrt(12));
    const c = Math.cos(thetaRad), s = Math.sin(thetaRad);
    const u1 = new Float32Array(8);
    const u2 = new Float32Array(8);
    let l1_1 = 0, l1_2 = 0, nnz1 = 0, nnz2 = 0;
    for (let i = 0; i < 8; i++) {
      u1[i] = v1[i] * c + v2[i] * s;
      u2[i] = -v1[i] * s + v2[i] * c;
      l1_1 += Math.abs(u1[i]);
      l1_2 += Math.abs(u2[i]);
      if (Math.abs(u1[i]) > 0.03) nnz1++;
      if (Math.abs(u2[i]) > 0.03) nnz2++;
    }
    const lam1 = 4.0, lam2 = 2.8;
    const V_brockett = -0.5 * (
      mu1 * (lam1 * c * c + lam2 * s * s) +
      mu2 * (lam1 * s * s + lam2 * c * c)
    );
    const dV_dtheta = 0.5 * (mu1 - mu2) * (lam1 - lam2) * Math.sin(2.0 * thetaRad);
    const effSpread = 0.5 * (l1_1 * l1_1 + l1_2 * l1_2);
    return { u1, u2, V_brockett, dV_dtheta, effSpread, nnzAvg: 0.5 * (nnz1 + nnz2) };
  }

  global.MiniGLMath = { Mat4, createPRNG, stiefel2FrameMetrics };
})(window);
