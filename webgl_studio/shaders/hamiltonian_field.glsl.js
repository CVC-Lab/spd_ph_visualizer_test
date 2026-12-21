/**
 * hamiltonian_field.glsl.js
 * GLSL Vertex & Fragment Shaders for 2D Hamiltonian phase shells,
 * 3D Brockett-Poisson Stiefel landscapes, and GPU particle swarms.
 */
(function (global) {
  "use strict";

  const QUAD_VS = `
    attribute vec2 a_pos;
    varying vec2 v_uv;
    void main() {
      v_uv = a_pos;
      gl_Position = vec4(a_pos, 0.0, 1.0);
    }
  `;

  const PHASE_SPACE_FS = `
    precision highp float;
    varying vec2 v_uv;
    uniform float u_mode;
    uniform float u_time;
    uniform float u_tauH;
    uniform float u_eucR;
    uniform float u_probeAlt;
    uniform float u_aspect;

    void main() {
      vec2 p = vec2(v_uv.x * u_aspect, v_uv.y) * 4.7;
      if (u_mode < 0.5) {
        float portGain = mix(1.25, 0.15, u_probeAlt);
        float H = -0.5 * (portGain * p.x * p.x + 0.90 * p.y * p.y);
        float bands = 0.5 + 0.5 * cos(H * 14.0 - u_time * 1.6);
        vec3 baseCol = vec3(0.05, 0.08, 0.14);
        vec3 sigGlow = vec3(0.05, 0.48, 0.35) * exp(-abs(p.y) * 1.4) * (0.35 + 0.65 * (1.0 - u_probeAlt));
        vec3 distGlow = vec3(0.55, 0.24, 0.06) * exp(-abs(p.x) * 1.8) * 0.28;
        vec3 contourCol = vec3(0.16, 0.28, 0.42) * smoothstep(0.92, 0.99, bands) * 0.45;
        float unitRing = smoothstep(0.06, 0.0, abs(length(p) - 3.2));
        vec3 col = baseCol + sigGlow + distGlow + contourCol + vec3(0.22, 0.65, 0.52) * unitRing * 0.45;
        gl_FragColor = vec4(col, 1.0);
      } else {
        float H = 0.5 * (1.35 * p.x * p.x + 0.85 * p.y * p.y);
        float E0 = 2.40;
        float iso = abs(fract(H * 0.85) - 0.5);
        float contourLine = smoothstep(0.045, 0.008, iso);
        float shellDist = abs(H - E0);
        float inShell = smoothstep(u_tauH + 0.08, u_tauH - 0.08, shellDist);
        float exactOrbit = smoothstep(0.09, 0.01, shellDist);
        float eucRing = smoothstep(0.06, 0.01, abs(length(p) - u_eucR));
        vec3 col = vec3(0.055, 0.08, 0.135) + vec3(0.03, 0.045, 0.07) * (1.0 - smoothstep(0.0, 12.0, H));
        col += vec3(0.14, 0.20, 0.28) * contourLine * 0.55;
        col = mix(col, vec3(0.06, 0.34, 0.25), inShell * 0.42);
        col += vec3(0.12, 0.82, 0.56) * exactOrbit * 0.75;
        col += vec3(0.22, 0.58, 0.96) * eucRing * 0.85;
        gl_FragColor = vec4(col, 1.0);
      }
    }
  `;

  const SURFACE_3D_VS = `
    attribute vec2 a_uv;
    uniform mat4 u_mvp;
    uniform float u_muRatio;
    varying float v_energy;
    varying vec2 v_gridUV;

    void main() {
      v_gridUV = a_uv;
      float theta = a_uv.x * 1.5707963;
      float tilt  = a_uv.y;
      float mu1 = u_muRatio, mu2 = 1.0;
      float c = cos(theta), s = sin(theta);
      float V_base = -0.5 * (mu1 * (4.0 * c * c + 2.8 * s * s) + mu2 * (4.0 * s * s + 2.8 * c * c));
      float V_center = -0.5 * (mu1 + mu2) * 3.4;
      float dV = (V_base - V_center) * 2.2 + 0.55 * tilt * tilt;
      v_energy = dV;
      gl_Position = u_mvp * vec4(a_uv.x * 1.85, dV, a_uv.y * 1.35, 1.0);
    }
  `;

  const SURFACE_3D_FS = `
    precision highp float;
    varying float v_energy;
    varying vec2 v_gridUV;
    uniform float u_wire;

    void main() {
      if (u_wire > 0.5) {
        gl_FragColor = vec4(0.32, 0.75, 0.62, 0.35);
        return;
      }
      float t = clamp((v_energy + 0.75) / 1.45, 0.0, 1.0);
      vec3 lowCol  = vec3(0.05, 0.62, 0.43);
      vec3 midCol  = vec3(0.11, 0.28, 0.48);
      vec3 highCol = vec3(0.78, 0.36, 0.10);
      vec3 col = t < 0.5 ? mix(lowCol, midCol, t * 2.0) : mix(midCol, highCol, (t - 0.5) * 2.0);
      col += vec3(0.25, 0.95, 0.68) * smoothstep(0.045, 0.008, abs(v_gridUV.y)) * 0.45;
      gl_FragColor = vec4(col, 0.94);
    }
  `;

  const PARTICLE_VS = `
    attribute vec3 a_pos;
    attribute vec4 a_color;
    attribute float a_size;
    uniform mat4 u_mvp;
    uniform float u_is3D;
    uniform float u_aspect;
    varying vec4 v_color;

    void main() {
      v_color = a_color;
      if (u_is3D > 0.5) {
        gl_Position = u_mvp * vec4(a_pos, 1.0);
      } else {
        gl_Position = vec4(a_pos.x / (4.7 * u_aspect), a_pos.y / 4.7, 0.0, 1.0);
      }
      gl_PointSize = a_size;
    }
  `;

  const PARTICLE_FS = `
    precision highp float;
    varying vec4 v_color;
    void main() {
      vec2 c = gl_PointCoord - vec2(0.5);
      float r = length(c);
      if (r > 0.5) discard;
      gl_FragColor = vec4(v_color.rgb, smoothstep(0.5, 0.18, r) * v_color.a);
    }
  `;

  global.GLSLShaders = { QUAD_VS, PHASE_SPACE_FS, SURFACE_3D_VS, SURFACE_3D_FS, PARTICLE_VS, PARTICLE_FS };
})(window);
