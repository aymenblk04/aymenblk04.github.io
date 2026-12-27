/* One cloud of points for the whole page. Each section names an arrangement (data-shape), made by build/shapes.py;
   scrolling from one section to the next moves every point from its place in one to its place in the other. */
const $ = s => document.querySelector(s), canvas = $("#cloud"), still = matchMedia("(prefers-reduced-motion: reduce)").matches, clamp = (v, a, b) => Math.max(a, Math.min(b, v)), mix = (a, b, u) => a + (b - a) * u;
const VIEW = { noise: [0.2, 0.15, 1.15], epichron: [-0.3, 0.14, 1], sgd: [0.55, 0.45, 1], reservoir: [0.4, 0.85, 1], chess: [-0.42, 0.62, 0.92], extremes: [-0.22, 0.1, 1], skin: [-0.2, 0.1, 1] }; // turn, tilt, scale
const CAM = 6.8, COLORS = [[0.44, 0.48, 0.62, 0.8], [1, 0.62, 0.36, 1], [0.53, 0.71, 1, 1], [0.95, 0.94, 0.9, 1], [0.4, 0.45, 0.6, 0]];

$("#lang").onclick = () => { const h = document.documentElement; localStorage.lang = h.lang = h.lang === "fr" ? "en" : "fr"; place(); };

const gl = canvas.getContext("webgl2", { antialias: true, alpha: false }), sections = [...document.querySelectorAll("[data-shape]")];
let shapes, meta, program, loc, w = 1, h = 1, dpr = 1, region = { x: 0, y: 0, zoom: 1 }, pair = "", tags = {}, drag = null, turn = 0, lean = 0, aim = [0, 0], dirty = true;

const VERTEX = `#version 300 es
in vec3 a, b; in vec4 ca, cb; in float sa, sb; uniform float u, wave; uniform vec2 rot, off, px; uniform float scale, tall; out vec4 color;
void main() {
  float id = float(gl_VertexID), wait = fract(sin(id * 12.9898) * 43758.5), t = smoothstep(0., 1., clamp(u * 1.6 - wait * .6, 0., 1.)); // points do not all leave together
  vec3 p = mix(a, b, t); p += wave * sin(3.1416 * t) * .55 * vec3(sin(id * 1.7), cos(id * 2.3), sin(id * 3.1)); p *= scale;
  float c = cos(rot.x), s = sin(rot.x); p = vec3(c * p.x + s * p.z, p.y, c * p.z - s * p.x); c = cos(rot.y); s = sin(rot.y); p = vec3(p.x, c * p.y - s * p.z, c * p.z + s * p.y);
  float d = ${CAM.toFixed(1)} - p.z; gl_Position = vec4((p.xy / d * px + off), 0., 1.);
  color = mix(ca, cb, t); float size = mix(sa, sb, t) * .0021 * px.y * tall / d; gl_PointSize = max(size, 1.6); color.a *= clamp(size / 1.6, .25, 1.) * clamp(1.55 - .11 * (d - 4.), .35, 1.);
}`;
const FRAGMENT = `#version 300 es
precision mediump float; in vec4 color; out vec4 o; void main() { float r = length(gl_PointCoord - .5) * 2.; o = vec4(color.rgb, color.a * smoothstep(1., .55, r)); }`;

function setup() {
  program = gl.createProgram(); for (const [k, s] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]]) { const x = gl.createShader(k); gl.shaderSource(x, s); gl.compileShader(x); if (!gl.getShaderParameter(x, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(x)); gl.attachShader(program, x); }
  gl.linkProgram(program); gl.useProgram(program); loc = Object.fromEntries(["u", "wave", "rot", "off", "px", "scale", "tall"].map(k => [k, gl.getUniformLocation(program, k)]));
  gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA); gl.clearColor(4 / 255, 5 / 255, 12 / 255, 1);
}
function load(bin) { // position 3 x int16 / 8192, colour, size, for each point of each shape
  const n = meta.points, V = new DataView(bin); shapes = {};
  meta.names.forEach((name, k) => { const D = new Float32Array(n * 8); for (let i = 0; i < n; i++) { const o = (k * n + i) * 8, c = COLORS[V.getUint8(o + 6)]; for (let j = 0; j < 3; j++) D[i * 8 + j] = V.getInt16(o + 2 * j, true) / 8192; D.set(c, i * 8 + 3); D[i * 8 + 7] = V.getUint8(o + 7); }
    const buffer = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, buffer); gl.bufferData(gl.ARRAY_BUFFER, D, gl.STATIC_DRAW); shapes[name] = buffer; });
  for (const [name, list] of Object.entries(meta.labels)) tags[name] = list.map(l => { const e = document.createElement("span"); e.innerHTML = `<i lang="en" style="font-style:normal">${l.en}</i><i lang="fr" style="font-style:normal">${l.fr}</i>`; e.style.opacity = 0; $("#labels").append(e); return { ...l, e }; });
}
function bind(A, B) { if (pair === A + B) return; pair = A + B; for (const [s, buffer] of [["a", shapes[A]], ["b", shapes[B]]]) { gl.bindBuffer(gl.ARRAY_BUFFER, buffer); for (const [n, k, o] of [[s, 3, 0], ["c" + s, 4, 3], ["s" + s, 1, 7]]) { const i = gl.getAttribLocation(program, n); gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, k, gl.FLOAT, false, 32, o * 4); } } }

function place() { // the free part of the screen, in per cent, is given by the CSS
  dpr = Math.min(devicePixelRatio || 1, 2); w = canvas.clientWidth; h = canvas.clientHeight; canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); gl.viewport(0, 0, canvas.width, canvas.height);
  const css = getComputedStyle(canvas), [l, r, t, b] = ["--l", "--r", "--t", "--b"].map(k => parseFloat(css.getPropertyValue(k)) / 100), fw = (1 - l - r) * w, fh = (1 - t - b) * h;
  region = { x: l + (1 - l - r) / 2, y: t + (1 - t - b) / 2, zoom: Math.min(fw / 4.25, fh / 3.5) * CAM }; dirty = true; // pixels per unit at the centre, times the distance
}
function where() { // index of the section on screen, and progress to the next one
  let i = 0; while (i < sections.length - 1 && sections[i + 1].offsetTop <= scrollY) i++;
  const A = sections[i], B = sections[i + 1]; if (!B) return [A.dataset.shape, A.dataset.shape, 0, 1]; const from = Math.max(A.offsetTop, B.offsetTop - innerHeight * 0.95), u = clamp((scrollY - from) / (B.offsetTop - from), 0, 1);
  const plain = s => (s.classList.contains("plain") ? 0.3 : 1); return [A.dataset.shape, B.dataset.shape, u, mix(plain(A), plain(B), u)];
}
let last = 0, seen = "";
function frame(now) {
  requestAnimationFrame(frame); const dt = Math.min(0.05, (now - last) / 1000); last = now; const [A, B, u, light] = where(), key = scrollY + "," + turn + "," + lean; if (still && !dirty && key === seen) return; seen = key; dirty = false;
  if (!drag) { turn *= Math.exp(-dt * 0.8); lean *= Math.exp(-dt * 0.8); if (Math.abs(turn) < 1e-4) turn = 0; if (Math.abs(lean) < 1e-4) lean = 0; } aim[0] += (goal[0] - aim[0]) * (1 - Math.exp(-dt * 3)); aim[1] += (goal[1] - aim[1]) * (1 - Math.exp(-dt * 3));
  const a = VIEW[A], b = VIEW[B], v = a.map((x, i) => mix(x, b[i], u * u * (3 - 2 * u))), yaw = v[0] + turn + (still ? 0 : 0.2 * Math.sin(now / 4200) + aim[0] * 0.12), tilt = clamp(v[1] + lean + (still ? 0 : aim[1] * 0.06), -0.3, 1.5);
  bind(A, B); gl.uniform1f(loc.u, u); gl.uniform1f(loc.wave, still ? 0 : 1); gl.uniform2f(loc.rot, yaw, tilt); gl.uniform2f(loc.off, region.x * 2 - 1, 1 - region.y * 2); gl.uniform2f(loc.px, region.zoom * 2 / w, region.zoom * 2 / h); gl.uniform1f(loc.scale, v[2]); gl.uniform1f(loc.tall, canvas.height / 2);
  canvas.style.opacity = light; gl.clear(gl.COLOR_BUFFER_BIT); gl.drawArrays(gl.POINTS, 0, meta.points);
  for (const [name, list] of Object.entries(tags)) { const o = name === A ? clamp(1 - u * 5, 0, 1) : name === B ? clamp(u * 5 - 4, 0, 1) : 0; for (const t of list) { if (t.o !== o) t.e.style.opacity = t.o = o; if (!o) continue;
    const [x0, y0, z0] = t.at.map(q => q * v[2]), x = Math.cos(yaw) * x0 + Math.sin(yaw) * z0, z1 = Math.cos(yaw) * z0 - Math.sin(yaw) * x0, y = Math.cos(tilt) * y0 - Math.sin(tilt) * z1, k = region.zoom / (CAM - Math.cos(tilt) * z1 - Math.sin(tilt) * y0); t.e.style.transform = `translate(${(region.x * w + x * k).toFixed(1)}px,${(region.y * h - y * k).toFixed(1)}px) translate(-50%,-50%)`; } }
  for (const s of sections) s.classList.toggle("on", s.offsetTop <= scrollY + 2 && s.offsetTop + s.offsetHeight - innerHeight * 0.9 > scrollY);
  document.body.classList.toggle("away", scrollY > innerHeight * 0.7);
}
const goal = [0, 0]; addEventListener("pointermove", e => { goal[0] = e.clientX / innerWidth * 2 - 1; goal[1] = e.clientY / innerHeight * 2 - 1; if (drag) { turn = drag.turn + (e.clientX - drag.x) * 0.007; lean = drag.lean + (e.clientY - drag.y) * 0.005; } });
canvas.addEventListener("pointerdown", e => { drag = { x: e.clientX, y: e.clientY, turn, lean }; canvas.setPointerCapture(e.pointerId); }); for (const k of ["pointerup", "pointercancel"]) canvas.addEventListener(k, () => { drag = null; });

if (gl) { setup(); [meta, last] = [await (await fetch("shapes.json")).json(), 0]; load(await (await fetch("shapes.bin")).arrayBuffer()); place(); addEventListener("resize", place); requestAnimationFrame(frame); }
