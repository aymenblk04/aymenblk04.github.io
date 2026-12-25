// Excess risk on the shown disc and the last positions of 300 runs, from the demo of averaged-sgd. Usage: node sgd.mjs path/to/averaged-sgd
const { problem, simulate, STAR, RUNS, FRAMES, rng } = await import(new URL(process.argv[2] + "/docs/core.js", "file:///"));
const pb = problem(1), u = rng(5), r = simulate({ N: 5000, c: 10, flat: 1, decreasing: false, start: [0, 0] }, 1), at = (a, b) => [a - STAR[0], b - STAR[1], pb.excess(a, b)], out = { dust: [], rings: [], last: [], avg: [], path: [], pathAvg: [] };
for (let i = 0; i < 2600; i++) { const q = 2.9 * Math.sqrt(u()), t = 2 * Math.PI * u(); out.dust.push(at(STAR[0] + q * Math.cos(t), STAR[1] + q * Math.sin(t))); }
for (let l = 1; l <= 11; l++) { const v = 0.24 * (l / 11) ** 2, n = 60 + 30 * l; for (let i = 0; i < n; i++) { const t = 2 * Math.PI * i / n; let a = 0, b = 2.9; const f = q => pb.excess(STAR[0] + q * Math.cos(t), STAR[1] + q * Math.sin(t)); if (f(b) < v) continue; for (let k = 0; k < 24; k++) { const m = (a + b) / 2; f(m) < v ? (a = m) : (b = m); } out.rings.push([a * Math.cos(t), a * Math.sin(t), v]); } }
for (let i = 0; i < RUNS; i++) { const p = (i * FRAMES + FRAMES - 1) * 4; out.last.push(at(r.F[p], r.F[p + 1])); out.avg.push(at(r.F[p + 2], r.F[p + 3])); }
for (let i = 0; i < r.path.length; i += 2) { const p = r.path[i]; out.path.push(at(p[1], p[2])); out.pathAvg.push(at(p[3], p[4])); }
console.log(JSON.stringify(out));
