// Zkouška rozpoznávání na umělých (vymyšlených) znacích – bez kamery.
// Spuštění:  node test/recognizer.test.mjs
import { Recognizer, selfCheck, compactFrame, keepConsistent } from '../recognizer.js';

let seed = 12345;
const rnd = () => { seed |= 0; seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());
const pick = (a) => a[Math.floor(rnd() * a.length)];

// Několik tvarů ruky a míst – znaky je sdílejí, takže se od sebe liší jen částečně.
const SHAPES = Array.from({ length: 5 }, () => Array.from({ length: 63 }, () => (rnd() * 2 - 1) * 1.2));
const PLACES = [[0, -1.2], [0, -0.3], [0.6, 0.2], [-0.5, 0.4], [0.2, 0.9], [0.9, -0.6]];

function makeSign(twoHands) {
  const keys = Array.from({ length: 2 + Math.floor(rnd() * 2) }, () => ({ s: pick(SHAPES), l: pick(PLACES) }));
  return { keys, len: 10 + Math.floor(rnd() * 10), twoHands };
}
const lerp = (a, b, t) => a.map((x, i) => x + (b[i] - x) * t);
function perform(sign, noise = 1) {
  const speed = 0.75 + rnd() * 0.55, T = Math.max(4, Math.round(sign.len * speed));
  const shift = [gauss() * 0.08, gauss() * 0.08];
  const frames = [];
  for (let f = 0; f < T; f++) {
    const u = (f / (T - 1)) * (sign.keys.length - 1), i = Math.min(Math.floor(u), sign.keys.length - 2), t = u - i;
    const a = sign.keys[i], b = sign.keys[i + 1];
    const s = lerp(a.s, b.s, t).map((x) => x + gauss() * 0.05 * noise);
    const l = lerp(a.l, b.l, t).map((x, k) => x + shift[k] + gauss() * 0.06 * noise);
    const hands = [{ side: 'R', s, l }];
    if (sign.twoHands) hands.push({ side: 'L', s: s.map((x) => -x), l: [-l[0], l[1]] });
    frames.push({ hands });
  }
  return frames;
}
function transition(fromF, toF, n) {
  const out = [];
  for (let k = 1; k <= n; k++) {
    const t = k / (n + 1);
    if (fromF.hands.length !== toF.hands.length) { out.push(t < 0.5 ? fromF : toF); continue; }
    out.push({ hands: fromF.hands.map((h, i) => ({ side: h.side, s: lerp(h.s, toF.hands[i].s, t), l: lerp(h.l, toF.hands[i].l, t) })) });
  }
  return out;
}

const NSIGNS = 15, NEX = 5;
const signs = Array.from({ length: NSIGNS }, (_, i) => ({ id: 's' + i, label: 'Z' + i, def: makeSign(rnd() < 0.3) }));
const unknown = Array.from({ length: 6 }, () => makeSign(rnd() < 0.3));
const vocab = signs.map((s) => ({ id: s.id, label: s.label, examples: Array.from({ length: NEX }, () => ({ frames: perform(s.def).map(compactFrame) })) }));

const t0 = performance.now();
const chk = await selfCheck(vocab);
console.log(`Kontrola slovníku: ${chk.correct}/${chk.total} správně (${(performance.now() - t0).toFixed(0)} ms)`, chk.confusions.slice(0, 3));

const rec = new Recognizer();
rec.setVocab(vocab);
const empty = { hands: [] };

let exact = 0, wordsOk = 0, wordsAll = 0, extra = 0, falseOnUnknown = 0, unknownShown = 0, evalMs = 0, pushes = 0;
const SENT = 60;
const segLens = [];
for (let n = 0; n < SENT; n++) {
  const words = Array.from({ length: 2 + Math.floor(rnd() * 4) }, () => pick(signs));
  const stream = [];
  let expect = [];
  let prev = null;
  for (const w of words) {
    const useUnknown = rnd() < 0.15;
    const fr = useUnknown ? perform(pick(unknown)) : perform(w.def);
    if (prev) stream.push(...transition(prev, fr[0], 2 + Math.floor(rnd() * 3)));
    stream.push(...fr);
    prev = fr[fr.length - 1];
    if (useUnknown) { unknownShown++; expect.push(null); } else expect.push(w.label);
  }
  for (let k = 0; k < 18; k++) stream.push(empty);
  const got = [];
  for (const f of stream) {
    const a = performance.now();
    for (const ev of rec.push(f)) if (ev.type === 'word') { got.push(ev.label); segLens.push(ev.frames.length); }
    evalMs += performance.now() - a; pushes++;
  }
  const want = expect.filter(Boolean);
  if (got.join() === want.join()) exact++;
  // jednoduché porovnání: kolik očekávaných slov je ve výsledku ve správném pořadí
  let gi = 0;
  for (const w of want) { const at = got.indexOf(w, gi); if (at >= 0) { wordsOk++; gi = at + 1; } }
  wordsAll += want.length;
  extra += Math.max(0, got.length - want.length);
  if (expect.includes(null) && got.length > want.length) falseOnUnknown++;
}
console.log(`Věty přeložené přesně: ${exact}/${SENT}`);
console.log(`Poznaná slova: ${wordsOk}/${wordsAll} (${(100 * wordsOk / wordsAll).toFixed(1)} %)`);
console.log(`Slova navíc (omylem): ${extra}; neznámé znaky ukázány ${unknownShown}×, z toho omyl ve větě: ${falseOnUnknown}`);
console.log(`Průměrný čas na okamžik: ${(evalMs / pushes).toFixed(2)} ms`);
segLens.sort((a, b) => a - b);
console.log(`Délka uloženého úseku u poznaného slova: nejméně ${segLens[0]}, typicky ${segLens[segLens.length >> 1]} okamžiků (znak má 8–25)`);

// Společný slovník: ukázka jiného znaku omylem pod stejným názvem se má vyřadit.
let caught = 0, wrongDrop = 0;
for (let n = 0; n < 40; n++) {
  const [a, b] = [pick(signs), pick(signs)];
  if (a === b) { n--; continue; }
  const ex = Array.from({ length: 6 }, () => perform(a.def, 1.6).map(compactFrame));
  const bad = perform(b.def).map(compactFrame);
  const kept = keepConsistent([...ex, bad]);
  if (!kept.includes(bad)) caught++;
  wrongDrop += ex.filter((e) => !kept.includes(e)).length;
}
console.log(`Čištění společného slovníku: chybná ukázka vyřazena ${caught}/40×, dobrých ukázek vyřazeno omylem ${wrongDrop}/240`);
