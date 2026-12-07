// Rozpoznávání znaků – čistá logika bez kamery (dá se proto testovat i mimo prohlížeč).
//
// 1) makeFrame  – z bodů rukou a ramen udělá "otisk" jednoho okamžiku:
//                 tvar ruky (nezávislý na vzdálenosti od kamery) + kde ruka je vůči tělu.
// 2) matchEnd   – porovná naučený pohyb s posledními okamžiky z kamery. Snese, když
//                 člověk znakuje rychleji nebo pomaleji (tzv. DTW – pružné porovnání v čase).
// 3) Recognizer – průběžně sleduje kameru a ozve se, když právě skončil naučený znak.

export const FPS = 10;            // kolik otisků za sekundu ukládáme
export const REST_Y = 1.35;       // ruka níž než 1,35 šířky ramen pod rameny = ruka odpočívá
const LOC_W = 0.6;                // jak moc záleží na poloze ruky oproti jejímu tvaru
const MISS = 1.2;                 // trest, když v jednom okamžiku ruka je a ve druhém chybí
const STEP_PEN = 0.08;            // trest za natahování / zrychlování pohybu
const MARGIN = 0.92;              // vítěz musí být jasně lepší než druhý nejlepší znak
const DEFAULT_THR = 0.6;          // práh pro znak, který má jen jednu ukázku
const MAX_BUF = 45;               // pamatujeme si posledních 4,5 s
const EVAL_EVERY = 2;             // vyhodnocujeme 5× za sekundu
const QUIET_FLUSH = 5;            // 0,5 s bez rukou = znak skončil
const QUIET_PAUSE = 15;           // 1,5 s bez rukou = věta skončila
export const MAX_EXAMPLES = 8;    // víc ukázek na znak nepoužíváme (rychlost)

const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const r3 = (x) => Math.round(x * 1000) / 1000;

// Střed a šířka ramen – podle nich měříme polohu rukou, takže nezáleží na tom,
// jak daleko člověk od kamery stojí.
export function bodyRef(pose, aspect) {
  const ls = pose && pose[11], rs = pose && pose[12];
  if (ls && rs && (ls.visibility ?? 1) > 0.5 && (rs.visibility ?? 1) > 0.5) {
    const sw = Math.hypot((ls.x - rs.x) * aspect, ls.y - rs.y);
    if (sw > 0.04) return { cx: (ls.x + rs.x) / 2 * aspect, cy: (ls.y + rs.y) / 2, sw, ok: true };
  }
  return { cx: 0.5 * aspect, cy: 0.6, sw: 0.35, ok: false };
}

export function makeFrame(res, pose, aspect) {
  const ref = bodyRef(pose, aspect);
  const lms = (res && res.landmarks) || [];
  const wls = (res && res.worldLandmarks) || [];
  const hd = (res && (res.handedness || res.handednesses)) || [];
  const hands = [], rest = [];
  for (let i = 0; i < lms.length; i++) {
    const lm = lms[i];
    if (!lm || lm.length !== 21) continue;
    const lx = (lm[0].x * aspect - ref.cx) / ref.sw;
    const ly = (lm[0].y - ref.cy) / ref.sw;
    if (ref.ok && ly > REST_Y) { rest.push(i); continue; }
    const wl = wls[i] && wls[i].length === 21 ? wls[i] : null;
    const src = wl || lm.map((p) => ({ x: p.x * aspect, y: p.y, z: p.z }));
    const o = src[0], m = src[9];
    const palm = Math.hypot(m.x - o.x, m.y - o.y, m.z - o.z) || 1e-3;
    const s = new Array(63);
    for (let k = 0; k < 21; k++) {
      s[3 * k] = (src[k].x - o.x) / palm;
      s[3 * k + 1] = (src[k].y - o.y) / palm;
      s[3 * k + 2] = (src[k].z - o.z) / palm;
    }
    const name = hd[i] && hd[i][0] && hd[i][0].categoryName;
    hands.push({ side: name === 'Left' ? 'L' : 'R', s, l: [lx, ly] });
  }
  hands.sort((a, b) => (a.side === b.side ? a.l[0] - b.l[0] : a.side === 'R' ? -1 : 1));
  if (hands.length > 2) hands.length = 2;
  return { hands, rest };
}

// Zaokrouhlený otisk pro uložení (menší soubor, stejná přesnost pro porovnání).
export function compactFrame(f) {
  return { hands: f.hands.map((h) => ({ side: h.side, s: h.s.map(r3), l: h.l.map(r3) })) };
}

export function handDist(a, b) {
  let s = 0;
  const as = a.s, bs = b.s;
  for (let k = 0; k < 63; k += 3) {
    const dx = as[k] - bs[k], dy = as[k + 1] - bs[k + 1], dz = (as[k + 2] - bs[k + 2]) * 0.5;
    s += Math.sqrt(dx * dx + dy * dy + dz * dz);
  }
  const lx = a.l[0] - b.l[0], ly = a.l[1] - b.l[1];
  return s / 21 + LOC_W * Math.sqrt(lx * lx + ly * ly);
}

export function frameDist(a, b) {
  const A = a.hands, B = b.hands, na = A.length, nb = B.length;
  if (!na && !nb) return 0;
  if (!na || !nb) return MISS * Math.max(na, nb);
  if (na === 1 && nb === 1) return handDist(A[0], B[0]);
  if (na === 2 && nb === 2) {
    const straight = handDist(A[0], B[0]) + handDist(A[1], B[1]);
    const crossed = handDist(A[0], B[1]) + handDist(A[1], B[0]) + 0.2;
    return Math.min(straight, crossed);
  }
  const one = na === 1 ? A[0] : B[0], two = na === 2 ? A : B;
  return Math.min(handDist(one, two[0]), handDist(one, two[1])) + MISS;
}

// Nejlepší shoda vzoru (naučeného znaku) s úsekem záznamu, který končí posledním okamžikem.
// Začátek úseku se hledá sám. Vrací průměrnou vzdálenost (menší = podobnější).
export function matchEnd(tpl, seq) {
  const m = tpl.length;
  if (!m || !seq.length) return { d: Infinity, start: -1 };
  const from = Math.max(0, seq.length - (2 * m + 2));
  const n = seq.length - from;
  let pD = new Float64Array(n + 1), pL = new Int32Array(n + 1), pS = new Int32Array(n + 1);
  let cD = new Float64Array(n + 1), cL = new Int32Array(n + 1), cS = new Int32Array(n + 1);
  for (let i = 1; i <= m; i++) {
    cD[0] = Infinity; cL[0] = 0; cS[0] = 0;
    const t = tpl[i - 1];
    for (let j = 1; j <= n; j++) {
      const c = frameDist(t, seq[from + j - 1]);
      let bD = pD[j - 1] + c, bL = pL[j - 1] + 1, bS = i === 1 ? j : pS[j - 1];
      const vD = pD[j] + c + STEP_PEN;
      if (vD < bD) { bD = vD; bL = pL[j] + 1; bS = i === 1 ? j : pS[j]; }
      const hD = cD[j - 1] + c + STEP_PEN;
      if (hD < bD) { bD = hD; bL = cL[j - 1] + 1; bS = cS[j - 1]; }
      cD[j] = bD; cL[j] = bL; cS[j] = bS;
    }
    [pD, cD] = [cD, pD]; [pL, cL] = [cL, pL]; [pS, cS] = [cS, pS];
  }
  const D = pD[n], L = pL[n], st = pS[n];
  if (!isFinite(D) || !L) return { d: Infinity, start: -1 };
  const seg = n - st + 1;
  if (seg < Math.max(2, Math.floor(m * 0.5)) || seg > 2 * m + 2) return { d: Infinity, start: -1 };
  return { d: D / L, start: from + st - 1 };
}

// Ze slovníku vezme jen to, co je potřeba k rozpoznávání.
export function prepare(signs) {
  return signs
    .map((s) => ({ id: s.id, label: s.label, ex: s.examples.slice(-MAX_EXAMPLES).map((e) => e.frames).filter((f) => f.length) }))
    .filter((s) => s.ex.length);
}

const median = (a) => { const b = [...a].sort((x, y) => x - y), h = b.length >> 1; return b.length % 2 ? b[h] : (b[h - 1] + b[h]) / 2; };

// Práh pro každý znak podle toho, jak moc se jeho ukázky liší mezi sebou.
export function calibrate(prepared) {
  const thr = {};
  for (const s of prepared) {
    const nn = [];
    for (let i = 0; i < s.ex.length; i++) {
      let b = Infinity;
      for (let j = 0; j < s.ex.length; j++) {
        if (i === j) continue;
        const d = matchEnd(s.ex[i], s.ex[j]).d;
        if (d < b) b = d;
      }
      if (isFinite(b)) nn.push(b);
    }
    thr[s.id] = nn.length ? clamp(median(nn) * 1.8 + 0.05, 0.2, 1.5) : DEFAULT_THR;
  }
  return thr;
}

// Ze společného slovníku vyřadí ukázky, které se od ostatních ukázek stejného znaku
// hodně liší (omyl, jiný znak pod stejným názvem). ex = pole ukázek (každá = pole okamžiků).
export function keepConsistent(ex, factor = 2) {
  const n = ex.length;
  if (n < 4) return ex;
  const d = Array.from({ length: n }, () => new Array(n).fill(0));
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) d[i][j] = d[j][i] = Math.min(matchEnd(ex[i], ex[j]).d, matchEnd(ex[j], ex[i]).d);
  }
  const typ = d.map((row, i) => median(row.filter((_, j) => j !== i)));
  const fin = typ.filter(isFinite);
  if (!fin.length) return ex;
  const limit = median(fin) * factor + 0.05;
  const keep = ex.filter((_, i) => typ[i] <= limit);
  return keep.length >= 2 ? keep : ex;
}

// Kontrola slovníku: každou ukázku zkusí poznat podle ostatních ukázek.
export async function selfCheck(signs) {
  const list = prepare(signs);
  let total = 0, correct = 0;
  const conf = {};
  for (const s of list) {
    for (let i = 0; i < s.ex.length; i++) {
      let best = null, bd = Infinity;
      for (const o of list) {
        for (let j = 0; j < o.ex.length; j++) {
          if (o === s && j === i) continue;
          const d = matchEnd(o.ex[j], s.ex[i]).d;
          if (d < bd) { bd = d; best = o; }
        }
      }
      if (!best) continue;
      total++;
      if (best === s) correct++;
      else { const k = s.label + '\u0000' + best.label; conf[k] = (conf[k] || 0) + 1; }
    }
    await new Promise((r) => setTimeout(r, 0));
  }
  const confusions = Object.entries(conf)
    .map(([k, n]) => { const [a, b] = k.split('\u0000'); return { a, b, n }; })
    .sort((x, y) => y.n - x.n);
  return { total, correct, confusions };
}

export const confidence = (d, t) => clamp(1 - 0.5 * d / t, 0, 1);

export class Recognizer {
  constructor() { this.signs = []; this.thr = {}; this.sens = 1; this.reset(); }
  get ready() { return this.signs.length > 0; }
  setVocab(signs) { this.signs = prepare(signs); this.thr = calibrate(this.signs); this.reset(); }
  reset() {
    this.buf = []; this.id = 0; this.quiet = 0; this.sinceEval = 0;
    this.pending = null; this.off = new Set(); this.paused = true; this.guess = null;
  }
  // Přidá jeden okamžik z kamery. Vrací seznam událostí: {type:'word'} nebo {type:'pause'}.
  push(frame) {
    const out = [];
    if (!frame.hands.length) {
      this.quiet++;
      if (this.quiet === QUIET_FLUSH) {
        if (this.pending) out.push(this._emit());
        this.buf = []; this.off.clear(); this.guess = null;
      }
      if (this.quiet >= QUIET_PAUSE && !this.paused) { out.push({ type: 'pause' }); this.paused = true; }
      return out;
    }
    this.quiet = 0; this.paused = false;
    const f = { hands: frame.hands, id: ++this.id };
    this.buf.push(f);
    if (this.buf.length > MAX_BUF) this.buf.shift();
    if (++this.sinceEval >= EVAL_EVERY) {
      this.sinceEval = 0;
      const ev = this._evaluate();
      if (ev) out.push(ev);
    }
    return out;
  }
  _scores() {
    return this.signs.map((s) => {
      let d = Infinity, start = -1;
      for (const t of s.ex) { const r = matchEnd(t, this.buf); if (r.d < d) { d = r.d; start = r.start; } }
      return { s, d, start };
    }).sort((a, b) => a.d - b.d);
  }
  _evaluate() {
    if (!this.signs.length || this.buf.length < 3) return null;
    const k = this.sens, sc = this._scores();
    for (const r of sc) if (this.off.has(r.s.id) && isFinite(r.d) && r.d > this.thr[r.s.id] * k * 1.3) this.off.delete(r.s.id);
    const top = sc[0];
    this.guess = isFinite(top.d) ? { label: top.s.label, conf: confidence(top.d, this.thr[top.s.id] * k) } : null;
    const cand = sc.find((r) => !this.off.has(r.s.id));
    let ok = false;
    if (cand && isFinite(cand.d)) {
      const rival = sc.find((r) => r.s !== cand.s);
      ok = cand.d < this.thr[cand.s.id] * k && (!rival || cand.d < rival.d * MARGIN);
    }
    const p = this.pending;
    if (p) {
      if (ok && cand.s === p.s && cand.d < p.d) { p.d = cand.d; p.end = this.id; p.from = this._idAt(cand.start); p.wait = 0; }
      else p.wait++;
      if (p.wait >= 2 || (ok && cand.s !== p.s)) return this._emit();
      return null;
    }
    if (ok) this.pending = { s: cand.s, d: cand.d, end: this.id, from: this._idAt(cand.start), wait: 0 };
    return null;
  }
  _idAt(i) { const f = this.buf[Math.max(0, i)]; return f ? f.id : 0; }
  _emit() {
    const p = this.pending;
    this.pending = null;
    // Okamžiky, ve kterých byl znak ukázán – kdyby se aplikace spletla, dají se uložit jako správná ukázka.
    const frames = this.buf.filter((f) => f.id >= p.from && f.id <= p.end).map((f) => ({ hands: f.hands }));
    this.buf = this.buf.filter((f) => f.id > p.end);
    this.off.add(p.s.id);
    return { type: 'word', id: p.s.id, label: p.s.label, d: p.d, conf: confidence(p.d, this.thr[p.s.id] * this.sens), frames };
  }
}
