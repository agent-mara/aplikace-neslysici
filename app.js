// Znakový překladač – obrazovka, kamera, učení znaků, titulky a odpověď hlasem.
import { FPS, makeFrame, compactFrame, Recognizer, selfCheck } from './recognizer.js';
import { load, save } from './store.js';

const MP = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21';
const HAND_MODEL = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';
const POSE_MODEL = 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task';
const TARGET = 5;           // doporučený počet ukázek na znak
const KEEP = 12;            // víc ukázek na znak neukládáme
const SUGGEST = ['Ahoj', 'Děkuji', 'Ano', 'Ne', 'Prosím', 'Pomoc', 'Nerozumím', 'Zopakuj to, prosím', 'Jak se máš?', 'Dobře', 'Na shledanou'];
const BONES = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];

const $ = (id) => document.getElementById(id);
const el = {
  video: $('video'), canvas: $('overlay'), screen: $('screen'), cover: $('cover'), start: $('start'), status: $('load-status'),
  flip: $('flip-cam'), stop: $('stop-cam'), fps: $('fps'), sub: $('sub-text'),
  guess: $('guess'), guessLabel: $('guess-label'), guessBar: $('guess-bar'),
  countdown: $('countdown'), cdBig: $('countdown-big'), cdSmall: $('countdown-small'), recDone: $('rec-done'),
  viewTalk: $('view-talk'), viewTeach: $('view-teach'), signCount: $('sign-count'), talkEmpty: $('talk-empty'),
  mic: $('mic'), micLive: $('mic-live'), typeForm: $('type-form'), typeInput: $('type-input'), replyBig: $('reply-big'),
  log: $('log'), logEmpty: $('log-empty'), clearLog: $('clear-log'),
  lang: $('lang'), speak: $('speak'), sens: $('sens'), sensOut: $('sens-out'),
  addForm: $('add-form'), addInput: $('add-input'), chips: $('chips'), teachMsg: $('teach-msg'), signList: $('sign-list'),
  check: $('check'), checkOut: $('check-out'), exportBtn: $('export'), importInput: $('import'),
  big: $('bigtext'), bigP: $('bigtext-p'), bigRot: $('bigtext-rot'), bigClose: $('bigtext-close'),
};
const ctx = el.canvas.getContext('2d');
const recog = new Recognizer();
const S = {
  vocab: { v: 1, signs: [] },
  settings: { lang: 'cs-CZ', speak: 'sentence', sens: 1 },
  facing: 'user', models: null, stream: null, running: false, wake: null,
  rec: null, sentence: [], fresh: false, lastSentence: '', log: [],
  lastDetect: 0, lastPush: 0, lastVideoTime: -1, pose: null, n: 0, fpsT: 0, fpsN: 0,
};

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const uid = () => (crypto.randomUUID ? crypto.randomUUID() : Date.now().toString(36) + Math.random().toString(36).slice(2));
const ukazky = (n) => (n === 1 ? 'ukázka' : n >= 2 && n <= 4 ? 'ukázky' : 'ukázek');
const status = (t) => { el.status.textContent = t; };
function msg(t, err = false) { el.teachMsg.textContent = t; el.teachMsg.classList.toggle('err', err); }

/* ---------- Rozpoznávání rukou (MediaPipe od Googlu, běží přímo v zařízení) ---------- */
async function loadModels() {
  const mp = await import(`${MP}/vision_bundle.mjs`);
  const files = await mp.FilesetResolver.forVisionTasks(`${MP}/wasm`);
  const make = async (delegate) => ({
    hand: await mp.HandLandmarker.createFromOptions(files, {
      baseOptions: { modelAssetPath: HAND_MODEL, delegate }, runningMode: 'VIDEO', numHands: 2,
      minHandDetectionConfidence: 0.5, minHandPresenceConfidence: 0.5, minTrackingConfidence: 0.5,
    }),
    pose: await mp.PoseLandmarker.createFromOptions(files, {
      baseOptions: { modelAssetPath: POSE_MODEL, delegate }, runningMode: 'VIDEO', numPoses: 1,
    }),
  });
  try { return await make('GPU'); } catch (e) { console.warn('GPU nejde, zkouším procesor', e); return await make('CPU'); }
}

/* ---------- Kamera ---------- */
function stopStream() { if (S.stream) S.stream.getTracks().forEach((t) => t.stop()); S.stream = null; }
async function startCamera() {
  stopStream();
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: false,
    video: { facingMode: { ideal: S.facing }, width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30, max: 30 } },
  });
  S.stream = stream;
  el.video.srcObject = stream;
  await el.video.play().catch(() => {});
  if (!el.video.videoWidth) await new Promise((r) => el.video.addEventListener('loadedmetadata', r, { once: true }));
  const track = stream.getVideoTracks()[0];
  const facing = (track && track.getSettings && track.getSettings().facingMode) || S.facing;
  el.screen.classList.toggle('mirror', facing === 'user');
  sizeScreen();
}
function sizeScreen() {
  const w = el.video.videoWidth, h = el.video.videoHeight;
  if (!w || !h) return;
  el.canvas.width = w; el.canvas.height = h;
  el.screen.style.aspectRatio = `${w} / ${h}`;
}
async function cameraCount() {
  try { return (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'videoinput').length; } catch { return 1; }
}
function camError(e) {
  const n = e && e.name;
  if (n === 'NotAllowedError' || n === 'SecurityError') return 'Prohlížeč nepovolil kameru. Povolte ji (ikona vedle adresy stránky) a klepněte znovu.';
  if (n === 'NotFoundError' || n === 'OverconstrainedError') return 'Nenašel jsem žádnou kameru.';
  if (n === 'NotReadableError') return 'Kameru právě používá jiná aplikace. Zavřete ji a zkuste to znovu.';
  return 'Kameru se nepodařilo zapnout (' + (n || e) + ').';
}

el.start.addEventListener('click', async () => {
  el.start.disabled = true;
  primeSpeech();
  if (!window.isSecureContext || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    status('Tady kamera nejde zapnout. Stránka musí běžet přes zabezpečené připojení (https) v Chrome nebo Safari.');
    el.start.disabled = false; return;
  }
  status('Zapínám kameru…');
  try { await startCamera(); } catch (e) { status(camError(e)); el.start.disabled = false; return; }
  if (!S.models) {
    status('Načítám rozpoznávání rukou… Poprvé to trvá déle (stahuje se asi 10 MB).');
    try { S.models = await loadModels(); } catch (e) {
      console.error(e);
      status('Nepodařilo se načíst rozpoznávání rukou. Zkontrolujte připojení k internetu a zkuste to znovu.');
      stopStream(); el.start.disabled = false; return;
    }
  }
  status('');
  el.cover.hidden = true; el.start.disabled = false; el.stop.disabled = false;
  el.flip.disabled = false; el.flip.hidden = (await cameraCount()) < 2;
  S.running = true; recog.reset(); renderSubtitle(); requestWake();
  requestAnimationFrame(loop);
});

el.flip.addEventListener('click', async () => {
  S.facing = S.facing === 'user' ? 'environment' : 'user';
  el.flip.disabled = true;
  try { await startCamera(); recog.reset(); } catch (e) { status(camError(e)); }
  el.flip.disabled = false;
});
el.stop.addEventListener('click', stopCam);
function stopCam() {
  if (S.rec) cancelRec();
  S.running = false; stopStream(); endSentence();
  el.cover.hidden = false; el.stop.disabled = true; el.flip.disabled = true; el.guess.hidden = true; el.fps.textContent = '';
  ctx.clearRect(0, 0, el.canvas.width, el.canvas.height);
  releaseWake(); renderSubtitle();
}

function loop() {
  if (!S.running) return;
  requestAnimationFrame(loop);
  const v = el.video;
  if (v.readyState < 2 || !v.videoWidth) return;
  const now = performance.now();
  if (now - S.lastDetect < 40 || v.currentTime === S.lastVideoTime) return;
  S.lastDetect = now; S.lastVideoTime = v.currentTime;
  if (el.canvas.width !== v.videoWidth || el.canvas.height !== v.videoHeight) sizeScreen();
  let hr;
  try { hr = S.models.hand.detectForVideo(v, now); } catch (e) { console.error(e); return; }
  if (S.n++ % 2 === 0) {
    try { const pr = S.models.pose.detectForVideo(v, now); S.pose = (pr.landmarks && pr.landmarks[0]) || null; } catch { S.pose = null; }
  }
  const f = makeFrame(hr, S.pose, v.videoWidth / v.videoHeight);
  draw(hr, f.rest);
  S.fpsN++;
  if (now - S.fpsT > 1000) { el.fps.textContent = `${S.fpsN} snímků/s`; S.fpsN = 0; S.fpsT = now; }
  if (now - S.lastPush >= 1000 / FPS - 8) { S.lastPush = now; onFrame(f); }
}

function draw(hr, rest) {
  const W = el.canvas.width, H = el.canvas.height;
  ctx.clearRect(0, 0, W, H);
  const lw = Math.max(2, W / 220);
  ((hr && hr.landmarks) || []).forEach((lm, i) => {
    const resting = rest.includes(i);
    ctx.strokeStyle = resting ? 'rgba(255,255,255,.3)' : '#ff6a45';
    ctx.fillStyle = resting ? 'rgba(255,255,255,.3)' : '#ffffff';
    ctx.lineWidth = lw; ctx.lineCap = 'round';
    ctx.beginPath();
    for (const [a, b] of BONES) { ctx.moveTo(lm[a].x * W, lm[a].y * H); ctx.lineTo(lm[b].x * W, lm[b].y * H); }
    ctx.stroke();
    for (const p of lm) { ctx.beginPath(); ctx.arc(p.x * W, p.y * H, lw * 0.9, 0, Math.PI * 2); ctx.fill(); }
  });
}

function onFrame(f) {
  if (S.rec) { recordFrame(f); return; }
  if (!recog.ready) { el.guess.hidden = true; return; }
  for (const ev of recog.push(f)) { if (ev.type === 'word') addWord(ev.label); else endSentence(); }
  const g = recog.guess;
  el.guess.hidden = !g || !f.hands.length;
  if (g) { el.guessLabel.textContent = g.label; el.guessBar.style.width = Math.round(g.conf * 100) + '%'; }
}

/* ---------- Titulky ---------- */
function addWord(w) {
  S.sentence.push(w); S.fresh = true; renderSubtitle();
  if (S.settings.speak === 'word') speak(w);
}
function endSentence() {
  if (!S.sentence.length) return;
  let text = S.sentence.join(' ');
  text = text.charAt(0).toUpperCase() + text.slice(1);
  S.sentence = []; S.lastSentence = text;
  addLog('sign', text);
  if (S.settings.speak === 'sentence') speak(text);
  renderSubtitle();
}
function span(cls, text) { const s = document.createElement('span'); s.className = cls; s.textContent = text; return s; }
function renderSubtitle() {
  const p = el.sub;
  p.textContent = '';
  if (S.sentence.length) {
    S.sentence.forEach((w, i) => p.append(span('word' + (S.fresh && i === S.sentence.length - 1 ? ' new' : ''), w), ' '));
    S.fresh = false;
  } else if (S.lastSentence) p.append(span('old', S.lastSentence));
  else if (S.running && recog.ready) p.append(span('wait', 'Čekám na znaky…'));
}

/* ---------- Předčítání nahlas ---------- */
function pickVoice(lang) {
  if (!('speechSynthesis' in window)) return null;
  const vs = speechSynthesis.getVoices(), l = lang.toLowerCase();
  return vs.find((v) => v.lang.replace('_', '-').toLowerCase() === l) || vs.find((v) => v.lang.toLowerCase().startsWith(l.slice(0, 2))) || null;
}
function speak(text) {
  if (!('speechSynthesis' in window) || !text) return;
  try {
    const u = new SpeechSynthesisUtterance(text);
    u.lang = S.settings.lang;
    const v = pickVoice(S.settings.lang);
    if (v) u.voice = v;
    speechSynthesis.speak(u);
  } catch {}
}
function primeSpeech() {
  try { if ('speechSynthesis' in window) { const u = new SpeechSynthesisUtterance(' '); u.volume = 0; speechSynthesis.speak(u); } } catch {}
}

/* ---------- Odpověď slyšícího: mikrofon nebo psaní ---------- */
const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
let sr = null, srOn = false;
function micUi() { el.mic.setAttribute('aria-pressed', String(srOn)); el.mic.textContent = srOn ? 'Přestat poslouchat' : 'Mluvit'; }
function startMic() {
  if (!SR) { el.micLive.textContent = 'Tento prohlížeč neumí převádět řeč na text. Zkuste Chrome nebo Safari – nebo odpověď napište.'; return; }
  try { speechSynthesis.cancel(); } catch {}
  sr = new SR();
  sr.lang = S.settings.lang; sr.continuous = true; sr.interimResults = true;
  sr.onresult = (e) => {
    if ('speechSynthesis' in window && speechSynthesis.speaking) return; // neposlouchat vlastní předčítání
    let interim = '';
    for (let i = e.resultIndex; i < e.results.length; i++) {
      const r = e.results[i], t = r[0].transcript.trim();
      if (r.isFinal) { if (t) reply(t); } else interim += t + ' ';
    }
    el.micLive.textContent = interim.trim() || (srOn ? 'Poslouchám…' : '');
  };
  sr.onerror = (e) => {
    if (e.error === 'not-allowed' || e.error === 'service-not-allowed') { srOn = false; micUi(); el.micLive.textContent = 'Prohlížeč nepovolil mikrofon. Povolte ho u stránky, nebo odpověď napište.'; }
    else if (e.error !== 'no-speech' && e.error !== 'aborted') el.micLive.textContent = 'Mikrofon hlásí chybu: ' + e.error;
  };
  sr.onend = () => { if (srOn) { try { sr.start(); } catch { srOn = false; micUi(); } } else micUi(); };
  try { sr.start(); srOn = true; micUi(); el.micLive.textContent = 'Poslouchám…'; } catch { el.micLive.textContent = 'Mikrofon se nepodařilo zapnout.'; }
}
function stopMic() { srOn = false; try { if (sr) sr.stop(); } catch {} micUi(); el.micLive.textContent = ''; }
el.mic.addEventListener('click', () => (srOn ? stopMic() : startMic()));
el.typeForm.addEventListener('submit', (e) => {
  e.preventDefault();
  const t = el.typeInput.value.trim();
  if (!t) return;
  reply(t); el.typeInput.value = '';
});
function reply(text) { addLog('speech', text); el.replyBig.textContent = text; el.replyBig.hidden = false; }
el.replyBig.addEventListener('click', () => showBig(el.replyBig.textContent));

/* ---------- Záznam rozhovoru ---------- */
function addLog(who, text) { S.log.unshift({ who, text, at: new Date() }); if (S.log.length > 200) S.log.pop(); renderLog(); }
function renderLog() {
  el.log.innerHTML = S.log.map((e, i) => `<li class="${e.who}" data-i="${i}" tabindex="0" role="button">
    <span class="who">${e.who === 'sign' ? 'Znaky' : 'Odpověď'}</span><span class="txt">${esc(e.text)}</span>
    <time>${e.at.toLocaleTimeString('cs-CZ', { hour: '2-digit', minute: '2-digit' })}</time></li>`).join('');
  el.logEmpty.hidden = S.log.length > 0;
  el.clearLog.hidden = !S.log.length;
}
function openLogItem(e) { const li = e.target.closest('li[data-i]'); if (li) showBig(S.log[+li.dataset.i].text); }
el.log.addEventListener('click', openLogItem);
el.log.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); openLogItem(e); } });
el.clearLog.addEventListener('click', () => { S.log = []; S.lastSentence = ''; el.replyBig.hidden = true; renderLog(); renderSubtitle(); });

/* ---------- Velké písmo ---------- */
let bigReturn = null;
function showBig(text) { bigReturn = document.activeElement; el.bigP.textContent = text; el.big.classList.remove('rot'); el.big.hidden = false; el.bigClose.focus(); }
function closeBig() { el.big.hidden = true; if (bigReturn && bigReturn.focus) bigReturn.focus(); }
el.bigClose.addEventListener('click', closeBig);
el.bigRot.addEventListener('click', () => el.big.classList.toggle('rot'));
document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && !el.big.hidden) closeBig(); });

/* ---------- Záložky ---------- */
function showView(v) {
  document.querySelectorAll('[role=tab]').forEach((b) => b.setAttribute('aria-selected', String(b.dataset.view === v)));
  el.viewTalk.hidden = v !== 'talk'; el.viewTeach.hidden = v !== 'teach';
}
document.querySelectorAll('[role=tab]').forEach((b) => b.addEventListener('click', () => showView(b.dataset.view)));
document.addEventListener('click', (e) => { const g = e.target.closest('[data-goto]'); if (g) showView(g.dataset.goto); });

/* ---------- Učení znaků ---------- */
function renderSigns() {
  const signs = S.vocab.signs;
  el.signCount.textContent = signs.length;
  el.talkEmpty.hidden = signs.some((s) => s.examples.length);
  el.signList.innerHTML = signs.map((s) => {
    const n = s.examples.length;
    const dots = Array.from({ length: Math.max(TARGET, Math.min(n, 8)) }, (_, i) => `<i class="${i < n ? 'on' : ''}"></i>`).join('');
    const info = n < TARGET ? `${n} z ${TARGET} ukázek` : `${n} ${ukazky(n)} – připraveno`;
    return `<li class="sign${S.rec && S.rec.sign === s ? ' busy' : ''}" data-id="${esc(s.id)}">
      <div class="sign-name">${esc(s.label)}</div>
      <div class="dots">${dots}<span>${info}</span></div>
      <button class="primary rec" data-act="rec"${S.rec ? ' disabled' : ''}>${n ? 'Nahrát další' : 'Nahrát ukázku'}</button>
      <div class="acts">${n ? '<button class="link" data-act="undo">Smazat poslední ukázku</button>' : ''}<button class="link danger" data-act="del">Smazat znak</button></div>
    </li>`;
  }).join('');
  const have = new Set(signs.map((s) => s.label.toLowerCase()));
  const sug = SUGGEST.filter((w) => !have.has(w.toLowerCase()));
  el.chips.innerHTML = sug.map((w) => `<button type="button" data-chip="${esc(w)}">+ ${esc(w)}</button>`).join('');
  el.chips.hidden = signs.length >= 8 || !sug.length;
}

async function vocabChanged() {
  recog.setVocab(S.vocab.signs);
  renderSigns(); renderSubtitle();
  if (!(await save('vocab', S.vocab))) msg('Slovník se nepodařilo uložit – prohlížeč nemá místo nebo je v anonymním režimu.', true);
}

function addSign(label) {
  label = label.trim().replace(/\s+/g, ' ').slice(0, 60);
  if (!label) return null;
  let s = S.vocab.signs.find((x) => x.label.toLowerCase() === label.toLowerCase());
  if (!s) { s = { id: uid(), label, examples: [] }; S.vocab.signs.unshift(s); vocabChanged(); }
  return s;
}
el.addForm.addEventListener('submit', (e) => {
  e.preventDefault();
  const s = addSign(el.addInput.value);
  if (!s) { el.addInput.focus(); return; }
  el.addInput.value = '';
  startTeaching(s);
});
el.chips.addEventListener('click', (e) => { const b = e.target.closest('[data-chip]'); if (b) startTeaching(addSign(b.dataset.chip)); });
function startTeaching(s) {
  if (!S.running) { msg(`Znak „${s.label}“ je přidaný. Teď nahoře zapněte kameru a klepněte u znaku na Nahrát ukázku.`); return; }
  recordExample(s);
}

el.signList.addEventListener('click', (e) => {
  const b = e.target.closest('button[data-act]');
  if (!b) return;
  const s = S.vocab.signs.find((x) => x.id === b.closest('li').dataset.id);
  if (!s) return;
  if (b.dataset.act === 'rec') recordExample(s);
  else if (b.dataset.act === 'undo') { s.examples.pop(); vocabChanged(); msg(`Poslední ukázka znaku „${s.label}“ je smazaná.`); }
  else if (b.dataset.act === 'del' && confirm(`Smazat znak „${s.label}“ i se všemi ukázkami?`)) {
    S.vocab.signs = S.vocab.signs.filter((x) => x !== s); vocabChanged(); msg(`Znak „${s.label}“ je smazaný.`);
  }
});

// Nahraje jednu ukázku: odpočet 3-2-1, pak nahrává, dokud člověk nedá ruce dolů (nejvýš 5 s).
async function recordExample(s) {
  if (S.rec) return;
  if (!S.running) { msg('Nejdřív nahoře zapněte kameru.', true); el.start.focus(); return; }
  const r = { sign: s, frames: [], phase: 'count', active: 0, quiet: 0, t0: 0, done: null };
  S.rec = r;
  recog.reset(); S.sentence = []; renderSubtitle(); renderSigns();
  el.countdown.classList.remove('live'); el.countdown.hidden = false; el.recDone.textContent = 'Zrušit';
  el.cdSmall.textContent = `Připravte se ukázat znak: ${s.label}`;
  for (const n of [3, 2, 1]) { if (S.rec !== r) return; el.cdBig.textContent = n; await sleep(750); }
  if (S.rec !== r) return;
  el.countdown.classList.add('live'); el.recDone.textContent = 'Hotovo';
  el.cdBig.textContent = 'Nahrávám'; el.cdSmall.textContent = 'Ukažte znak';
  r.phase = 'rec'; r.t0 = performance.now();
  const frames = await new Promise((res) => { r.done = res; });
  if (!frames) return;
  const clean = frames.filter((f) => f.hands.length).map(compactFrame);
  if (clean.length < 4) {
    msg('Ruce nebyly v kameře dost dlouho vidět. Zkuste to znovu – celé ruce v záběru a znak trochu pomaleji.', true);
    return;
  }
  s.examples.push({ frames: clean, at: Date.now() });
  if (s.examples.length > KEEP) s.examples.shift();
  await vocabChanged();
  const n = s.examples.length;
  if (n < TARGET) {
    msg(`Uloženo ${n} z ${TARGET}. Za chvilku nahrajeme další ukázku „${s.label}“.`);
    await sleep(900);
    if (S.running && !S.rec) recordExample(s);
  } else {
    msg(`Znak „${s.label}“ je připravený (${n} ${ukazky(n)}). Vyzkoušejte ho – stačí ho ukázat do kamery.`);
  }
}
function recordFrame(f) {
  const r = S.rec;
  if (!r || r.phase !== 'rec') return;
  r.frames.push(f);
  if (f.hands.length) { r.active++; r.quiet = 0; } else if (r.active) r.quiet++;
  const t = performance.now() - r.t0;
  el.cdSmall.textContent = f.hands.length ? 'Nahrávám… pak dejte ruce dolů' : r.active ? 'Ukládám…' : 'Ukažte znak';
  if ((r.active >= 4 && r.quiet >= 4) || t > 5000 || (!r.active && t > 4000)) endRec();
}
function endRec() {
  const r = S.rec;
  if (!r) return;
  S.rec = null; el.countdown.hidden = true; renderSigns();
  if (r.done) r.done(r.frames);
}
function cancelRec() {
  const r = S.rec;
  if (!r) return;
  S.rec = null; el.countdown.hidden = true; renderSigns();
  if (r.done) r.done(null);
}
el.recDone.addEventListener('click', () => {
  if (!S.rec) return;
  if (S.rec.phase === 'count') { cancelRec(); msg('Nahrávání je zrušené.'); } else endRec();
});

/* ---------- Kontrola, uložení a načtení slovníku ---------- */
el.check.addEventListener('click', async () => {
  const ready = S.vocab.signs.filter((s) => s.examples.length);
  if (ready.length < 2) { el.checkOut.textContent = 'Kontrola má smysl aspoň se dvěma znaky, které mají nahrané ukázky.'; return; }
  el.check.disabled = true; el.checkOut.textContent = 'Kontroluji…';
  await sleep(30);
  const r = await selfCheck(S.vocab.signs);
  const pct = r.total ? Math.round((100 * r.correct) / r.total) : 0;
  let t = `Správně poznáno ${r.correct} z ${r.total} ukázek (${pct} %).`;
  t += r.confusions.length
    ? ' Plete si: ' + r.confusions.slice(0, 3).map((c) => `„${c.a}“ a „${c.b}“`).join(', ') + '. Nahrajte jim pár dalších ukázek, nebo je ukazujte výrazněji.'
    : ' Žádné znaky si neplete.';
  el.checkOut.textContent = t; el.check.disabled = false;
});

el.exportBtn.addEventListener('click', () => {
  const data = JSON.stringify({ app: 'znakovy-prekladac', v: 1, signs: S.vocab.signs });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([data], { type: 'application/json' }));
  a.download = `znakovy-slovnik-${new Date().toISOString().slice(0, 10)}.json`;
  document.body.append(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 3000);
  msg('Slovník je uložený do souboru. Můžete ho poslat dalším lidem – načtou si ho tlačítkem Načíst slovník.');
});

function sanitize(d) {
  const num = (x) => typeof x === 'number' && isFinite(x);
  const out = [];
  for (const s of d && Array.isArray(d.signs) ? d.signs : []) {
    if (!s || typeof s.label !== 'string' || !s.label.trim()) continue;
    const examples = [];
    for (const e of Array.isArray(s.examples) ? s.examples.slice(-KEEP) : []) {
      const frames = [];
      for (const f of Array.isArray(e && e.frames) ? e.frames.slice(0, 80) : []) {
        const hands = (Array.isArray(f && f.hands) ? f.hands : [])
          .filter((h) => h && Array.isArray(h.s) && h.s.length === 63 && h.s.every(num) && Array.isArray(h.l) && h.l.length === 2 && h.l.every(num))
          .slice(0, 2).map((h) => ({ side: h.side === 'L' ? 'L' : 'R', s: h.s, l: h.l }));
        if (hands.length) frames.push({ hands });
      }
      if (frames.length >= 3) examples.push({ frames, at: num(e.at) ? e.at : Date.now() });
    }
    out.push({ label: s.label.trim().slice(0, 60), examples });
  }
  return out;
}
el.importInput.addEventListener('change', async () => {
  const file = el.importInput.files[0];
  el.importInput.value = '';
  if (!file) return;
  try {
    const signs = sanitize(JSON.parse(await file.text()));
    if (!signs.length) throw new Error('prázdné');
    let added = 0, merged = 0;
    for (const s of signs) {
      const have = S.vocab.signs.find((x) => x.label.toLowerCase() === s.label.toLowerCase());
      if (have) { have.examples = [...have.examples, ...s.examples].slice(-KEEP); merged++; }
      else { S.vocab.signs.push({ id: uid(), label: s.label, examples: s.examples }); added++; }
    }
    await vocabChanged();
    msg(`Načteno. Nových znaků: ${added}, doplněných: ${merged}.`);
  } catch { msg('Tenhle soubor neumím načíst. Vyberte soubor, který uložila tato aplikace.', true); }
});

/* ---------- Nastavení ---------- */
function saveSettings() { try { localStorage.setItem('zp-settings', JSON.stringify(S.settings)); } catch {} }
function sensText() { el.sensOut.textContent = `${Math.round(S.settings.sens * 100)} %`; }
el.lang.addEventListener('change', () => { S.settings.lang = el.lang.value; saveSettings(); if (srOn) { stopMic(); startMic(); } });
el.speak.addEventListener('change', () => { S.settings.speak = el.speak.value; saveSettings(); });
el.sens.addEventListener('input', () => { S.settings.sens = +el.sens.value; recog.sens = S.settings.sens; sensText(); saveSettings(); });

/* ---------- Udržet displej rozsvícený, dokud běží kamera ---------- */
async function requestWake() { try { if ('wakeLock' in navigator) S.wake = await navigator.wakeLock.request('screen'); } catch {} }
function releaseWake() { try { if (S.wake) S.wake.release(); } catch {} S.wake = null; }
document.addEventListener('visibilitychange', () => { if (document.visibilityState === 'visible' && S.running) requestWake(); });

/* ---------- Start ---------- */
(async () => {
  let saved = null;
  try { saved = localStorage.getItem('zp-settings'); Object.assign(S.settings, JSON.parse(saved || '{}')); } catch {}
  if (!saved) {
    const nav = (navigator.language || '').toLowerCase();
    const opt = [...el.lang.options].find((o) => o.value.toLowerCase() === nav || o.value.slice(0, 2).toLowerCase() === nav.slice(0, 2));
    if (opt) S.settings.lang = opt.value;
  }
  el.lang.value = S.settings.lang; el.speak.value = S.settings.speak; el.sens.value = S.settings.sens;
  recog.sens = S.settings.sens; sensText();
  const v = await load('vocab');
  if (v && Array.isArray(v.signs)) S.vocab = v;
  recog.setVocab(S.vocab.signs);
  renderSigns(); renderLog(); renderSubtitle(); micUi();
})();
