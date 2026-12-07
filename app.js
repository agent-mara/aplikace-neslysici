// Znakový překladač – obrazovka, kamera, učení znaků, titulky a odpověď hlasem.
import { FPS, makeFrame, compactFrame, Recognizer, selfCheck, keepConsistent } from './recognizer.js';
import { load, save } from './store.js';
import { SIGN_LANGS, WANTED, signLangFor, signKey, validGroup, fetchShared, contribute, sendFeedback, deleteMine } from './shared.js';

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
  signLang: $('sign-lang'), useShared: $('use-shared'), sharedRefresh: $('shared-refresh'), sharedStatus: $('shared-status'),
  sharedList: $('shared-list'), wantedBox: $('wanted-box'), wanted: $('wanted'), shareAll: $('share-all'), deleteMine: $('delete-mine'),
  consent: $('consent'), consentYes: $('consent-yes'), consentNo: $('consent-no'),
  sharedIntro: $('shared-intro'), baseBox: $('base-box'), baseStart: $('base-start'), baseInfo: $('base-info'),
  recSkip: $('rec-skip'), talkMsg: $('talk-msg'),
  banner: $('test-banner'), feedbackOpen: $('feedback-open'), feedbackOpen2: $('feedback-open2'), leaveGroup: $('leave-group'),
  feedback: $('feedback'), feedbackForm: $('feedback-form'), feedbackText: $('feedback-text'), feedbackNo: $('feedback-no'), feedbackOut: $('feedback-out'),
  fix: $('fix'), fixWords: $('fix-words'), fixStep2: $('fix-step2'), fixWrong: $('fix-wrong'), fixChoices: $('fix-choices'),
  fixForm: $('fix-form'), fixInput: $('fix-input'), fixNone: $('fix-none'), fixClose: $('fix-close'),
  big: $('bigtext'), bigP: $('bigtext-p'), bigRot: $('bigtext-rot'), bigClose: $('bigtext-close'),
};
const ctx = el.canvas.getContext('2d');
const recog = new Recognizer();
const S = {
  vocab: { v: 1, signs: [] },
  settings: { lang: 'cs-CZ', speak: 'sentence', sens: 1, signLang: '', useShared: true, shareOk: false, group: '' },
  shared: { lang: '', group: '', at: 0, min: 3, signs: [], overview: [] },   // stažený společný slovník
  session: null,                                    // průvodce nahráním základních slov
  stats: { words: 0, fixes: 0, sentAt: 0 },         // jen čísla pro testovací skupinu, žádný obsah rozhovorů
  facing: 'user', models: null, stream: null, running: false, wake: null,
  rec: null, sentence: [], fresh: false, lastSentence: '', log: [],
  lastDetect: 0, lastPush: 0, lastVideoTime: -1, pose: null, n: 0, fpsT: 0, fpsN: 0,
};

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const uid = () => (crypto.randomUUID ? crypto.randomUUID() : Date.now().toString(36) + Math.random().toString(36).slice(2));
const ukazky = (n) => (n === 1 ? 'ukázka' : n >= 2 && n <= 4 ? 'ukázky' : 'ukázek');
const ukazek2 = (n) => (n === 1 ? 'ukázku' : n >= 2 && n <= 4 ? 'ukázky' : 'ukázek');
const znaku = (n) => (n === 1 ? 'znak' : n >= 2 && n <= 4 ? 'znaky' : 'znaků');
const cap = (t) => t.charAt(0).toUpperCase() + t.slice(1);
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
  if (S.session) endSession();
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
  for (const ev of recog.push(f)) { if (ev.type === 'word') addWord(ev); else endSentence(); }
  const g = recog.guess;
  el.guess.hidden = !g || !f.hands.length;
  if (g) { el.guessLabel.textContent = g.label; el.guessBar.style.width = Math.round(g.conf * 100) + '%'; }
}

/* ---------- Titulky ---------- */
function addWord(ev) {
  S.sentence.push({ label: ev.label, frames: ev.frames || [] }); S.fresh = true; renderSubtitle();
  S.stats.words++; saveStats();
  if (S.settings.speak === 'word') speak(ev.label);
}
const sentenceText = (words) => cap(words.map((w) => w.label).join(' '));
function endSentence() {
  if (!S.sentence.length) return;
  const words = S.sentence, text = sentenceText(words);
  S.sentence = []; S.lastSentence = text;
  addLog('sign', text, words);
  if (S.settings.speak === 'sentence') speak(text);
  renderSubtitle();
}
function span(cls, text) { const s = document.createElement('span'); s.className = cls; s.textContent = text; return s; }
function renderSubtitle() {
  const p = el.sub;
  p.textContent = '';
  if (S.sentence.length) {
    S.sentence.forEach((w, i) => p.append(span('word' + (S.fresh && i === S.sentence.length - 1 ? ' new' : ''), w.label), ' '));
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
function addLog(who, text, words = null) { S.log.unshift({ who, text, words, at: new Date() }); if (S.log.length > 200) S.log.pop(); renderLog(); }
function renderLog() {
  el.log.innerHTML = S.log.map((e, i) => `<li class="${e.who}" data-i="${i}" tabindex="0" role="button">
    <span class="who">${e.who === 'sign' ? 'Znaky' : 'Odpověď'}</span><span class="txt">${esc(e.text)}</span>
    <time>${e.at.toLocaleTimeString('cs-CZ', { hour: '2-digit', minute: '2-digit' })}</time>
    ${e.words && e.words.length ? '<button class="link fix-btn" data-fix>Špatně? Opravit</button>' : ''}</li>`).join('');
  el.logEmpty.hidden = S.log.length > 0;
  el.clearLog.hidden = !S.log.length;
}
function openLogItem(e) {
  const li = e.target.closest('li[data-i]');
  if (!li) return;
  if (e.target.closest('[data-fix]')) openFix(S.log[+li.dataset.i]);
  else showBig(S.log[+li.dataset.i].text);
}
el.log.addEventListener('click', openLogItem);
el.log.addEventListener('keydown', (e) => { if ((e.key === 'Enter' || e.key === ' ') && !e.target.closest('[data-fix]')) { e.preventDefault(); openLogItem(e); } });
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
  const known = activeSigns().filter((s) => s.examples.length);
  el.signCount.textContent = known.length;
  el.talkEmpty.hidden = known.length > 0;
  el.signList.innerHTML = signs.map((s) => {
    const n = s.examples.length;
    const dots = Array.from({ length: Math.max(TARGET, Math.min(n, 8)) }, (_, i) => `<i class="${i < n ? 'on' : ''}"></i>`).join('');
    const info = n < TARGET ? `${n} z ${TARGET} ukázek` : `${n} ${ukazky(n)} – připraveno`;
    return `<li class="sign${S.rec && S.rec.sign === s ? ' busy' : ''}" data-id="${esc(s.id)}">
      <div class="sign-name">${esc(s.label)}</div>
      <div class="dots">${dots}<span>${info}</span></div>
      <button class="primary rec" data-act="rec"${S.rec ? ' disabled' : ''}>${n ? 'Nahrát další' : 'Nahrát ukázku'}</button>
      <div class="acts">${shareHtml(s)}${n ? '<button class="link" data-act="undo">Smazat poslední ukázku</button>' : ''}<button class="link danger" data-act="del">Smazat znak</button></div>
    </li>`;
  }).join('');
  const have = new Set(signs.map((s) => s.label.toLowerCase()));
  const sug = SUGGEST.filter((w) => !have.has(w.toLowerCase()));
  el.chips.innerHTML = sug.map((w) => `<button type="button" data-chip="${esc(w)}">+ ${esc(w)}</button>`).join('');
  el.chips.hidden = signs.length >= 8 || !sug.length;
  renderShared();
}

async function vocabChanged() {
  recog.setVocab(activeSigns());
  renderSigns(); renderSubtitle();
  if (!(await save('vocab', S.vocab))) msg('Slovník se nepodařilo uložit – prohlížeč nemá místo nebo je v anonymním režimu.', true);
}

function addSign(label) {
  label = label.trim().replace(/\s+/g, ' ').slice(0, 60);
  if (!label) return null;
  let s = S.vocab.signs.find((x) => signKey(x.label) === signKey(label));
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
  else if (b.dataset.act === 'share') shareSigns([s]);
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
  const ses = S.session, own = s.examples.filter((e) => !e.foreign).length;
  el.countdown.classList.remove('live'); el.countdown.hidden = false;
  el.recDone.textContent = ses ? 'Ukončit' : 'Zrušit';
  el.recSkip.hidden = !ses;
  el.cdSmall.textContent = (ses ? `Slovo ${ses.i + 1} z ${ses.words.length}, ukázka ${Math.min(own + 1, TARGET)} z ${TARGET}. ` : '')
    + `Připravte se ukázat znak: ${s.label}`;
  // Před první ukázkou znaku delší odpočet, před dalšími kratší.
  for (const n of own ? [2, 1] : [3, 2, 1]) { if (S.rec !== r) return; el.cdBig.textContent = n; await sleep(own ? 600 : 750); }
  if (S.rec !== r) return;
  el.countdown.classList.add('live'); el.recDone.textContent = 'Hotovo';
  el.cdBig.textContent = 'Nahrávám'; el.cdSmall.textContent = `Ukažte znak: ${s.label}`;
  r.phase = 'rec'; r.t0 = performance.now();
  const frames = await new Promise((res) => { r.done = res; });
  if (!frames) return;
  const clean = frames.filter((f) => f.hands.length).map(compactFrame);
  if (clean.length < 4) {
    msg('Ruce nebyly v kameře dost dlouho vidět. Zkuste to znovu – celé ruce v záběru a znak trochu pomaleji.', true);
    if (S.session) { await sleep(1500); if (S.session && S.running && !S.rec) recordExample(s); }
    return;
  }
  s.examples.push({ frames: clean, at: Date.now() });
  if (s.examples.length > KEEP) s.examples.shift();
  await vocabChanged();
  const n = s.examples.filter((e) => !e.foreign).length;
  if (n < TARGET) {
    msg(`Uloženo ${n} z ${TARGET}. Za chvilku nahrajeme další ukázku „${s.label}“.`);
    await sleep(900);
    if (S.running && !S.rec) recordExample(s);
  } else if (S.session) {
    msg(`„${s.label}“ je hotové.`);
    shareSigns([s], true);
    S.session.i++; S.session.done++;
    await sleep(1200);
    nextSessionWord();
  } else {
    msg(`Znak „${s.label}“ je připravený (${n} ${ukazky(n)}). Vyzkoušejte ho – stačí ho ukázat do kamery.`
      + (sendable(s).length ? ' Pokud chcete, pošlete ho i do společného slovníku (tlačítko u znaku).' : ''));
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
  if (S.rec.phase !== 'count') endRec();
  else if (S.session) endSession();
  else { cancelRec(); msg('Nahrávání je zrušené.'); }
});
el.recSkip.addEventListener('click', () => {
  if (!S.session) return;
  cancelRec();
  S.session.i++; S.session.skipped++;
  nextSessionWord();
});

/* ---------- Průvodce: nahrát základní slova jedno po druhém ---------- */
function baseWords() {
  const done = new Set(S.shared.lang === S.settings.signLang ? S.shared.signs.map((x) => x.key) : []);
  return (WANTED[S.settings.signLang] || []).filter((w) => {
    const own = S.vocab.signs.find((x) => signKey(x.label) === signKey(w));
    return !done.has(signKey(w)) && !(own && own.examples.filter((e) => !e.foreign).length >= TARGET);
  });
}
async function startSession() {
  const words = baseWords();
  if (!words.length) { msg('Základní slova už jsou nahraná. Děkujeme!'); return; }
  if (!S.running) { msg('Nejdřív nahoře zapněte kameru. Postavte se tak, aby byla vidět celá horní polovina těla.', true); el.start.focus(); window.scrollTo({ top: 0, behavior: 'smooth' }); return; }
  if (!(await askConsent())) { msg('Bez souhlasu s posíláním průvodce nespustím – nahrané znaky by se nedostaly k ostatním.'); return; }
  S.session = { words, i: 0, done: 0, skipped: 0 };
  renderShared();
  nextSessionWord();
}
function nextSessionWord() {
  const ses = S.session;
  if (!ses) return;
  if (!S.running) { endSession(); return; }
  if (ses.i >= ses.words.length) { endSession(true); return; }
  recordExample(addSign(ses.words[ses.i]));
}
function endSession(finished = false) {
  const ses = S.session;
  if (!ses) return;
  S.session = null;
  if (S.rec) cancelRec();
  el.recSkip.hidden = true;
  // Slova, ke kterým se nic nenahrálo, ze seznamu zase zmizí.
  const keys = new Set(ses.words.map(signKey));
  S.vocab.signs = S.vocab.signs.filter((x) => x.examples.length || !keys.has(signKey(x.label)));
  vocabChanged();
  msg(finished
    ? `Hotovo! Nahráno ${ses.done} ${ses.done === 1 ? 'slovo' : ses.done <= 4 ? 'slova' : 'slov'}${ses.skipped ? `, přeskočeno ${ses.skipped}` : ''}. Teď je aplikace pozná i u ostatních.`
    : `Průvodce je zastavený. Nahráno ${ses.done} z ${ses.words.length} slov – příště můžete pokračovat, kde jste skončili.`);
  shareSigns(S.vocab.signs, true);
  renderShared();
}
el.baseStart.addEventListener('click', startSession);

/* ---------- Kontrola, uložení a načtení slovníku ---------- */
el.check.addEventListener('click', async () => {
  const ready = activeSigns().filter((s) => s.examples.length);
  if (ready.length < 2) { el.checkOut.textContent = 'Kontrola má smysl aspoň se dvěma znaky, které mají nahrané ukázky.'; return; }
  el.check.disabled = true; el.checkOut.textContent = 'Kontroluji…';
  await sleep(30);
  const r = await selfCheck(ready);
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

const num = (x) => typeof x === 'number' && isFinite(x);
// Zkontroluje jednu ukázku z cizího zdroje (soubor, společný slovník). Vrací okamžiky, nebo null.
function cleanFrames(list) {
  const frames = [];
  for (const f of Array.isArray(list) ? list.slice(0, 80) : []) {
    const hands = (Array.isArray(f && f.hands) ? f.hands : [])
      .filter((h) => h && Array.isArray(h.s) && h.s.length === 63 && h.s.every(num) && Array.isArray(h.l) && h.l.length === 2 && h.l.every(num))
      .slice(0, 2).map((h) => ({ side: h.side === 'L' ? 'L' : 'R', s: h.s, l: h.l }));
    if (hands.length) frames.push({ hands });
  }
  return frames.length >= 3 ? frames : null;
}
function sanitize(d) {
  const out = [];
  for (const s of d && Array.isArray(d.signs) ? d.signs : []) {
    if (!s || typeof s.label !== 'string' || !s.label.trim()) continue;
    const examples = [];
    for (const e of Array.isArray(s.examples) ? s.examples.slice(-KEEP) : []) {
      const frames = cleanFrames(e && e.frames);
      // Ukázky ze souboru natočil někdo jiný – do společného slovníku je proto neposíláme.
      if (frames) examples.push({ frames, at: num(e.at) ? e.at : Date.now(), foreign: true });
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
      const have = S.vocab.signs.find((x) => signKey(x.label) === signKey(s.label));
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

/* ---------- Společný slovník: posílání a stahování znaků od ostatních ---------- */
// Znaky, které aplikace právě zná: vlastní + stažené od ostatních. U stejného slova se ukázky spojí
// (vlastní jsou na konci, takže mají přednost).
// Otisk ukázky – pozná, že stažená ukázka je naše vlastní, kterou jsme poslali (aby se nepočítala dvakrát).
function fp(e) {
  if (!e.fp) {
    let t = 0;
    for (const f of e.frames) for (const h of f.hands) t += h.s[3] + h.s[30] + h.s[60] + h.l[0] + h.l[1];
    e.fp = e.frames.length + ':' + t.toFixed(2);
  }
  return e.fp;
}
const sharedFresh = () => S.shared.lang === S.settings.signLang && (S.shared.group || '') === (groupOrNull() || '');
function activeSigns() {
  const own = S.vocab.signs, sh = S.shared;
  if (!S.settings.useShared || !sharedFresh() || !sh.signs.length) return own;
  const out = own.map((s) => ({ ...s }));
  const at = new Map(out.map((s, i) => [signKey(s.label), i]));
  for (const x of sh.signs) {
    const i = at.get(x.key);
    if (i !== undefined) {
      const mine = new Set(out[i].examples.map(fp));
      out[i].examples = [...x.examples.filter((e) => !mine.has(fp(e))), ...out[i].examples];
    } else out.push({ id: 'shared:' + x.key, label: x.label, examples: x.examples, shared: true });
  }
  return out;
}

const sendable = (s) => s.examples.filter((e) => !e.sent && !e.foreign);
function shareHtml(s) {
  const own = s.examples.filter((e) => !e.foreign), left = sendable(s).length, sent = own.length - left;
  if (left && own.length >= 3) return `<button class="link share" data-act="share">Poslat do společného slovníku${sent ? ` (${left} ${ukazky(left)} navíc)` : ''}</button>`;
  if (sent) return '<span class="sent">✓ Posláno do společného slovníku</span>';
  return '';
}

function contributorId() {
  let id = null;
  try { id = localStorage.getItem('zp-contributor'); } catch {}
  if (!id || !/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/.test(id)) {
    if (crypto.randomUUID) id = crypto.randomUUID();
    else {
      const b = crypto.getRandomValues(new Uint8Array(16));
      b[6] = (b[6] & 15) | 64; b[8] = (b[8] & 63) | 128;
      const h = [...b].map((x) => x.toString(16).padStart(2, '0')).join('');
      id = `${h.slice(0, 8)}-${h.slice(8, 12)}-${h.slice(12, 16)}-${h.slice(16, 20)}-${h.slice(20)}`;
    }
    try { localStorage.setItem('zp-contributor', id); } catch {}
  }
  return id;
}
function hasContributed() { try { return !!localStorage.getItem('zp-contributor'); } catch { return false; } }

// Souhlas se posílá jen jednou; okno vysvětlí, co přesně se odešle.
function askConsent() {
  if (S.settings.shareOk) return Promise.resolve(true);
  return new Promise((res) => {
    const back = document.activeElement;
    el.consent.hidden = false; el.consentYes.focus();
    const done = (ok) => {
      el.consent.hidden = true; el.consentYes.onclick = el.consentNo.onclick = null;
      document.removeEventListener('keydown', onKey);
      if (ok) { S.settings.shareOk = true; saveSettings(); }
      if (back && back.focus) back.focus();
      res(ok);
    };
    const onKey = (e) => { if (e.key === 'Escape') done(false); };
    document.addEventListener('keydown', onKey);
    el.consentYes.onclick = () => done(true);
    el.consentNo.onclick = () => done(false);
  });
}

const groupOrNull = () => (validGroup(S.settings.group) ? S.settings.group : null);
const toRow = (s, e) => ({ lang: S.settings.signLang, label: s.label, contributor: contributorId(), frames: e.frames.slice(0, 60), grp: groupOrNull() });

let sharing = false;
// quiet = posílá se samo na pozadí (průvodce), zprávy jen při chybě.
async function shareSigns(list, quiet = false) {
  if (sharing) { if (quiet) setTimeout(() => shareSigns(list, quiet), 1500); return; }
  const todo = list.filter((s) => sendable(s).length && s.examples.filter((e) => !e.foreign).length >= 3);
  if (!todo.length) { if (!quiet) msg('Není co poslat. Do společného slovníku jdou znaky, které máte nahrané aspoň 3×.'); return; }
  if (!(await askConsent())) { msg('Nic se neposlalo.'); return; }
  sharing = true; el.shareAll.disabled = true;
  let sentEx = 0, sentSigns = 0;
  try {
    for (const s of todo) {
      const ex = sendable(s).slice(-KEEP);
      if (!quiet) msg(`Posílám „${s.label}“…`);
      await contribute(ex.map((e) => toRow(s, e)));
      ex.forEach((e) => { e.sent = true; });
      sentEx += ex.length; sentSigns++;
    }
    if (!quiet) msg(`Děkujeme! Posláno ${sentSigns} ${znaku(sentSigns)} (${sentEx} ${ukazek2(sentEx)}).`);
  } catch (e) {
    msg((sentSigns ? `Posláno ${sentSigns} ${znaku(sentSigns)}, pak se to zastavilo: ` : 'Poslání se nepovedlo: ') + e.message
      + (quiet ? ' Nahrané znaky zůstaly uložené, pošlete je později tlačítkem Poslat všechny moje znaky.' : ''), true);
  } finally {
    sharing = false; el.shareAll.disabled = false;
    await save('vocab', S.vocab);
    renderSigns();
    if (sentEx) refreshShared(true, true);
  }
}

let fetching = false;
async function refreshShared(manual = false, quiet = false) {
  if (fetching || !S.settings.useShared) return;
  fetching = true; el.sharedRefresh.disabled = true;
  if (!quiet) el.sharedStatus.textContent = 'Stahuji znaky od ostatních…';
  const lang = S.settings.signLang, group = groupOrNull() || '';
  let err = null;
  try {
    const d = await fetchShared(lang, (WANTED[lang] || []).map(signKey), group || null);
    if (lang === S.settings.signLang && group === (groupOrNull() || '')) {
      const signs = [];
      for (const x of Array.isArray(d && d.signs) ? d.signs : []) {
        if (!x || typeof x.key !== 'string' || typeof x.label !== 'string') continue;
        const ex = keepConsistent((Array.isArray(x.examples) ? x.examples : []).map(cleanFrames).filter(Boolean));
        if (ex.length >= 2) signs.push({ key: x.key, label: cap(x.label.trim().slice(0, 60)), signers: +x.signers || 0, examples: ex.map((frames) => ({ frames })) });
      }
      const overview = (Array.isArray(d && d.overview) ? d.overview : [])
        .filter((o) => o && typeof o.key === 'string')
        .map((o) => ({ key: o.key, label: typeof o.label === 'string' ? cap(o.label.trim().slice(0, 60)) : null, signers: +o.signers || 0 }));
      S.shared = { lang, group, at: Date.now(), min: +(d && d.min) || 3, signs, overview };
      await save('shared', S.shared);
      recog.setVocab(activeSigns());
    }
  } catch (e) { err = e; }
  fetching = false; el.sharedRefresh.disabled = false;
  if (lang !== S.settings.signLang || group !== (groupOrNull() || '')) { refreshShared(manual, quiet); return; }   // mezitím se změnil jazyk
  renderSigns(); renderSubtitle();
  if (err && manual && !quiet) el.sharedStatus.textContent = err.message;
}

function renderShared() {
  const sh = S.shared, lang = S.settings.signLang, on = S.settings.useShared, grp = !!groupOrNull();
  const fresh = sharedFresh() && sh.at;
  el.useShared.checked = on;
  el.sharedRefresh.hidden = !on;
  el.sharedIntro.textContent = grp
    ? 'Znaky, které poslali lidé z vaší testovací skupiny. Aplikace jim rozumí hned, bez učení. Znak se objeví všem ve skupině, jakmile ho kdokoli pošle – a čím víc lidí ho pošle, tím líp pozná každého.'
    : 'Znaky, které do aplikace poslali ostatní lidé – díky nim rozumí i bez učení. Znak se tu objeví, až ho pošlou aspoň 3 různí lidé. Každý znakuje trochu jinak, a tak pak aplikace pozná víc lidí.';
  if (!fetching) {
    el.sharedStatus.textContent = !on ? 'Vypnuto – aplikace zná jen vaše vlastní znaky.'
      : !fresh ? 'Zatím nestaženo.'
      : sh.signs.length ? `Aplikace zná ${sh.signs.length} ${znaku(sh.signs.length)} od ostatních.`
      : sh.overview.some((o) => o.signers > 0) ? 'Zatím žádný znak neposlali aspoň 3 lidé. Pomozte ho doplnit – níže.'
      : 'Zatím nikdo nic neposlal. Buďte první – níže.';
  }
  const left = baseWords().length;
  el.baseBox.hidden = !on || !(WANTED[lang] || []).length || (!left && !S.session);
  el.baseStart.disabled = !!S.session;
  const started = (WANTED[lang] || []).some((w) => S.vocab.signs.some((x) => signKey(x.label) === signKey(w) && x.examples.some((e) => !e.foreign)));
  el.baseStart.textContent = S.session ? 'Průvodce běží…' : started ? `Pokračovat v nahrávání (zbývá ${left})` : `Nahrát základní slova (${left})`;
  el.sharedList.textContent = on && fresh && sh.signs.length ? sh.signs.map((x) => x.label).join(' · ') : '';
  el.sharedList.hidden = !el.sharedList.textContent;

  // Co ještě chybí: doporučená slova + slova, která už poslal někdo jiný.
  const count = new Map(fresh ? sh.overview.map((o) => [o.key, o.signers]) : []);
  const done = new Set(fresh ? sh.signs.map((x) => x.key) : []);
  const mine = new Map(S.vocab.signs.map((s) => [signKey(s.label), s]));
  const items = [], seen = new Set();
  for (const w of WANTED[lang] || []) { const k = signKey(w); if (!seen.has(k)) { seen.add(k); items.push({ k, label: w }); } }
  if (fresh) for (const o of sh.overview) if (o.label && !seen.has(o.key)) { seen.add(o.key); items.push({ k: o.key, label: o.label }); }
  const list = items.filter((it) => !done.has(it.k))
    .map((it) => ({ ...it, n: count.get(it.k) || 0, sent: !!(mine.get(it.k) && mine.get(it.k).examples.some((e) => e.sent)) }))
    .sort((a, b) => b.n - a.n)
    .slice(0, 40);
  el.wanted.innerHTML = list.map((it) => `<button type="button" data-chip="${esc(it.label)}"${it.sent ? ' class="mine"' : ''}>
    ${it.sent ? '✓' : '+'} ${esc(it.label)} <small>${fresh && sh.min > 1 ? `${it.n}/${sh.min}` : ''}</small></button>`).join('');
  el.wantedBox.hidden = !list.length;

  el.shareAll.hidden = !S.vocab.signs.some((s) => sendable(s).length && s.examples.filter((e) => !e.foreign).length >= 3);
  el.deleteMine.hidden = !hasContributed();
}

el.wanted.addEventListener('click', (e) => { const b = e.target.closest('[data-chip]'); if (b) startTeaching(addSign(b.dataset.chip)); });
el.shareAll.addEventListener('click', () => shareSigns(S.vocab.signs));
el.sharedRefresh.addEventListener('click', () => refreshShared(true));
el.useShared.addEventListener('change', () => {
  S.settings.useShared = el.useShared.checked; saveSettings();
  recog.setVocab(activeSigns()); renderSigns(); renderSubtitle();
  if (S.settings.useShared && (S.shared.lang !== S.settings.signLang || !S.shared.at)) refreshShared(true);
});
el.signLang.addEventListener('change', () => {
  S.settings.signLang = el.signLang.value; saveSettings();
  recog.setVocab(activeSigns()); renderSigns(); renderSubtitle();
  refreshShared(true);
});
el.deleteMine.addEventListener('click', async () => {
  if (!confirm('Smazat ze společného slovníku všechny ukázky, které byly poslány z tohoto prohlížeče? Nejde to vrátit.')) return;
  el.deleteMine.disabled = true;
  try {
    const n = +(await deleteMine(contributorId())) || 0;
    S.vocab.signs.forEach((s) => s.examples.forEach((e) => { delete e.sent; }));
    await save('vocab', S.vocab);
    msg(n ? `Smazáno ${n} ${ukazek2(n)} ze společného slovníku.` : 'Ve společném slovníku od vás nic není.');
    renderSigns();
    refreshShared(true, true);
  } catch (e) { msg(e.message, true); }
  el.deleteMine.disabled = false;
});

/* ---------- Oprava špatně poznaného slova ---------- */
// Tester klepne na slovo, které aplikace napsala špatně, a vybere, co znak opravdu znamenal.
// Úsek z kamery se uloží jako nová ukázka správného znaku – aplikace se tak zlepšuje používáním.
let fixing = null;
function talkMsg(t, err = false) { el.talkMsg.textContent = t; el.talkMsg.classList.toggle('err', err); }
function openFix(entry) {
  fixing = { entry, idx: -1, back: document.activeElement };
  el.fixWords.innerHTML = entry.words.map((w, i) => `<button type="button" data-w="${i}">${esc(w.label)}</button>`).join('');
  el.fixStep2.hidden = true; el.fixInput.value = '';
  el.fix.hidden = false;
  const first = el.fixWords.querySelector('button');
  (entry.words.length === 1 && first ? (pickWrong(0), el.fixInput) : first || el.fixClose).focus();
}
function closeFix() { el.fix.hidden = true; const b = fixing && fixing.back; fixing = null; if (b && b.focus) b.focus(); }
function pickWrong(i) {
  fixing.idx = i;
  el.fixWords.querySelectorAll('button').forEach((b) => b.classList.toggle('on', +b.dataset.w === i));
  el.fixWrong.textContent = fixing.entry.words[i].label;
  const labels = [...new Set(activeSigns().filter((s) => s.examples.length).map((s) => s.label))]
    .filter((l) => signKey(l) !== signKey(fixing.entry.words[i].label))
    .sort((a, b) => a.localeCompare(b, 'cs'));
  el.fixChoices.innerHTML = labels.map((l) => `<button type="button" data-to="${esc(l)}">${esc(l)}</button>`).join('');
  el.fixStep2.hidden = false;
}
async function applyFix(to) {
  if (!fixing || fixing.idx < 0) return;
  const { entry, idx } = fixing, w = entry.words[idx], from = w.label;
  closeFix();
  if (to) entry.words[idx] = { label: to, frames: w.frames };
  else entry.words.splice(idx, 1);
  entry.text = entry.words.length ? sentenceText(entry.words) : '(nic)';
  if (!entry.words.length) entry.words = null;
  if (S.lastSentence && S.log[0] === entry) S.lastSentence = entry.text;
  renderLog(); renderSubtitle();
  S.stats.fixes++; saveStats();
  if (groupOrNull()) sendFeedback({ grp: groupOrNull(), contributor: contributorId(), kind: 'fix', data: { from, to: to || null, lang: S.settings.signLang } }).catch(() => {});
  if (!to) { talkMsg(`Opraveno: „${from}“ nebyl žádný znak.`); return; }
  const clean = (w.frames || []).filter((f) => f.hands.length).map(compactFrame);
  if (clean.length < 4) { talkMsg(`Opraveno na „${to}“. Ukázka byla moc krátká, aby se z ní aplikace mohla učit.`); return; }
  const s = addSign(to), e = { frames: clean, at: Date.now(), fix: true };
  s.examples.push(e);
  if (s.examples.length > KEEP) s.examples.shift();
  await vocabChanged();
  // Se souhlasem se oprava hned pošle i ostatním (jen body rukou).
  if (S.settings.shareOk) {
    try { await contribute([toRow(s, e)]); e.sent = true; await save('vocab', S.vocab); renderSigns(); } catch {}
  }
  talkMsg(`Opraveno na „${to}“. Aplikace si tu ukázku zapamatovala${e.sent ? ' a poslala ji i ostatním' : ''}.`);
}
el.fixWords.addEventListener('click', (e) => { const b = e.target.closest('[data-w]'); if (b) pickWrong(+b.dataset.w); });
el.fixChoices.addEventListener('click', (e) => { const b = e.target.closest('[data-to]'); if (b) applyFix(b.dataset.to); });
el.fixForm.addEventListener('submit', (e) => { e.preventDefault(); const t = el.fixInput.value.trim().replace(/\s+/g, ' ').slice(0, 60); if (t) applyFix(t); });
el.fixNone.addEventListener('click', () => applyFix(null));
el.fixClose.addEventListener('click', closeFix);

/* ---------- Připomínky testerů ---------- */
function openFeedback() { el.feedbackOut.textContent = ''; el.feedback.hidden = false; el.feedbackText.focus(); }
function closeFeedback() { el.feedback.hidden = true; }
el.feedbackOpen.addEventListener('click', openFeedback);
el.feedbackOpen2.addEventListener('click', openFeedback);
el.feedbackNo.addEventListener('click', closeFeedback);
el.feedbackForm.addEventListener('submit', async (e) => {
  e.preventDefault();
  const body = el.feedbackText.value.trim().slice(0, 2000);
  if (!body) { el.feedbackText.focus(); return; }
  const btn = el.feedbackForm.querySelector('[type=submit]');
  btn.disabled = true; el.feedbackOut.textContent = 'Posílám…';
  try {
    await sendFeedback({ grp: groupOrNull(), contributor: contributorId(), kind: 'note', body,
      data: { lang: S.settings.signLang, signs: activeSigns().filter((s) => s.examples.length).length, words: S.stats.words, fixes: S.stats.fixes, w: innerWidth } });
    el.feedbackText.value = ''; el.feedbackOut.textContent = 'Děkujeme, připomínka je odeslaná.';
    setTimeout(closeFeedback, 1600);
  } catch (err) { el.feedbackOut.textContent = err.message; }
  btn.disabled = false;
});
document.addEventListener('keydown', (e) => {
  if (e.key !== 'Escape') return;
  if (!el.feedback.hidden) closeFeedback();
  if (!el.fix.hidden) closeFix();
});

/* ---------- Testovací skupina ---------- */
function renderGroup() {
  el.banner.hidden = !groupOrNull();
}
el.leaveGroup.addEventListener('click', () => {
  if (!confirm('Opustit testovací skupinu? Aplikace pak bude používat jen veřejný společný slovník.')) return;
  S.settings.group = ''; saveSettings(); renderGroup();
  recog.setVocab(activeSigns()); renderSigns(); renderSubtitle();
  refreshShared(true);
});
function saveStats() { try { localStorage.setItem('zp-stats', JSON.stringify(S.stats)); } catch {} }
// Jednou denně pošle testovací skupina souhrnná čísla (kolik slov aplikace poznala a kolik se opravovalo).
function sendStats() {
  if (!groupOrNull() || Date.now() - S.stats.sentAt < 20 * 3600e3 || !(S.stats.words || S.stats.fixes)) return;
  sendFeedback({ grp: groupOrNull(), contributor: contributorId(), kind: 'stats',
    data: { words: S.stats.words, fixes: S.stats.fixes, lang: S.settings.signLang, signs: activeSigns().filter((s) => s.examples.length).length, own: S.vocab.signs.length } })
    .then(() => { S.stats.sentAt = Date.now(); saveStats(); }).catch(() => {});
}

/* ---------- Udržet displej rozsvícený, dokud běží kamera ---------- */
async function requestWake() { try { if ('wakeLock' in navigator) S.wake = await navigator.wakeLock.request('screen'); } catch {} }
function releaseWake() { try { if (S.wake) S.wake.release(); } catch {} S.wake = null; }
document.addEventListener('visibilitychange', () => {
  if (document.visibilityState !== 'visible') return;
  if (S.running) requestWake();
  // V testovací skupině přibývají znaky rychle – po návratu do aplikace je dotáhnout.
  if (groupOrNull() && S.settings.useShared && Date.now() - S.shared.at > 30 * 60e3) refreshShared(false, true);
});

/* ---------- Start ---------- */
(async () => {
  let saved = null;
  try { saved = localStorage.getItem('zp-settings'); Object.assign(S.settings, JSON.parse(saved || '{}')); } catch {}
  if (!saved) {
    const nav = (navigator.language || '').toLowerCase();
    const opt = [...el.lang.options].find((o) => o.value.toLowerCase() === nav || o.value.slice(0, 2).toLowerCase() === nav.slice(0, 2));
    if (opt) S.settings.lang = opt.value;
  }
  // Odkaz pro testovací skupinu: …/?skupina=kod
  const g = new URLSearchParams(location.search).get('skupina');
  if (g !== null && validGroup(g.toLowerCase())) { S.settings.group = g.toLowerCase(); saveSettings(); }
  try { Object.assign(S.stats, JSON.parse(localStorage.getItem('zp-stats') || '{}')); } catch {}
  renderGroup();
  el.lang.value = S.settings.lang; el.speak.value = S.settings.speak; el.sens.value = S.settings.sens;
  recog.sens = S.settings.sens; sensText();
  el.signLang.innerHTML = SIGN_LANGS.map(([code, name]) => `<option value="${code}">${esc(name)}</option>`).join('');
  if (!SIGN_LANGS.some((x) => x[0] === S.settings.signLang)) S.settings.signLang = signLangFor(S.settings.lang);
  el.signLang.value = S.settings.signLang;
  const v = await load('vocab');
  if (v && Array.isArray(v.signs)) S.vocab = v;
  const sh = await load('shared');
  if (sh && Array.isArray(sh.signs) && Array.isArray(sh.overview)) S.shared = sh;
  recog.setVocab(activeSigns());
  renderSigns(); renderLog(); renderSubtitle(); micUi();
  // Společný slovník se obnoví sám nejvýš jednou za 6 hodin (v testovací skupině každou hodinu).
  const maxAge = groupOrNull() ? 3600e3 : 6 * 3600e3;
  if (S.settings.useShared && (!sharedFresh() || Date.now() - S.shared.at > maxAge)) refreshShared();
  sendStats();
})();
