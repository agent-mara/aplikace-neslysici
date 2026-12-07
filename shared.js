// Společný slovník – znaky, které lidé dobrovolně poslali, aby je aplikace znala i bez učení.
// Posílá se jen význam znaku a body rukou (žádné video ani obličej). Data leží v Supabase;
// veřejný klíč níže smí jen přidávat ukázky a číst hotový slovník – nic jiného.
const API = 'https://lqulucnfrshbsxhtupsl.supabase.co/rest/v1';
const KEY = 'sb_publishable_5PVDELokAOZyefuDypu7Jg_hZMlS-Aa';

// Znakové jazyky (kód ISO 639-3) a ke kterému mluvenému jazyku se nejspíš hodí.
export const SIGN_LANGS = [
  ['cse', 'Český znakový jazyk', 'cs'],
  ['svk', 'Slovenský posunkový jazyk', 'sk'],
  ['ase', 'Americký znakový jazyk (ASL)', 'en'],
  ['bfi', 'Britský znakový jazyk (BSL)', 'en-gb'],
  ['gsg', 'Německý znakový jazyk (DGS)', 'de'],
  ['pso', 'Polský znakový jazyk (PJM)', 'pl'],
  ['ukl', 'Ukrajinský znakový jazyk (UŽM)', 'uk'],
  ['ssp', 'Španělský znakový jazyk (LSE)', 'es'],
  ['fsl', 'Francouzský znakový jazyk (LSF)', 'fr'],
  ['ise', 'Italský znakový jazyk (LIS)', 'it'],
  ['hsh', 'Maďarský znakový jazyk', 'hu'],
];
export function signLangFor(spoken) {
  const l = String(spoken || '').toLowerCase();
  const hit = SIGN_LANGS.find((x) => x[2] === l) || SIGN_LANGS.find((x) => x[2] === l.slice(0, 2));
  return hit ? hit[0] : 'cse';
}

// Nejčastější slova pro běžnou domluvu – sbíráme je přednostně.
export const WANTED = {
  cse: ['Ahoj', 'Dobrý den', 'Děkuji', 'Prosím', 'Ano', 'Ne', 'Dobře', 'Promiň', 'Nerozumím', 'Zopakuj to, prosím',
    'Napiš to', 'Pomalu', 'Nevím', 'Jak se máš?', 'Jak se jmenuješ?', 'Na shledanou', 'Pomoc', 'Doktor', 'Bolí to',
    'Policie', 'Záchod', 'Voda', 'Jídlo', 'Kde?', 'Co?', 'Kdy?', 'Kolik?', 'Počkej', 'Hotovo', 'Neslyším'],
};

// Stejný „klíč“ pro různé zápisy téhož slova: „Ahoj!“ = „ahoj“.
export const signKey = (label) => String(label).toLowerCase().replace(/[\p{P}\p{S}]+/gu, ' ').replace(/\s+/g, ' ').trim();

export class SharedError extends Error {}

async function post(path, body, headers = {}) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 45000);
  let r;
  try {
    r = await fetch(API + path, {
      method: 'POST', signal: ctrl.signal,
      headers: { apikey: KEY, 'Content-Type': 'application/json', ...headers },
      body: JSON.stringify(body),
    });
  } catch {
    throw new SharedError('Nepodařilo se spojit se společným slovníkem. Zkontrolujte připojení k internetu.');
  } finally { clearTimeout(timer); }
  if (!r.ok) {
    let m = '';
    try { m = (await r.json()).message || ''; } catch {}
    throw new SharedError(m.startsWith('ZP: ') ? m.slice(4) : `Společný slovník teď nefunguje (chyba ${r.status}). Zkuste to později.`);
  }
  if (r.status === 204 || r.status === 201) return null;
  return r.json();
}

// Kód testovací skupiny z odkazu (…/?skupina=abc123). Ve skupině se znak objeví všem hned.
export const validGroup = (g) => typeof g === 'string' && /^[a-z0-9]{6,24}$/.test(g);

// Hotový slovník pro daný znakový jazyk + kolik lidí už poslalo hledaná slova.
export const fetchShared = (lang, wantedKeys = [], group = null) =>
  post('/rpc/shared_vocab', { p_lang: lang, p_wanted: wantedKeys, p_group: validGroup(group) ? group : null });
// rows: [{ lang, label, contributor, frames, grp }]
export const contribute = (rows) => post('/contributions', rows, { Prefer: 'return=minimal' });
// Připomínka, oprava nebo souhrnná čísla od testera. kind: 'note' | 'fix' | 'stats'
export const sendFeedback = (row) => post('/feedback', row, { Prefer: 'return=minimal' });
// Smaže všechno, co bylo posláno z tohoto prohlížeče. Vrací počet smazaných ukázek.
export const deleteMine = (contributor) => post('/rpc/delete_my_contributions', { p_contributor: contributor });
