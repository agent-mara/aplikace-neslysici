// Ukládání slovníku v tomto prohlížeči (IndexedDB, záložně localStorage).
const DB = 'znakovy-prekladac', STORE = 'kv';

function open() {
  return new Promise((res, rej) => {
    const r = indexedDB.open(DB, 1);
    r.onupgradeneeded = () => r.result.createObjectStore(STORE);
    r.onsuccess = () => res(r.result);
    r.onerror = () => rej(r.error);
  });
}

export async function load(key) {
  try {
    const db = await open();
    return await new Promise((res, rej) => {
      const q = db.transaction(STORE).objectStore(STORE).get(key);
      q.onsuccess = () => res(q.result ?? null);
      q.onerror = () => rej(q.error);
    });
  } catch {
    try { return JSON.parse(localStorage.getItem(DB + ':' + key)); } catch { return null; }
  }
}

export async function save(key, value) {
  try {
    const db = await open();
    await new Promise((res, rej) => {
      const tx = db.transaction(STORE, 'readwrite');
      tx.objectStore(STORE).put(value, key);
      tx.oncomplete = res;
      tx.onerror = () => rej(tx.error);
    });
    return true;
  } catch {
    try { localStorage.setItem(DB + ':' + key, JSON.stringify(value)); return true; } catch { return false; }
  }
}
