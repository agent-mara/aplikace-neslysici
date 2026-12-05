# Znakový překladač

Webová aplikace pro rozhovor mezi neslyšícím a slyšícím člověkem.

- **Znaky → text:** aplikaci naučíte vlastní znaky (každý 5× ukázat do kamery). Pak je při znakování pozná a píše je jako titulky pod video, případně je přečte nahlas. Protože se znaky učí uživatel sám, funguje s jakýmkoli znakovým jazykem.
- **Řeč → text:** slyšící odpoví hlasem nebo napíše odpověď, neslyšící si ji přečte velkým písmem.

Kamera se zpracovává přímo v zařízení (MediaPipe od Googlu), nic se neodesílá. Naučený slovník zůstává v prohlížeči; jde uložit do souboru a poslat dál.

Spuštění zkoušky rozpoznávání: `node test/recognizer.test.mjs`
