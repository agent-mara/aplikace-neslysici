# Znakový překladač

Webová aplikace pro rozhovor mezi neslyšícím a slyšícím člověkem.

- **Znaky → text:** aplikaci naučíte vlastní znaky (každý 5× ukázat do kamery). Pak je při znakování pozná a píše je jako titulky pod video, případně je přečte nahlas. Protože se znaky učí uživatel sám, funguje s jakýmkoli znakovým jazykem.
- **Společný slovník:** kdo chce, pošle své naučené znaky do společného slovníku – jen jako body rukou, nikdy video. Znak, který pošlou aspoň 3 různí lidé, se všem stáhne sám a aplikace mu pak rozumí i bez učení. Ukázky, které se od ostatních moc liší, se při stažení vyřadí. Data leží v Supabase; veřejný klíč v `shared.js` smí jen přidávat ukázky a číst hotový slovník.
- **Testovací skupina:** odkaz `…/?skupina=kod` zapne testovací verzi – znaky od kohokoli ze skupiny se ostatním objeví hned. Průvodce provede jednoho znakujícího 30 základními slovy (asi 15 minut), špatně poznané slovo jde v Rozhovoru opravit (oprava se uloží jako nová ukázka) a testeři můžou psát připomínky.
- **Řeč → text:** slyšící odpoví hlasem nebo napíše odpověď, neslyšící si ji přečte velkým písmem.

Kamera se zpracovává přímo v zařízení (MediaPipe od Googlu), video se nikam neodesílá. Naučený slovník zůstává v prohlížeči, dokud ho uživatel sám nepošle do společného slovníku; jde ho i uložit do souboru a poslat dál.

Spuštění zkoušky rozpoznávání: `node test/recognizer.test.mjs`
