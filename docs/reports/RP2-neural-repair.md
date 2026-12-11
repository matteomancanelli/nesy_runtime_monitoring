# RP2: repair con la rete

Workstream RP2 del [piano di dicembre](PIANO-ATTACCO-2026-12.md). Il protocollo è [RP2-protocol.md](RP2-protocol.md), scritto e con il criterio fissato prima del run; la sezione 8 del protocollo documenta lo sviluppo (tre iterazioni su task disgiunti, seed 9000–9002). Il run è partito il 10 dicembre alle 23:26 ed è finito l'11 dicembre alle 15:51 con `ALL_DONE`. Si è interrotto una volta per il riavvio della macchina (ultima unità alle 07:04, ripresa alle 08:54 senza perdita di dati e con lo stesso fingerprint). Ogni numero qui sotto è rigenerato da `results/rp2_neural_repair/` con `derive.py`; per E1 le baseline vengono dal run principale di RP1 (`results/rp1_repair/`, hash `02f3ef4459467c69`).

## In breve

- **Esito del criterio preregistrato: negativo.** In nessuna delle 8 celle difficili NR batte la migliore baseline della grammatica, né su E1 (benchmark di RP1) né su E2 (replica, seed 8000–8009). La migliore baseline è quasi sempre S0, l'enumerazione per costo a profondità ≤ 2: contro S0, NR perde o pareggia in ogni cella difficile di entrambi gli insiemi (per esempio k=8: 2 vinte e 6 perse su E1, 2 e 2 su E2; m=24: 1–8 e 1–7).
- **G0 (correttezza): passa.** La rete rilassata è esatta con selettori one-hot (0 discrepanze su 180 configurazioni casuali; 6 test in `tests/test_rp2.py`). Ogni candidato è decodificato e rivalutato con il valutatore e l'obiettivo di RP1. Nel run: 0 `timeout`, 0 `cap` per NR e NR-bb, 2 `error` di NR-bb (sezione 5).
- **H1 (vantaggio di NR): smentita.** NR batte S1 in una cella per insieme, ma in celle diverse e quindi senza replica: k=8 su E1 (8–1, p = 0,02) e k=4 su E2 (9–0, p = 0,002). Batte il MaxSAT dove il MaxSAT si ferma per budget o memoria (k=4 e k=8, su entrambi gli insiemi). Non batte mai S0.
- **H2 (attribuzione ai segnali interni): non si applica**, perché H1 è falsa. Descrittivamente, a k=8 NR batte l'ablazione senza segnali interni (NR-bb) su entrambi gli insiemi (12–1 su E1, p = 0,002; 8–1 su E2, p = 0,02): nel regime previsto i gradienti attraverso la rete aiutano rispetto al solo esito. Il vantaggio però non basta a raggiungere S0.
- **Perché.** Dove l'ottimo è noto, è a uno o due edit da φ0 (RP1). S0 enumera quel vicinato per intero e lo esaurisce nel budget salvo a k ≥ 4 e m ≥ 12. NR trova il suo migliore in 1,9 s (mediana) e non migliora più nei 58 s restanti: più budget non cambierebbe l'esito.
- **Qualità (secondaria).** Equivalenza al bersaglio e accuratezza sul test di NR sono dello stesso ordine delle baseline (per esempio E1, A2: equivalenza 21 unità su 170 contro 25 di S0 e 35 di S1; accuratezza mediana 0,984 contro 0,992 e 0,990). Il problema di identificabilità di RP1 resta intatto.
- **Conseguenza per il piano.** Il pezzo repair (RP1 + RP2) non supera il proprio criterio. Il seguito previsto in caso positivo (input soft o percettivi, H8) non si attiva.

## 1. Cosa è stato fatto

- **Codice:** `experiments/rp2_neural_repair/`.
  - `relax.py`: rete rilassata (formula srotolata sulla traccia, selettori softmax per sito sullo spazio di edit del MaxSAT di RP1, t-norma prodotto, ricorrenze LTLf), decodifica, rivalutazione esatta.
  - `methods.py`: NR (Adam sui logit, gradienti attraverso la rete) e NR-bb (gradiente score-function dal solo esito esatto), con ciclo anytime, riavvii, schedule di μ e rifinitura per ritorno a "lascia" condivisi.
  - `common_rp2.py`, `build_rep.py` (regola delle celle difficili e insieme E2), `worker.py`, `driver.py`, `derive.py`, `dev_pilot.py` (solo sviluppo).
  - Fingerprint del run: `f53fc009972b0f1b` (file di RP2 e file di RP1 usati), invariato per tutto il run.
- **Celle difficili** (regola applicata solo ai risultati di RP1): r=4, r=5, k=4, k=8, m=12, m=24, ν=0,05, ν=0,1.
- **Unità:** E2 800 (8 celle × 10 task × bracci A1, A2 × NR, NR-bb, S0, S1, MaxSAT); E1 1.020 (17 celle × 10 task × 3 bracci × NR, NR-bb). Budget 60 s, cap di 2,5 GiB sull'albero, due worker sulle CPU 2 e 4, un thread.
- **Stati.** NR: 670 `budget` (anytime: usa sempre tutto il budget). NR-bb: 668 `budget`, 2 `error`. E2, baseline: S0 120 `exhausted` e 40 `budget`; S1 120 `budget` e 40 `exhausted`; MaxSAT 73 `optimal`, 72 `budget`, 15 `cap`.

## 2. Criterio per cella (bracci A1 e A2, 20 unità per cella e insieme)

Vinte–perse di NR contro ciascun comparatore, con il p unilaterale del test del segno; * = condizione "NR batte B" soddisfatta (vittorie > sconfitte, p < 0,05, ammissibilità non inferiore, W mediano non superiore). "Migliore" è la baseline della grammatica con più vittorie appaiate nella cella, scelta dai soli risultati delle baseline.

| Insieme | Cella | Migliore | contro S1 | contro la migliore | contro NR-bb | contro MaxSAT |
|---|---|---|---|---|---|---|
| E1 | r=4 | S0 | 3–5 | 1–6 | 2–3 | 5–8 |
| E1 | r=5 | MaxSAT | 6–1 (p 0,06) | 5–7 | 4–3 | 5–7 |
| E1 | k=4 | S0 | 8–5 | 2–4 | 7–2 (p 0,09) | 13–1 * |
| E1 | k=8 | S0 | 8–1 * | 2–6 | 12–1 * | 15–0 * |
| E1 | m=12 | S0 | 9–3 (p 0,07) | 2–2 | 1–2 | 7–2 |
| E1 | m=24 | S0 | 4–7 | 1–8 | 2–3 | 4–7 |
| E1 | ν=0,05 | S0 | 4–5 | 1–4 | 1–4 | 4–5 |
| E1 | ν=0,1 | S0 | 6–3 | 1–4 | 2–3 | 6–5 |
| E2 | r=4 | S1 | 2–7 | 2–7 | 1–3 | 6–4 |
| E2 | r=5 | S0 | 5–6 | 1–5 | 1–7 | 6–7 |
| E2 | k=4 | S0 | 9–0 * | 0–1 | 0–1 | 8–0 * |
| E2 | k=8 | S0 | 5–1 (p 0,11) | 2–2 | 8–1 * | 12–0 * |
| E2 | m=12 | S0 | 6–6 | 1–6 | 2–3 | 5–9 |
| E2 | m=24 | S0 | 4–7 | 1–7 | 2–6 | 3–8 |
| E2 | ν=0,05 | S0 | 5–4 | 1–5 | 1–6 | 3–4 |
| E2 | ν=0,1 | S0 | 5–2 | 1–4 | 2–2 | 5–5 |

- H1 richiede, nella stessa cella, * contro S1 *e* contro la migliore, su E1 *e* su E2. Nessuna cella lo soddisfa nemmeno su un solo insieme.
- Celle facili (E1, solo descrittivo): NR perde contro S1 in 8 celle su 9 (unica eccezione r=1, 2–1, dove S1 è anche la migliore) e contro la migliore nelle altre 8.
- φ0 era già ammissibile in poche unità (da 0 a 4 per cella); la regola "φ0 disponibile a tutti" le rende pari.

## 3. Mappa dei regimi: dove la rete vince, perde o pareggia

| Comparatore | NR vince (criterio *) | NR pareggia o vince senza significatività | NR perde |
|---|---|---|---|
| S0 | mai | k=8 (E2: 2–2), m=12 (E1: 2–2) | tutte le altre celle difficili e tutte le facili |
| S1 | k=8 su E1, k=4 su E2 (non replicate) | k=4 su E1, k=8 su E2, r=5, m=12, ν=0,05, ν=0,1 (esiti misti o non significativi) | r=4 e m=24 su entrambi gli insiemi, celle facili tranne r=1 |
| MaxSAT | k=4 e k=8 su entrambi gli insiemi (il MaxSAT si ferma per budget o memoria) | r=4, r=5, m=12, ν (esiti misti: per esempio m=12 7–2 su E1 e 5–9 su E2) | m=24 su entrambi gli insiemi; celle facili L ∈ [4, 8] (2–8) e k=1 (1–5) |
| NR-bb (ablazione) | k=8 su entrambi gli insiemi | k=4 su E1 (7–2) | r=5 e ν=0,05 su E2, celle facili |

Il regime in cui la rete aiuta è quello previsto (formule grandi, k=8), ma lì l'enumerazione di S0 resta migliore o pari.

## 4. Descrittivo per metodo

Unità ammissibili (con φ0 disponibile), equivalenti al bersaglio, accuratezza mediana sul test, J mediano sulle unità ammissibili:

| Insieme, braccio | NR | NR-bb | S0 | S1 | MaxSAT |
|---|---|---|---|---|---|
| E1, A1 (170) | 170; 10; 0,888; 3,15 | 170; 10; 0,893; 3,13 | 170; 14; 0,900; 3,09 | 170; 12; 0,883; 3,21 | 163; 13; 0,882; 3,20 |
| E1, A2 (170) | 107; 21; 0,984; 3,28 | 115; 21; 0,988; 3,34 | 104; 25; 0,992; 3,01 | 128; 35; 0,990; 3,39 | 136; 24; 0,972; 6,67 |
| E1, A3 (170) | 170; 8; 0,889; 3,20 | 170; 10; 0,888; 3,21 | 170; 14; 0,901; 3,09 | 170; 14; 0,887; 3,21 | 163; 13; 0,884; 3,20 |
| E2, A1 (80) | 80; 6; 0,966; 2,40 | 80; 7; 0,966; 2,43 | 80; 7; 0,964; 2,43 | 80; 9; 0,950; 2,95 | 75; 3; 0,933; 2,43 |
| E2, A2 (80) | 57; 11; 0,992; 3,45 | 57; 11; 0,994; 4,08 | 53; 14; 0,996; 3,03 | 62; 16; 0,993; 4,10 | 61; 14; 0,982; 5,51 |

(I J mediani sono su insiemi di unità diversi per metodo: il confronto è quello appaiato della sezione 2.)

Dinamica della ricerca (mediane su 670 unità):

| Metodo | passi | riavvii | valutazioni esatte | primo ammissibile | migliore trovato | μ finale > 1 | picco RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| NR | 1.582 | 25 | 3.682 | 1,09 s | 1,90 s | 144 unità | ≤ 1,01 GiB |
| NR-bb | 7.663 | 147 | 32.951 | 0,73 s | 1,56 s | 175 unità | ≤ 0,88 GiB |

## 5. Attribuzione del divario e caveat

- **Perché S0 vince.** L'ottimo è vicino a φ0 e la grammatica è piccola alle taglie dove S0 finisce: l'enumerazione esaustiva per costo trova il miglior edit a profondità 1–2 con certezza. Il rilassamento invece converge rapidamente a un ammissibile, ma il suo gradiente non porta l'informazione sul TED (il costo atteso degli edit è lineare nei selettori) e la ricerca si ferma su un ottimo locale: il migliore arriva in 1,9 s, e i riavvii successivi non lo migliorano.
- **Dove NR batte S1 e il MaxSAT** il divario è delle baseline, non del paradigma: S1 è una ricerca best-first a profondità 3 che a k=8 non esplora abbastanza vicinato in 60 s; il MaxSAT a k=8 supera il cap di memoria nella codifica o non chiude la ricerca lineare.
- **Errori di NR-bb.** 2 unità (k=1, braccio A2, task 2 e 5 di E1) finiscono con `invalid multinomial distribution`: gli aggiornamenti score-function con μ alto fanno traboccare i logit. È un difetto dell'ablazione, non corretto durante il run per non cambiare il fingerprint; le unità contano come "nessuna uscita" per NR-bb. Sono in una cella facile e non toccano il criterio.
- **Sviluppo limitato.** Tre iterazioni su 15 task (sezione 8 del protocollo); nessuna ricerca sistematica di iperparametri. Una variante diversa (altro rilassamento, altro obiettivo, ibrido con enumerazione) potrebbe andare diversamente: non è stata provata.
- **Un seed per unità.** NR e NR-bb hanno un seed fisso per (task, braccio); la variabilità fra seed non è stimata.
- **Baseline di E1 da RP1.** Stessa macchina, budget, CPU e cap, ma un altro run (10 dicembre); su E2 tutti i metodi sono nello stesso run, e le conclusioni coincidono.
- **Confronti multipli.** 16 celle × 4 comparatori, senza correzione (dichiarato); il requisito di replica su E2 fa da protezione, e nessuna cella lo soddisfa.
- **Tempi.** Due worker in parallelo; i tempi assoluti sono indicativi. NR e NR-bb usano sempre tutto il budget (anytime); il tempo del migliore è il dato informativo.
- **"S1 con informazione identica"** del piano è S1 stesso (stessa grammatica e obiettivo, localizzatore di sensitività simbolico). NR lo batte in due celle non replicate: la rete come localizzatore non dà un vantaggio stabile su S1.

## 6. File

- Protocollo: [RP2-protocol.md](RP2-protocol.md). Report di RP1: [RP1-repair-benchmark.md](RP1-repair-benchmark.md).
- Codice: `experiments/rp2_neural_repair/`; test: `tests/test_rp2.py`.
- Insieme di replica congelato: `results/rp2_neural_repair/benchmark_rep/` (`tasks.jsonl`, `manifest.json` con la regola delle celle difficili).
- Run: `results/rp2_neural_repair/raw/units.jsonl` (1.820 righe con hash `f53fc009972b0f1b`), `driver.log`.
- Tabelle derivate: `results/rp2_neural_repair/derived/` (`criterion.csv`, `methods.csv`, `summary.json`), da `derive.py`.
- Sviluppo: `results/rp2_neural_repair/dev/` (task di sviluppo e tre iterazioni).
