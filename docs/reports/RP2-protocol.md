# RP2: protocollo del repair con la rete

Workstream RP2 del [piano di dicembre](PIANO-ATTACCO-2026-12.md). Parte perché RP1 ([report](RP1-repair-benchmark.md)) ha trovato regimi in cui le baseline simboliche esplodono o perdono qualità. Questo protocollo è scritto prima del run; la sezione 8 riporta lo sviluppo, fatto solo su task disgiunti da quelli di valutazione. Il report finale sarà `docs/reports/RP2-neural-repair.md`.

## 1. Che cosa dice RP1 su dove la rete può aiutare

- **Identificabilità.** Con l'obiettivo dichiarato (J = TED + λ·W) anche l'ottimo esatto (MaxSAT `optimal`) raramente è equivalente al bersaglio. Un metodo che ottimizza lo stesso J non può quindi vincere sull'equivalenza al bersaglio: RP2 confronta i metodi su J (a parità di tempo), sull'ammissibilità e sull'indebolimento W, come chiede il piano. L'equivalenza e l'accuratezza sul test sono misure secondarie.
- **Margine su J.** Dove il MaxSAT prova l'ottimo, S0 lo raggiunge in 239 unità su 260 e S1 in 192; lo scarto tipico è di un'unità di TED. Il margine c'è soprattutto dove la ricerca simbolica non finisce: k=8 (MaxSAT oltre il cap di memoria, S0 al budget in 28 unità su 30), k=4, m=12, m=24.
- Previsione dichiarata: un vantaggio di NR, se c'è, è più probabile a k=8 e m=24; altrove S0 è vicino all'ottimo.

## 2. Ipotesi e criterio (preregistrati)

- **G0 (correttezza; binario).** Con selettori one-hot la rete rilassata dà esattamente il verdetto LTLf della formula decodificata (test su configurazioni casuali di task di sviluppo); ogni candidato è decodificato e rivalutato con il valutatore e l'obiettivo di RP1.
- **H1 (vantaggio di NR).** In almeno una cella difficile (sezione 3) NR batte sia S1 sia la migliore baseline della grammatica, su entrambi gli insiemi di valutazione E1 ed E2.
- **H2 (attribuzione).** Se H1 vale, il vantaggio viene dai segnali interni della rete: NR batte anche NR-bb nella stessa cella e sugli stessi insiemi. Se NR-bb ottiene lo stesso, il vantaggio non è dovuto alla rete.

**Criterio di "NR batte il comparatore B" in una cella c su un insieme E** (unità = coppie (task, braccio) con bracci A1 e A2, 20 per cella e insieme):
- J di un'unità = J della migliore uscita ammissibile; +∞ se nessuna. Per ogni metodo, anche le baseline, si considera disponibile φ0 invariata (J = 0 quando φ0 è già ammissibile): S0 non valuta φ0 stessa, e senza questa regola NR vincerebbe in modo spurio quei casi.
- NR vince un'unità se J(NR) < J(B) − 10⁻⁹, perde se J(B) < J(NR) − 10⁻⁹; altrimenti pari.
- Condizioni, tutte richieste:
  1. vittorie > sconfitte con test del segno unilaterale p < 0,05 sulle unità non pari;
  2. quota di unità ammissibili di NR ≥ quella di B;
  3. W mediano di NR ≤ W mediano di B sulle unità in cui entrambi sono ammissibili ("senza perdere qualità sull'indebolimento").
- **Comparatori.** B = S1, e B = migliore baseline della grammatica nella cella: fra S0, S1 e MaxSAT, quella con più vittorie nei confronti appaiati con le altre due (a pari merito, J mediano più basso), scelta solo dai risultati delle baseline. ATLAS e LTL-Sketcher hanno J nello spazio tradotto su lazo, non confrontabile; si riportano su ammissibilità e accuratezza.
- **Esito positivo (piano):** H1 vale in almeno una cella difficile su E1 e su E2. Vittorie solo nelle celle facili o piccole contano come esito negativo. Esiti per cella e insieme si riportano tutti, senza correzione per confronti multipli (dichiarato); il requisito di replica su E2 fa da protezione.

## 3. Celle difficili e insiemi di valutazione

- **Regola** (`build_rep.py`, applicata solo ai risultati di RP1): una cella non piccola (piccole: k=1, m=4, P=10, L ∈ [4, 8]) è difficile se (a) S0, S1 o MaxSAT esplode in qualche braccio, oppure (b) S0 si ferma al budget in almeno 10 unità su 30, oppure (c) S1 ha J peggiore della migliore baseline della grammatica nell'unità in almeno 10 unità su 30.
- **Celle difficili risultanti:** r=4, r=5, k=4, k=8, m=12, m=24, ν=0,05, ν=0,1.
- **E1:** il benchmark congelato di RP1 (170 task, seed 7000–7009), tutte le celle, bracci A1, A2, A3. NR e NR-bb girano qui; le baseline sono quelle del run principale di RP1 (stesso budget, CPU, cap e macchina, hash `02f3ef4459467c69`).
- **E2 (replica):** seed nuovi 8000–8009, stesso generatore, solo celle difficili, bracci A1 e A2 (in RP1 A3 si comporta come A1). Qui girano nello stesso run NR, NR-bb, S0, S1 e MaxSAT.
- **Sviluppo:** seed 9000–9002 in cinque celle (base, r=4, k=4, k=8, m=24), usati solo per controllare e correggere i metodi (sezione 8). Mai usati per la valutazione.

## 4. Metodi

- **NR (repair con la rete).**
  - Spazio di edit: identico al MaxSAT di RP1 (a ogni sito una alternativa fra "lascia" e un edit singolo della grammatica dello Stage 0; edit non annidati in numero illimitato).
  - Rete: la formula srotolata sulla traccia, un livello per nodo, valori di verità [tracce, posizioni] con t-norma prodotto e ricorrenze LTLf (F e G come prodotti cumulativi all'indietro, X e WX come shift, U e R come cicli all'indietro). A ogni sito un selettore softmax mescola le colonne delle alternative. Con selettori one-hot e tracce nette i valori sono 0/1 ed esatti (G0). Per selettori soft i valori sono un rilassamento per i gradienti, non probabilità.
  - Obiettivo rilassato: costo atteso degli edit + λ·W rilassato (sulle tracce di riferimento rifiutate da φ0) + μ·errori di training, con le negative ripesate per P/N (le 5 negative pesano in totale come le positive).
  - Ricerca: Adam sui logit dei selettori, con gradienti attraverso tutti i nodi della rete. A ogni passo l'argmax e 8 configurazioni campionate sono decodificate e rivalutate in modo esatto con l'obiettivo di RP1; si tiene il J migliore. Riavvio con logit perturbati dopo 25 passi senza un argmax nuovo; finché non c'è un ammissibile, ogni riavvio raddoppia μ.
  - Rifinitura (condivisa con NR-bb): a ogni nuovo migliore, si tolgono uno alla volta gli edit (ritorno a "lascia") finché J scende restando ammissibile.
- **NR-bb (ablazione senza i segnali interni della rete).** Stessa distribuzione sui selettori, stessi candidati, rivalutazione esatta, ottimizzatore, riavvii e rifinitura; i logit sono aggiornati con un gradiente score-function (REINFORCE) calcolato solo dall'esito esatto di ciascun candidato. Nessun gradiente passa per la rete.
- **Baseline (codice di RP1 invariato):** S0, S1, MaxSAT. Il controllo "S1 con informazione identica" del piano è S1 stesso: usa la stessa grammatica, lo stesso obiettivo e un localizzatore di sensitività simbolico.
- **Iperparametri** (fissati sullo sviluppo, sezione 8): μ iniziale 1, lr 0,2, 8 campioni per passo, pazienza 25, prior di "lascia" log(n−1)+2, rumore di riavvio 1. Seed per unità: crc32 di (task, braccio).

## 5. Griglia

- E2: 8 celle × 10 task × 2 bracci × 5 metodi = 800 unità.
- E1: 17 celle × 10 task × 3 bracci × 2 metodi = 1.020 unità.
- Totale 1.820 unità, ordine E2 poi E1 (task per task). Durata attesa: circa 15 h con due worker (sezione 8).

## 6. Metriche

Per unità: stato, J, TED, W, ammissibilità, tempo del primo ammissibile e del migliore, passi, riavvii, valutazioni esatte; equivalenza al bersaglio e accuratezza sul test (secondarie). Per cella e insieme: vittorie, sconfitte e pari appaiati di NR contro S1, contro la migliore baseline e contro NR-bb; p del test del segno; quote ammissibili; W mediani.

## 7. Ambiente, budget e cap

Come RP1: 60 s per unità, cap di 2,5 GiB di RSS sull'albero di processi, 180 s di wall, due worker con `taskset` sulle CPU 2 e 4, un thread (`torch.set_num_threads(1)`, `OMP_NUM_THREADS=1`), `data/venv-rp1` (torch 2.6.0 CPU). Il budget comprende la costruzione della rete. Driver ripristinabile, JSONL append-only con fsync, heartbeat, `driver.py status`; codice con fingerprint (file di RP2 e file di RP1 usati).

```bash
data/venv-rp1/bin/python experiments/rp2_neural_repair/build_rep.py      # una volta, congela E2
setsid nohup data/venv-rp1/bin/python experiments/rp2_neural_repair/driver.py run \
  > results/rp2_neural_repair/driver.out 2>&1 < /dev/null &
data/venv-rp1/bin/python experiments/rp2_neural_repair/driver.py status
```

## 8. Sviluppo e pilota

Sviluppo su 15 task disgiunti (seed 9000–9002; celle base, r=4, k=4, k=8, m=24), bracci A1 e A2, budget di 30 s, `results/rp2_neural_repair/dev/`. S0 e S1 sono stati eseguiti una volta sugli stessi task come riferimento. Tre iterazioni, poi il disegno è stato congelato:

| Iterazione | Modifica | NR ammissibile | NR contro S0 (vinte–perse) | NR contro S1 | NR contro NR-bb |
|---|---|---|---|---|---|
| 1 | disegno iniziale (μ = 1, rifinitura per ritorno a "lascia") | 19/30 | 5–9 | 10–4 | 3–6 |
| 2 | negative ripesate per P/N; μ raddoppiato a ogni riavvio senza ammissibili | 22/30 | 2–7 | 8–1 | 5–3 |
| 3 | rifinitura estesa a ogni scambio su un sito | 22/30 | 0–9 | 7–3 | 1–6 |

(S0 e S1: 23/30 ammissibili. I confronti dell'iterazione 1 non applicano ancora la regola di φ0 disponibile a tutti; dalle iterazioni 2–3 sì.)

- L'iterazione 1 ha mostrato che S0 non valuta φ0 stessa: da qui la regola della sezione 2 (φ0 disponibile a tutti i metodi).
- L'iterazione 3 peggiora a k=8: il vicinato completo ha circa 1.700 alternative e consuma il budget. **Disegno congelato: iterazione 2.**
- Sullo sviluppo NR vince contro S1 ma perde contro S0, tranne a k=8 (vince 2 unità su 6, perde 1). La previsione dichiarata resta: se H1 vale, vale a k=8.
- Prova del worker prima del lancio (k=8|rep0, A2, 60 s): NR J = 1,0 (410 passi), NR-bb 2,0, S0 1,0, S1 1,0, MaxSAT 1,0 (`optimal`). Test: `tests/test_rp2.py`, 6 passati.
- E2 congelato: `results/rp2_neural_repair/benchmark_rep/` (80 task); la regola delle celle difficili, rieseguita, dà le 8 celle della sezione 3.
- Durata attesa: E2 circa 6 h, E1 circa 8,5 h; totale circa 15 h.
