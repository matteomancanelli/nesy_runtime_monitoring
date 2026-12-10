# CR1: rete fattorizzata vettorizzata e tempi a parità di output

Workstream CR1 del [piano di dicembre](PIANO-ATTACCO-2026-12.md). Il protocollo preregistrato è [CR1-protocol.md](CR1-protocol.md). Il run è partito l'8 dicembre alle 03:46 ed è finito il 9 dicembre alle 12:18 con `ALL_DONE`. È stato interrotto una volta da un riavvio della macchina (dalle 06:22 alle 10:57) e ripreso senza perdita di dati. Ogni numero qui sotto è rigenerato da `results/cr1_vectorized/`; nessun numero viene da report precedenti.

## In breve

- **H1 (equivalenza): passa.** La rete vettorizzata dà bit identici alla rete per modulo e a Spot su:
  - tutti i 1.202.267 prefissi di BPIC 2017;
  - 1.086.336 celle di lockstep sintetico;
  - 3.043.868 prefissi contro i riferimenti diretti.

  I test danno 187 passati. Nelle unità cronometrate non c'è alcuna discrepanza su 61.234.799 prefissi controllati.
- **H2 (prima/dopo): passa, con margine.** Su BPIC 2017 la rete vettorizzata è circa 110× più veloce a b=1, 135× a b=16 e 213× a b=128 (dettaglio nella sezione 3). L'intero log a b=128 passa da 7.602 s a 36 s.
- **H3 (rispetto a DeepDFA rilasciato): confermata come previsto.** Su BPIC (DFA con 24 stati) la rete perde in ogni regime: 9× a b=1, 11× a b=16, 22× a b=128. Sulle famiglie sintetiche, invece, vince da taglie moderate in su (`resp` n≥8, `delayG` k≥8, `delayF` k≥8–10), e DeepDFA smette di costruirsi poco dopo.
- **H4 (divario residuo con il DFA).** Dopo la vettorizzazione, a b=128 la rete è circa 245× più lenta della tabella Spot percorsa in Python, 84× del lookup batch e 22× di DeepDFA.
  - A b=1 il divario con il lookup batch è interamente numero di operazioni torch per dispatch: 119 contro 9 per cella.
  - A b=128 è per circa tre quarti lavoro aritmetico: la rete per BPIC ha 541 radici e 10.975 nonzeri, contro una tabella da 24×10.
  - Il padding (2,32× a b=128) pesa solo contro il DFA in Python, perché è comune a tutti i metodi batch.
  - La rappresentazione CSR è già la migliore delle tre provate.
  - La costruzione (7,5 s) è dominata dal grafo di progression in Python, che la vettorizzazione non tocca.

## 1. Cosa è stato fatto

- **Codice.** `src/monitors/progression/vectorized.py` (`VectorizedStructuredNet`).
  - Tutte le regole dei nodi della chiusura alla stessa profondità sono impilate in un unico strato CILP.
  - Tutti i moduli di riattivazione sono impilati in un unico strato.
  - I prodotti sono `torch.addmm` su matrici sparse CSR, in layout (feature, batch). La chiusura è riordinata per (profondità, tipo), così le teste di ogni livello sono una fetta contigua.
  - Le pre-attivazioni sono interi o semi-interi esatti, quindi i bit coincidono con la rete per modulo.
  - Due ablazioni di rappresentazione: ELL (padding per forma) e densa.
  - Lo stesso codice gira su CUDA; i test di lockstep passano anche su GPU, ma i tempi GPU sono di CR3.
- **Test.** `tests/test_progression_vectorized.py`, 121 test: identità dei pesi impilati, lockstep su CPU e CUDA con ogni backend, e i test comportamentali dei due file originali rieseguiti sulla rete vettorizzata.
- **Harness.** `experiments/cr1_vectorized/` (`driver.py`, `worker.py`, `methods.py`, `derive.py`, `run_overnight.sh`): un processo nuovo per unità, `taskset -c 2`, 1 thread, cap RSS di 2,5 GiB, JSONL con fsync, ripresa, controllo dell'impronta e heartbeat (protocollo, sezione 7).

## 2. H1: equivalenza

Fonte: `results/cr1_vectorized/derived/gate_summary.json`, `raw/gate.jsonl` e l'unità `gate_bpic_full` in `raw/bpic.jsonl`.

| Controllo | Ampiezza | Discrepanze |
|---|---|---|
| pytest (vectorized, structured, root_factorization) | 187 test | 0 falliti |
| Lockstep vecchia rete contro vettorizzata, stato, `sat`, `vio`, `last` a ogni cella, backend csr/ell/dense | 1.086.336 celle (formule P1, `resp` 2–32, `delayG` 1–32, `delayF` 1–11, 2.048 tracce BPIC) | 0 |
| Bit vettorizzati contro i riferimenti diretti (Spot e valutatori di famiglia) | 3.043.868 prefissi | 0 |
| BPIC completo: csr/ell/dense contro Spot e contro i bit di `root_old` | 1.202.267 prefissi, 31.509 tracce | 0 (anche `root_old` contro Spot: 0) |
| Output delle unità cronometrate contro il riferimento | 61.234.799 prefissi | 0 |

## 3. H2 e H3: BPIC 2017

Modello Winkler `bpic2017_loan__i0.75__s0.8`: 478 vincoli; la rete ha 541 radici, una chiusura di 974 nodi, 10.975 nonzeri e 10 livelli; il DFA Spot minimo ha 24 stati su 10 lettere. Fonte: `derived/bpic_cells.csv`.

Le tabelle sotto danno il costo per traccia in ms, modalità *prefix* (verdetto *se finisse ora* a ogni prefisso, restituito), primo replay, mediana sulle ripetizioni.

| K | b | DFA (tabella, Python) | DFA_batch (gather) | DeepDFA | root_old (prima) | **root_vec (dopo)** |
|---|---|---:|---:|---:|---:|---:|
| 1.000 | 1 | 0,0077 | 0,50 | 1,62 | 1.678 | **15,1** |
| 1.000 | 16 | 0,0044 | 0,065 | 0,231 | 327 | **2,43** |
| 1.000 | 128 | 0,0047 | 0,0144 | 0,0545 | 239 | **1,13** |
| 31.509 | 1 | 0,0075 | 0,49 | 1,65 | (17,5 h stimate, non eseguito) | **15,1** |
| 31.509 | 16 | 0,0043 | 0,063 | 0,222 | (3,1 h stimate) | **2,43** |
| 31.509 | 128 | 0,0046 | 0,0135 | 0,0505 | 241 | **1,13** |

Altre misure:
- **Modalità *final*.** Le stesse colonne entro pochi punti percentuali: a K=31.509, b=128, `root_vec` 1,15 ms e DeepDFA 0,051 ms.
- **Replay a regime.** Coincide con il primo replay entro pochi punti percentuali per K ≥ 100; per esempio, a K=31.509 e b=128, `root_vec` 1,129 ms.
- **K=1.** Le celle sono identiche per ogni b, perché c'è una sola traccia. Includono l'overhead della prima chiamata: `root_vec` circa 12 ms, `root_old` circa 1.200–1.340 ms.
- **Costruzione**, mediana.
  - DFA 0,079 s (di cui Spot 0,07 s) e DeepDFA 0,103 s.
  - `root_old` 7,51 s e `root_vec` 7,46 s. In entrambe il grafo di progression in Python costa 7,38 s; la rete costa 0,12 s nella versione per modulo e 0,08 s in quella vettorizzata.
- **End-to-end sull'intero log a b=128** (costruzione + replay):
  - DFA 0,23 s, DFA_batch 0,50 s, DeepDFA 1,7 s;
  - `root_vec` 43 s, di cui 36 s di replay;
  - `root_old` 7.610 s.
- **Memoria.** RSS di picco sotto 580 MiB per tutti i metodi. La rete per modulo occupa 25,3 MB di parametri, quella vettorizzata in CSR 0,19 MB; la tabella occupa 1 KB e DeepDFA 23 KB.

**Prima e dopo.** Rapporto `root_old`/`root_vec` per traccia: 111× a b=1 e K=1.000, 135× a b=16 e K=1.000, 213× a b=128 su tutto il log. Il riferimento `root_old` sull'intero log (b=128) è il run da 7.602 s in 25 segmenti, con 0 discrepanze contro Spot.

**Rispetto a DeepDFA.** `root_vec`/DeepDFA vale 9,2× a b=1, 10,9× a b=16 e 22,4× a b=128 (K=31.509). La previsione del protocollo era circa 10× a b=1 e circa 30× a b=128.

## 4. H2 e H3: famiglie sintetiche

Tracce di lunghezza 32 (le famiglie di WS-A), 5 ripetizioni. Fonte: `derived/syn_cells.csv` e `derived/syn_compare.csv`.

**Prima e dopo** (rapporto `root_old`/`root_vec` a regime, *prefix*, b=128):

| Famiglia | Taglie | Rapporto |
|---|---|---|
| `resp` | 2 → 32 | da 2,9× a 44× |
| `delayG` | 1 → 32 | da 2,1× a 12× |
| `delayF` | 1 → 11 | da 1,7× a 422× |

`root_vec` vince contro `root_old` in tutte le celle comparabili: 150 su 150 a regime; le altre sono `root_old` non eseguito.

**Rispetto a DeepDFA** (rapporto DeepDFA/`root_vec` a regime, *prefix*; un valore sopra 1 vuol dire che la rete vince):

| Famiglia, taglia | b=1 | b=16 | b=128 |
|---|---:|---:|---:|
| `resp` 6 | 0,84 | 0,91 | 1,29 |
| `resp` 8 | 10,6 | 11,7 | 41 |
| `resp` 10 | 259 | 307 | 688 |
| `delayG` 8 | 1,8 | 4,1 | 29 |
| `delayG` 12 | 745 | 1.899 | (DeepDFA oltre il cap) |
| `delayF` 8 | 0,55 | 1,25 | 6,8 |
| `delayF` 10 | 8,2 | 22 | 52 |

- **Taglie piccole.** DeepDFA vince, da 3 a 8 volte: `resp` 2–4, `delayG` 1–4, `delayF` 1–6.
- **Dove DeepDFA smette di funzionare.**
  - Non si costruisce oltre `resp` 10, dove Spot va in `bad_alloc` a n=16 con il cap `RLIMIT_AS` di WS-A.
  - Su `delayG` supera il cap a k=12 per b=128 e fallisce l'allocazione a k=16.
  - Su `delayF` 13 la costruzione supera i 900 s.
- **La rete** si costruisce in meno di 0,5 s fino a `resp` 32 e `delayG` 32.
- **Il controcaso `delayF`.** La costruzione della rete cresce come 2^k: 95 s a k=10, 228 s a k=11, 384 s a k=12, 712 s a k=13, oltre 900 s a k=14. Spot resta sotto 0,3 s.

**Rispetto alla tabella Spot.** Nel replay la rete perde in ogni cella sintetica in cui il DFA si costruisce: 0 vittorie su 126 confronti con regime misurato, sia contro DFA sia contro DFA_batch. Il DFA non si costruisce a `resp` ≥ 16 e a `delayG` ≥ 24. Il confronto end-to-end con la costruzione e il crossover sono di CR2.

## 5. Mappa dei regimi

Fonte: `derived/regime_map.csv`, una riga per regime e confronto. L'etichetta usa la sovrapposizione degli intervalli min–max sulle ripetizioni, oppure una banda di 1,1× quando c'è una sola ripetizione.

| Avversario di `root_vec` | BPIC, tutti i regimi (b ∈ {1, 16, 128}, K ∈ {1, …, 31.509}, entrambe le modalità) | Sintetiche, replay |
|---|---|---|
| `root_old` (prima) | **vince** in tutti i regimi a regime (10/10) e end-to-end (16 vittorie, 1 pareggio a K=1) | **vince** 150/150 |
| DFA (Spot + Python) | **perde** in tutti i regimi, anche end-to-end (30/30) | **perde** ovunque il DFA si costruisca; da solo oltre `resp` 10 e `delayG` 21 |
| DFA_batch (gather) | **perde** in tutti i regimi (30/30 end-to-end) | come sopra |
| DeepDFA rilasciato | **perde** in tutti i regimi (30/30 end-to-end) | **perde** a taglie piccole (≤ 4–6), **vince** da `resp` 8, `delayG` 8, `delayF` 8–10; da solo dove DeepDFA non si costruisce |
| ablazioni `root_vec_ell` / `root_vec_dense` | CSR vince in 3/3 + 3/3 | — |

## 6. H4: da dove viene il divario residuo

Si misura sul replay BPIC a K=31.509. Fonti: `raw/ablation.jsonl` (unità `breakdown`, per cella e con op count dal profiler) e `derived/bpic_cells.csv`.

**Quanto resta.**

| | b=1 | b=128 |
|---|---:|---:|
| `root_vec` contro DFA in Python | ~2.000× | 245× |
| `root_vec` contro DFA_batch | ~31× | 84× |
| `root_vec` contro DeepDFA | 9,2× | 22× |
| *Prima della vettorizzazione* (`root_old` contro DeepDFA) | ~1.040× (K=1.000) | ~4.800× |

**Perché resta.**

1. **Dispatch.** Costo per cella di un batch (`breakdown`):

   | | b=1 | b=16 | b=128 |
   |---|---:|---:|---:|
   | `root_vec` | 0,385 ms (119 operazioni torch) | 0,494 ms | 1,36 ms |
   | DFA_batch | 0,0123 ms (9 operazioni) | 0,013 ms | 0,014 ms |

   - **A b=1.** Il rapporto di circa 31× si scompone in 13× più operazioni per circa 2,3× il costo medio per operazione: ~3,2 µs contro ~1,4 µs. A b=1 il divario con il lookup batch è quindi tutto dispatch e kernel minuscoli.
2. **Lavoro aritmetico.**
   - Da b=1 a b=128 il costo per cella della rete cresce di 0,97 ms, mentre quello di DFA_batch resta piatto. A b=128 circa il 72% del tempo è lavoro proporzionale al batch e il 28% dispatch fisso.
   - Ripartizione a b=128: livelli di valutazione 0,67 ms (49%), riattivazione 0,48 ms (35%), bit `last` 0,15 ms (11%), clamp ed etichetta 0,06 ms.
   - La causa è la dimensione dell'oggetto. La rete del modello BPIC ha 541 radici, 974 nodi di chiusura, 3.503 unità nascoste e 10.975 nonzeri; il DFA minimo ha 24 stati.
   - DeepDFA fa per cella un prodotto b×24×24, circa 74 mila moltiplicazioni a b=128. La rete fa circa (10.975 + 3.503)×128, cioè 1,85 milioni di operazioni elementari: circa 25× tanto, in linea con il rapporto misurato di 22×.
   - Su BPIC, quindi, la rappresentazione fattorizzata è molto più grande del DFA globale, che è minuscolo. Questo è un fatto del modello: la fattorizzazione paga quando il DFA globale esplode (sezione 4 e CR2), non qui.
3. **Padding.** Celle elaborate su celle offerte: 1,76 a b=16 e 2,32 a b=128, uguale per tutti i metodi batch (DFA_batch, DeepDFA, `root_vec`); è 1,00 per il DFA in Python, che si ferma alla lunghezza di ogni traccia. Spiega un fattore 2,3 del divario contro il DFA in Python e nulla contro gli altri metodi batch.
4. **Rappresentazione degli strati.** Ablazioni a K=1.000 (*prefix*, primo replay, ms per traccia):

   | | b=1 | b=16 | b=128 |
   |---|---:|---:|---:|
   | CSR | 15,1 | 2,43 | 1,13 |
   | ELL | 26,5 | 4,98 | 2,17 |
   | Densa | 23,4 | 7,42 | 8,27 |

   La CSR è la migliore in ogni b, quindi il divario non viene dal formato di memoria.
5. **Costruzione.** Su BPIC sono 7,46 s, di cui 7,38 s per il grafo di progression in Python (radici e transizioni locali per enumerazione delle osservazioni) e 0,08 s per la rete. La vettorizzazione non la tocca, e domina l'end-to-end fino a circa 6.600 tracce a b=128.

Il divario con DeepDFA e con il lookup batch su BPIC è dunque attribuibile all'implementazione PyTorch per cella (dispatch, a b piccolo) e alla dimensione della rete del modello (aritmetica, a b grande). Non è attribuibile al formato degli strati né al padding. Ridurre il dispatch, per esempio fondendo i livelli o con `torch.compile`, sarebbe un'ottimizzazione asimmetrica del nostro metodo e non è stata fatta.

## 7. Caveat

- **Solo CPU.** Nessuna affermazione sulla GPU: i test CUDA verificano l'equivalenza, non i tempi. La GPU è di CR3.
- **Orologio di WSL.**
  - 35 unità BPIC e 45 sintetiche sono state rieseguite una volta per deriva fra orologio di parete e monotono oltre 5 s; i segmenti BPIC rifatti sono stati 0.
  - I tempi usano l'orologio monotono, lo stesso per tutti i metodi, ma il rumore di WSL c'è.
  - Un riavvio della macchina alle 06:22 ha interrotto un'unità sintetica, rieseguita alla ripresa con la stessa impronta.
- **Celle `root_old` limitate.** Lista esplicita del protocollo: il prima/dopo a K ≥ 10⁴ esiste solo a b=128. Le altre celle sono `not_run` con la stima (fino a 17,5 h).
- **Celle sintetiche piccole.** Misurano una sola chiamata con b tracce di lunghezza 32: a b=1 è una traccia, quindi più rumorosa. Il costo per traccia si legge meglio a b=128.
- **DeepDFA vicino al cap.** La cella `delayG` 16 di DeepDFA è registrata come `error`, ma è un'allocazione fallita di PyTorch: va letta come cap. Alcune celle b=128 di DeepDFA sono `cap` per la regola di fattibilità del working set (protocollo di WS-A).
- **Cap di Spot in CR1.** Spot girava con `RLIMIT_AS` 2,5 GiB e 180 s, i valori congelati di WS-A. Il muro di `resp` a n=16 dipende da questo cap. CR2 usa per tutti il criterio RSS e lo misura apposta.
- **Lydia** non entra in CR1, dove si misura il costo di monitoraggio; è in CR2.
- **Il DFA in Python** è il metodo più veloce su BPIC in ogni regime. Il lookup batch in torch paga il dispatch per cella e resta più lento del ciclo Python fino a b=128.

## 8. Percorsi

- **Dati grezzi**, JSONL append-only con impronta per record: `results/cr1_vectorized/raw/{gate,bpic,syn,ablation,segments,discrepancies}.jsonl`.
- **Tabelle derivate:** `results/cr1_vectorized/derived/{gate_summary.json,bpic_cells.csv,bpic_compare.csv,syn_cells.csv,syn_compare.csv,regime_map.csv}`, generate da `experiments/cr1_vectorized/derive.py`.
- **Bit di riferimento:** `results/cr1_vectorized/ref/`, cioè Spot *stop-now* su tutti i prefissi BPIC e i bit di `root_old` per segmento.
- **Manifest dei run** (versioni, impronta, protocollo): `results/cr1_vectorized/manifests/`.
- **Log:** `results/cr1_vectorized/driver.log`.

## 9. Cosa sblocca

Il gate di equivalenza è passato, quindi CR2 e CR3 possono usare la rete vettorizzata. CR2 è stato accodato su richiesta dell'autore ed è partito automaticamente il 9 dicembre alle 12:19 (protocollo in [CR2-protocol.md](CR2-protocol.md)).
