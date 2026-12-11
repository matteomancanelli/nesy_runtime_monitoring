# RP1: benchmark di repair senza rete

Workstream RP1 del [piano di dicembre](PIANO-ATTACCO-2026-12.md). Il protocollo è [RP1-protocol.md](RP1-protocol.md), scritto prima del run; la sezione 9 documenta i tre piloti e la sezione 10 la fase di sensibilità, dichiarata dopo il run principale e prima di eseguirla. Il run principale è partito il 10 dicembre alle 08:37 ed è finito alle 20:01 con `ALL_DONE`, senza interruzioni. Ogni numero qui sotto è rigenerato da `results/rp1_repair/` e `results/rp1_repair_sens/`.

## In breve

- **G0 (correttezza dell'impianto): passa.** I 4 test di `tests/test_rp1.py` passano: i tre valutatori concordano, il campionamento resta nel linguaggio, MaxSAT e S0 concordano sull'ottimo. Nel run: 3.570 unità, 0 `error`, 0 `timeout`, nessun processo residuo.
- **H1 (soli positivi: il bersaglio non è identificato): confermata, ed è il risultato principale.**
  - Alla cella base, braccio A1: successo sull'obiettivo 100% per S0, S1 e MaxSAT; equivalenza al bersaglio 10%, 20% e 10%.
  - Su tutte le celle, A1: successo 99%, 97% e 91%; equivalenza 8%, 7% e 8%.
  - Le riparazioni trovate sono a TED mediana 1 da φ0, contro 8 del bersaglio, e hanno J pari a circa un terzo di J(φ*). L'obiettivo dichiarato premia quindi una riparazione più piccola e diversa dal bersaglio.
  - Il fenomeno non è solo di A1: anche con le 5 negative (A2), fra le unità con successo sull'obiettivo, quelle non equivalenti al bersaglio sono 79 su 104 (S0), 87 su 122 (S1) e 89 su 110 (MaxSAT).
- **H2 (poche negative esperte): confermata per quattro metodi su cinque; la parte sui rafforzamenti no.**
  - A parità di tracce, A2 recupera il bersaglio più spesso di A3: S0 15% contro 8% (coppie discordanti 11 a 0, test del segno p = 0,001), S1 21% contro 8% (21 a 0), MaxSAT 14% contro 8% (14 a 3, p = 0,013), LTL-Sketcher 21% contro 6% (26 a 1). ATLAS no: 4% contro 5% (1 a 3).
  - L'accuratezza mediana sul test sale da 0,74–0,90 (A3) a 0,95–1,00 (A2), quasi tutta dal TNR.
  - Il guadagno non è sistematicamente maggiore quando le revisioni includono rafforzamenti: lo è solo per S1.
  - Costo delle negative: l'ammissibilità scende (S0 da 100% a 61%, ATLAS da 64% a 16%).
- **H3 (enumeratori): in parte.** Il tempo al primo ammissibile non peggiora mai (mediana ≤ 0,01 s in ogni cella: basta un edit). Peggiora invece la capacità di esaurire lo spazio: S0 si ferma al budget in 0/30 unità alla base, 13/30 a k=4, 28/30 a k=8, 10/30 a m=12 e 19/30 a m=24. L'equivalenza non cala con m né con k; con r cala in modo irregolare (S0: 23%, 10%, 13%, 0%, 10% per r = 1…5), e allo stesso modo per tutti i metodi, non solo per S0.
- **H4 (MaxSAT diretto): smentita, salvo k=8.** A k=8 la codifica supera il cap di memoria in 27 unità su 30. A P=200, L ∈ [16, 32] e m=24 il MaxSAT restituisce invece un ammissibile nel 93%, 90% e 100% delle unità. Cala la prova di ottimalità: `optimal` in 16/30 unità alla base, 8/30 a k=4, 11/30 a r=5 e a m=12.
- **H5 (strumenti rilasciati su lazo): confermata per i muri di ATLAS, smentita sul rumore per ATLAS.**
  - ATLAS si ferma (nessun ammissibile, quasi sempre per il cap di memoria) a k=4 (30/30 `cap`), k=8, L ∈ [16, 32] e, non previsto, a P=200 e m=24. ATLAS lavora vicino a 2,5 GiB già alla cella base.
  - LTL-Sketcher è rapido (mediana per cella 2–20 s al risultato, 47 s a P=200). In A1 le sue completazioni non sono banali ma deboli: equivalenza 5%, TNR mediano 0,62.
  - Rumore: LTL-Sketcher risponde UNSAT (18 unità su 30 per livello di rumore), ATLAS invece restituisce una formula in 18 unità su 30, con accuratezza mediana 0,5 e mai equivalente.
  - Con le impostazioni rilasciate, LTL-Sketcher non trova nulla a k=4 e k=8. Il motivo è il limite di dimensione di default (30 nodi), più piccolo dello sketch stesso. Con il limite alzato a 200 nodi (sensibilità, sezione 7) trova un ammissibile in 28 unità su 30 a k=4 e 30 su 30 a k=8, ma il bersaglio solo in 2 e 4: il suo muro a k ≥ 4 è di configurazione, la perdita di qualità no.
  - Allargare lo scope di ATLAS fino a contenere il bersaglio non cambia i suoi esiti (sezione 7).
- **Criterio del piano (mappa dei regimi): soddisfatto.** Ogni baseline esplode o perde qualità in qualche cella. Con la regola dichiarata, solo 8 combinazioni (cella, braccio, metodo) su 255 sono `ok`, tutte in A2. La perdita di qualità viene però quasi tutta dall'equivalenza al bersaglio, non dall'accuratezza: in A2 S0 e S1 hanno accuratezza mediana ≥ 0,9 in tutte le 17 celle.

## 1. Cosa è stato fatto

- **Codice:** `experiments/rp1_repair/`.
  - `core.py` (formule, TED, generatore di revisioni, traduzione su lazo, valutatori), `data.py` (DFA di Spot, campionamento uniforme, equivalenze), `tasks.py`, `search.py` (S0, S1), `maxsmt.py` (codifica WCNF e Open-WBO), `tools.py` (ATLAS, LTL-Sketcher), `score.py`, `worker.py`, `driver.py`, `derive.py`, `build_benchmark.py`, `sens.py`.
  - Fingerprint del run principale: `02f3ef4459467c69` (invariato per tutto il run). Fase di sensibilità: `78b1f98b7d3fd835`.
- **Benchmark congelato:** `results/rp1_repair/benchmark/tasks.jsonl`, 170 task (17 celle × 10 seed, 7000–7009, appaiati lungo gli assi), identici a quelli dei piloti.
- **Griglia:** 17 celle × 10 task × 3 bracci × 7 metodi = 3.570 unità. Budget di 60 s per unità, cap di 2,5 GiB di RSS sull'albero di processi, cap di wall di 180 s, due worker su CPU 2 e 4.
- **Distribuzione dei tipi di revisione** (340 revisioni in 170 task): eccezione con atomo nuovo 102, eliminazione 99, alternativa 84, inserimento 74, finestra 26, rilassamento di chain response 5. Il rilassamento è raro perché richiede un chain response in φ0. 85 task contengono almeno un rafforzamento (inserimento o response entro 3 passi).

## 2. Esiti per metodo

Stati sulle 510 unità di ciascun metodo (run principale):

| Metodo | Stati |
|---|---|
| S0 | 432 `exhausted`, 78 `budget` |
| S1 | 412 `budget`, 98 `exhausted` |
| MaxSAT | 260 `optimal`, 219 `budget`, 27 `cap`, 4 `exhausted` |
| ATLAS | 252 `found`, 107 `budget`, 151 `cap` |
| LTL-Sketcher | 357 `found`, 106 `exhausted`, 47 `budget` |

`exhausted` per S0 e S1 vuol dire spazio esplorato per intero (con o senza ammissibile); `budget` vuol dire ricerca interrotta, con o senza un ammissibile già trovato (S1 e MaxSAT sono anytime).

Su tutte le celle, per braccio (ammissibile / successo sull'obiettivo / equivalenza al bersaglio / accuratezza mediana sul test fra le uscite):

| Metodo | A1 | A2 | A3 |
|---|---|---|---|
| S0 | 100% / 99% / 8% / 0,90 | 61% / 61% / 15% / 0,99 | 100% / 99% / 8% / 0,90 |
| S1 | 100% / 97% / 7% / 0,88 | 75% / 72% / 21% / 0,99 | 100% / 97% / 8% / 0,89 |
| MaxSAT | 95% / 91% / 8% / 0,88 | 80% / 65% / 14% / 0,97 | 95% / 92% / 8% / 0,88 |
| ATLAS | 67% / 38% / 5% / 0,73 | 16% / 11% / 4% / 0,95 | 64% / 34% / 5% / 0,74 |
| LTL-Sketcher | 80% / 59% / 5% / 0,81 | 50% / 36% / 21% / 1,00 | 80% / 56% / 6% / 0,77 |
| φ0 invariata | 6% / 6% / 0% / 0,69 | 1% / 1% / 0% / 0,69 | 6% / 6% / 0% / 0,69 |
| `true` | 100% / 6% / 0% / 0,50 | 0% / 0% / 0% / 0,50 | 100% / 6% / 0% / 0,50 |

- φ0 è già coerente con le positive solo nel 6% dei task: quasi tutti i task richiedono davvero un repair.
- Per ATLAS e LTL-Sketcher J e TED sono calcolati nello spazio tradotto su lazo (sezione 4 del protocollo), quindi i loro J non sono confrontabili uno a uno con quelli di S0, S1 e MaxSAT; ammissibilità, equivalenza e accuratezza sì.

## 3. H1: l'obiettivo non identifica il bersaglio

Braccio A1, unità ammissibili, mediane su tutte le celle:

| Metodo | unità | TED(φ0, φ') | TED(φ0, φ*) | W | J/J(φ*) | TPR test | TNR test |
|---|---:|---:|---:|---:|---:|---:|---:|
| S0 | 170 | 1 | 8 | 0,15 | 0,33 | 1,00 | 0,82 |
| S1 | 170 | 1 | 8 | 0,17 | 0,35 | 1,00 | 0,78 |
| MaxSAT | 161 | 1 | 8 | 0,18 | 0,37 | 1,00 | 0,78 |
| ATLAS | 114 | 10 | 12 | 0,23 | 0,87 | 1,00 | 0,51 |
| LTL-Sketcher | 136 | 10 | 12 | 0,22 | 0,82 | 1,00 | 0,62 |

- Le positive violano di solito un solo vincolo di φ0, e un solo edit che lo indebolisce basta a renderle tutte accettate. Il bersaglio, che contiene anche le altre revisioni (in particolare i rafforzamenti, che le positive non possono rivelare), costa circa tre volte di più.
- Nella cella r=1 (una sola revisione) l'equivalenza dipende dal tipo: le eliminazioni sono recuperate da tutti i metodi (2 task su 2), le eccezioni con atomo nuovo, le alternative, le finestre e gli inserimenti mai in A1 (0 su 8). Con le negative, S0, S1 e MaxSAT recuperano in più una alternativa su 3, LTL-Sketcher due alternative e un'eccezione.
- In totale almeno un metodo recupera il bersaglio, in qualche braccio, in 63 task su 170.
- **Conseguenza per l'impianto** (osservazione, non ipotesi dichiarata): con questo obiettivo, anche un ottimizzatore esatto (MaxSAT `optimal`) non recupera il bersaglio. L'equivalenza a φ* misura quindi l'identificabilità del task più che la qualità della ricerca. Il successo sull'obiettivo e l'accuratezza sul test sono le misure che separano i metodi.

## 4. H2: negative esperte contro positive in più

Coppie appaiate A2/A3 (stesso task, stesso metodo), su tutte le celle (170 coppie per metodo):

| Metodo | equivalenza A2 | equivalenza A3 | solo A2 / solo A3 | p (segno) | acc. A2 | acc. A3 | TNR A2 | TNR A3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S0 | 15% | 8% | 11 / 0 | 0,001 | 0,99 | 0,90 | 1,00 | 0,83 |
| S1 | 21% | 8% | 21 / 0 | < 10⁻⁶ | 0,99 | 0,89 | 1,00 | 0,78 |
| MaxSAT | 14% | 8% | 14 / 3 | 0,013 | 0,97 | 0,88 | 0,98 | 0,78 |
| ATLAS | 4% | 5% | 1 / 3 | 0,62 | 0,95 | 0,74 | 1,00 | 0,52 |
| LTL-Sketcher | 21% | 6% | 26 / 1 | < 10⁻⁶ | 1,00 | 0,77 | 1,00 | 0,54 |

Le accuratezze di A2 sono calcolate sulle unità con un'uscita, che in A2 sono meno (la colonna "ammissibile" della sezione 2).

Per presenza di un rafforzamento nel bersaglio (equivalenza A1 → A3 → A2, 85 task per gruppo):

| Metodo | senza rafforzamento | con rafforzamento |
|---|---|---|
| S0 | 8% → 8% → 14% | 8% → 8% → 15% |
| S1 | 11% → 12% → 21% | 4% → 5% → 20% |
| MaxSAT | 7% → 8% → 19% | 8% → 7% → 9% |
| ATLAS | 8% → 8% → 6% | 2% → 2% → 2% |
| LTL-Sketcher | 9% → 12% → 31% | 1% → 1% → 12% |

- Le 5 positive in più (A3) non cambiano quasi nulla rispetto ad A1; le 5 negative sì.
- L'effetto maggiore sui rafforzamenti, previsto da H2, si vede solo per S1. Per MaxSAT e LTL-Sketcher il guadagno è maggiore senza rafforzamenti.
- ATLAS non beneficia delle negative perché con loro diventa raramente ammissibile entro il budget e il cap (16%).

## 5. H3 e H4: ricerca enumerativa e MaxSAT

Per cella (tutti i bracci, 30 unità per metodo): stati, quota ammissibile, equivalenza.

| Cella | S0 | S1 | MaxSAT |
|---|---|---|---|
| base | 30 exh; 83%; 10% | 24 bud, 6 exh; 93%; 23% | 16 opt, 14 bud; 93%; 17% |
| r=1 | 24 exh, 6 bud; 93%; 23% | 29 bud, 1 exh; 97%; 23% | 18 opt, 12 bud; 93%; 23% |
| r=3 | 30 exh; 83%; 13% | 24 bud, 6 exh; 87%; 13% | 16 opt, 14 bud; 97%; 13% |
| r=4 | 30 exh; 80%; 0% | 19 bud, 11 exh; 87%; 0% | 12 opt, 18 bud; 97%; 0% |
| r=5 | 30 exh; 80%; 10% | 19 bud, 11 exh; 80%; 10% | 11 opt, 19 bud; 97%; 10% |
| k=1 | 30 exh; 73%; 0% | 17 bud, 13 exh; 83%; 0% | 26 opt, 4 exh; 87%; 3% |
| k=4 | 17 exh, 13 bud; 90%; 0% | 28 bud, 2 exh; 97%; 3% | 8 opt, 22 bud; 93%; 3% |
| k=8 | 28 bud, 2 exh; 100%; 23% | 30 bud; 97%; 27% | **27 cap**, 3 opt; 10%; 0% |
| m=4 | 30 exh; 90%; 7% | 22 bud, 8 exh; 93%; 3% | 22 opt, 8 bud; 93%; 3% |
| m=12 | 20 exh, 10 bud; 87%; 10% | 29 bud, 1 exh; 90%; 13% | 11 opt, 19 bud; 97%; 7% |
| m=24 | 11 exh, 19 bud; 90%; 13% | 30 bud; 93%; 13% | 17 opt, 13 bud; 100%; 13% |
| P=10 | 30 exh; 97%; 3% | 26 bud, 4 exh; 100%; 10% | 18 opt, 12 bud; 100%; 0% |
| P=200 | 30 exh; 83%; 17% | 27 bud, 3 exh; 90%; 17% | 14 opt, 16 bud; 93%; 17% |
| L=[4, 8] | 30 exh; 90%; 23% | 23 bud, 7 exh; 97%; 23% | 18 opt, 12 bud; 100%; 37% |
| L=[16, 32] | 28 exh, 2 bud; 93%; 3% | 25 bud, 5 exh; 93%; 7% | 19 opt, 11 bud; 90%; 0% |
| ν=0,05 | 30 exh; 83%; 10% | 20 bud, 10 exh; 93%; 10% | 15 opt, 15 bud; 93%; 10% |
| ν=0,1 | 30 exh; 83%; 10% | 20 bud, 10 exh; 90%; 7% | 16 opt, 14 bud; 93%; 10% |

- **H3.**
  - Il tempo al primo ammissibile di S0 e S1 è ≤ 0,01 s (mediana) in ogni cella: la previsione di un peggioramento con m e k è smentita, perché il primo ammissibile è quasi sempre a un edit.
  - Cresce invece con k e m la parte di spazio che S0 non riesce a esaurire nel budget (colonna `bud`), come previsto.
  - Le unità non ammissibili di S0 sono quasi tutte in A2: la profondità ≤ 2 non basta a soddisfare anche le negative (S0 ammissibile nel 61% delle unità A2). Nelle celle r=4, r=5 e k=1 S0 non trova un ammissibile in metà dei task di A2 (`no_feasible` nella mappa).
  - L'equivalenza cala con r in modo irregolare e per tutti i metodi; non è un limite specifico della profondità di S0.
- **H4.** Il MaxSAT si ferma per memoria solo a k=8, durante la codifica. Dove si ferma per budget ha quasi sempre già un ammissibile (Open-WBO in linear search migliora una soluzione esistente). La prova di ottimalità diventa rara con r, k e m.
- **Tempo al primo ammissibile del MaxSAT: non misurato.** Open-WBO scrive su una pipe con buffer, quindi le righe `o` arrivano tutte all'uscita del processo (in ogni unità la prima arriva entro 0,5 s dalla fine, mediana 0,02 s). Il campo `first_feasible_s` del MaxSAT va letto come tempo di fine, non di primo ammissibile.

## 6. H5: strumenti rilasciati su lazo

Run principale (configurazione rilasciata), per cella, tutti i bracci (30 unità per metodo):

| Cella | ATLAS | LTL-Sketcher |
|---|---|---|
| base | 19 found, 8 bud, 3 cap; 63%; 10% | 27 found, 2 bud, 1 exh; 90%; 23% |
| r=1 | 18 found, 9 bud, 3 cap; 60%; 13% | 26 found, 3 exh, 1 bud; 87%; 30% |
| r=3 | 22 found, 5 bud, 3 cap; 73%; 10% | 24 found, 3 bud, 3 exh; 80%; 17% |
| r=4 | 20 found, 7 bud, 3 cap; 67%; 0% | 25 found, 4 bud, 1 exh; 83%; 0% |
| r=5 | 20 found, 7 bud, 3 cap; 67%; 7% | 25 found, 4 bud, 1 exh; 83%; 3% |
| k=1 | 26 found, 3 bud, 1 cap; 83%; 3% | 26 found, 4 bud; 87%; 10% |
| k=4 | **30 cap**; 0% | **27 exh**, 2 found, 1 bud; 7%; 0% |
| k=8 | **18 cap, 12 bud**; 0% | **30 exh**; 0% |
| m=4 | 23 found, 5 bud, 2 cap; 77%; 10% | 29 found, 1 bud; 97%; 17% |
| m=12 | 17 found, 6 bud, 7 cap; 57%; 10% | 22 found, 5 bud, 3 exh; 73%; 10% |
| m=24 | **28 cap**, 2 found; 7%; 0% | 25 found, 5 bud; 83%; 10% |
| P=10 | 27 found, 3 bud; 90%; 10% | 30 found; 100%; 13% |
| P=200 | **24 cap, 6 bud**; 0% | 25 found, 5 bud; 83%; 17% |
| L=[4, 8] | 22 found, 8 bud; 70%; 10% | 29 found, 1 exh; 97%; 27% |
| L=[16, 32] | **20 cap, 10 bud**; 0% | 26 found, 4 bud; 87%; 10% |
| ν=0,05 | 18 found, 9 bud, 3 cap; 60%; 0% | **18 exh**, 8 found, 4 bud; 27%; 0% |
| ν=0,1 | 18 found, 9 bud, 3 cap; 60%; 0% | **18 exh**, 8 found, 4 bud; 27%; 0% |

(stati; quota ammissibile; equivalenza al bersaglio)

- **ATLAS.** I muri previsti (k ≥ 4, L ∈ [16, 32]) ci sono, e ce ne sono due non previsti (P=200, m=24). Sono quasi tutti di memoria: la maggior parte della memoria è il processo `open-wbo` che ATLAS lancia, non la JVM (protocollo, sezione 9). Con il rumore ATLAS non si ferma: restituisce formule con accuratezza mediana 0,5, mai equivalenti al bersaglio.
- **LTL-Sketcher.** Con il rumore il controllo di esistenza del tool è UNSAT (nessuna tolleranza), come previsto. Le 8 unità `found` per livello di rumore hanno accuratezza mediana 0,5. Il tempo al risultato cresce con il campione (mediana 2,0 s a P=10, 10,2 s alla base, 46,8 s a P=200) e con la lunghezza delle tracce (32 s a L ∈ [16, 32]).
- **Il muro di LTL-Sketcher a k ≥ 4 è il limite di configurazione `maximumSize = 30`**, non l'assenza di una soluzione: a mano il controllo di esistenza dà SAT, ma lo sketch tradotto ha già 40–93 nodi. Con il limite alzato il muro sparisce (sezione 7).

## 7. Sensibilità: impostazioni più favorevoli agli strumenti su lazo

Fase dichiarata nel protocollo (sezione 10) dopo il run principale e prima di eseguirla: 432 unità, 10 dicembre 20:07–21:36, stesso benchmark, budget, CPU e cap. Le varianti cambiano attributi dei moduli a runtime, senza toccare i file del run principale.

- **Rilancio di 9 unità.** 9 unità S-AT sono finite in `error` perché l'OOM killer globale del kernel ha ucciso `java` o `open-wbo` (swap pieno: due worker da 2,5 GiB più il resto della macchina superavano la RAM prima del cap per unità). Sono state rieseguite una alla volta, con un solo worker (21:37–21:40), come dichiarato nel protocollo prima di farlo: 7 `found`, 1 `cap`, 1 `budget`. I numeri sotto usano il rilancio.

**S-SK: LTL-Sketcher con `maximumSize = 200`**, sugli 87 task con |t(φ*)| ≥ 30 (261 unità; sugli altri task il default non può cambiare l'esito). Stesse unità, configurazione rilasciata → sensibilità:

| Braccio | stati | ammissibile | successo sull'obiettivo | equivalenza | acc. mediana (uscite) |
|---|---|---|---|---|---|
| A1 | 59 found, 28 exh → 81 found, 6 exh | 59 → 81 | 53 → 68 | 0 → 1 | 0,87 → 0,93 |
| A2 | 32 found, 23 bud, 32 exh → 54 found, 27 bud, 6 exh | 32 → 54 | 30 → 46 | 1 → 4 | 0,99 → 0,99 |
| A3 | 59 found, 28 exh → 81 found, 6 exh | 59 → 81 | 54 → 69 | 0 → 2 | 0,87 → 0,93 |

- Per cella, il cambiamento è concentrato dove lo sketch supera il limite: ammissibile da 2 a 28 unità su 30 a k=4 e da 0 a 30 su 30 a k=8; equivalenza da 0 a 2 e da 0 a 4. Nelle altre celle l'ammissibilità cresce di 0–3 unità.
- Con il rumore non cambia nulla: 9 unità su 12 restano UNSAT per livello di rumore.
- Memoria: picco 0,71 GiB.
- **Verdetto:** il muro di LTL-Sketcher a k ≥ 4 è un artefatto della configurazione rilasciata. Con il limite alzato LTL-Sketcher non esplode in nessuna cella senza rumore, ma perde qualità come gli altri metodi (equivalenza 4 su 30 a k=8).

**S-AT: ATLAS con lo scope allargato a contenere t(φ*)**, sui 57 task in cui non ci stava (171 unità):

| Braccio | stati, run principale → sensibilità | ammissibile | equivalenza |
|---|---|---|---|
| A1 | 40 found, 15 cap, 2 bud → identici | 40 → 40 | 0 → 0 |
| A2 | 8 found, 30 bud, 19 cap → 8 found, 29 bud, 20 cap | 7 → 7 | 0 → 0 |
| A3 | 37 found, 19 cap, 1 bud → 36 found, 18 cap, 3 bud | 37 → 36 | 0 → 0 |

- Gli esiti sono quasi identici: lo scope del run principale non era il vincolo attivo. Con l'obiettivo `maxsome` sugli archi di t(φ0), ATLAS resta vicino a φ0 e non usa lo spazio in più.
- **Verdetto:** i muri e la perdita di qualità di ATLAS non dipendono dalla scelta dello scope.

## 8. Mappa dei regimi

Etichette dichiarate nel protocollo, per cella e metodo, nei bracci A1/A2/A3: **E** esplode (in almeno metà dei task nessun ammissibile, per budget, cap, timeout o errore); **N** nessun ammissibile in almeno metà dei task, ma per spazio esaurito; **q** perde qualità (fra i task con un'uscita, equivalenza < 50% oppure accuratezza mediana < 0,9); **OK** altrimenti. Run principale, configurazione rilasciata. Con il limite di dimensione alzato (sezione 7), LTL-Sketcher a k=4 e k=8 passa da N a q in tutti i bracci; ATLAS non cambia.

| Cella | S0 | S1 | MaxSAT | ATLAS | LTL-Sketcher |
|---|---|---|---|---|---|
| base | q/q/q | q/q/q | q/q/q | q/E/q | q/OK/q |
| r=1 | q/q/q | q/q/q | q/q/q | q/E/q | q/OK/q |
| r=3 | q/q/q | q/q/q | q/q/q | q/E/q | q/OK/q |
| r=4 | q/N/q | q/q/q | q/q/q | q/E/q | q/q/q |
| r=5 | q/N/q | q/N/q | q/q/q | q/E/q | q/q/q |
| k=1 | q/N/q | q/q/q | q/q/q | q/q/q | q/OK/q |
| k=4 | q/q/q | q/q/q | q/q/q | E/E/E | N/N/N |
| k=8 | q/q/q | q/q/q | E/E/E | E/E/E | N/N/N |
| m=4 | q/q/q | q/q/q | q/q/q | q/E/q | q/q/q |
| m=12 | q/q/q | q/q/q | q/q/q | q/E/q | q/E/q |
| m=24 | q/q/q | q/q/q | q/q/q | E/E/E | q/q/q |
| P=10 | q/q/q | q/q/q | q/q/q | q/q/q | q/q/q |
| P=200 | q/OK/q | q/q/q | q/q/q | E/E/E | q/OK/q |
| L=[4, 8] | q/q/q | q/q/q | q/OK/q | q/E/q | q/OK/q |
| L=[16, 32] | q/q/q | q/q/q | q/q/q | E/E/E | q/q/q |
| ν=0,05 | q/q/q | q/q/q | q/q/q | q/E/q | N/N/N |
| ν=0,1 | q/q/q | q/q/q | q/q/q | q/E/q | N/N/N |

Le due parti della regola "perde qualità", separate (celle su 17):

| Metodo | accuratezza mediana ≥ 0,9 (A1 / A2 / A3) | equivalenza ≥ 50% fra le uscite (A1 / A2 / A3) |
|---|---|---|
| S0 | 6 / 17 / 6 | 0 / 1 / 0 |
| S1 | 6 / 17 / 6 | 0 / 0 / 0 |
| MaxSAT | 6 / 15 / 6 | 0 / 1 / 0 |
| ATLAS | 2 / 8 / 2 | 0 / 3 / 0 |
| LTL-Sketcher | 3 / 13 / 3 | 0 / 6 / 0 |

- **Esplosione** (ricerca o memoria): MaxSAT a k=8; ATLAS a k ≥ 4, m=24, P=200, L ∈ [16, 32], e in A2 quasi ovunque. LTL-Sketcher esplode solo a m=12 in A2; non trova ammissibili con il rumore (UNSAT) e, nella configurazione rilasciata, a k ≥ 4 (etichetta N, spazio esaurito).
- **Perdita di qualità per identificabilità:** ovunque, per tutti i metodi, anche ottimi; in A1 e A3 anche per accuratezza (6 celle su 17 sopra 0,9 per i tre metodi della grammatica).
- **Con le negative (A2)** gli enumeratori e il MaxSAT generalizzano bene (accuratezza ≥ 0,9 in 15–17 celle), ma restano lontani dal bersaglio sintattico.

## 9. Deviazioni e caveat

- **Deviazioni dichiarate prima del run** (protocollo, sezioni 4, 7 e 9): MaxSAT con WCNF e Open-WBO invece di z3 Optimize; cap di 2,5 GiB invece di 1,5; due worker invece di tre; ATLAS con un'unica JVM tramite `--_run`, `-Xmx1100m`; Roy et al. assente (nessun codice rilasciato).
- **Correzioni dopo i piloti** (protocollo, sezione 9): processi figli degli strumenti orfani (pilota 1), strumenti fuori dal gruppo misurato dal cap (pilota 2), heap di ATLAS (pilota 3). Nessuna correzione è avvenuta durante il run principale.
- **Correzione di `derive.py` dopo il run** (non nel fingerprint): la regola "perde qualità" usava l'equivalenza su tutti i task invece che sui task con un'uscita, come dichiarato. Con la regola dichiarata le combinazioni `ok` passano da 4 a 8.
- **Tempi.** Due worker in parallelo su core fisici distinti condividono cache L3 e memoria: i tempi assoluti sono indicativi, i confronti fra metodi sono equi (stesse condizioni, ordine interlacciato). Il tempo al primo ammissibile del MaxSAT non è misurato (sezione 5).
- **J degli strumenti su lazo** è calcolato nello spazio tradotto: confrontabile con J(t(φ*)), non con il J dei metodi della grammatica.
- **Localizzazione oracolo per LTL-Sketcher e scope di ATLAS.** LTL-Sketcher riceve i buchi ai vincoli rivisti (conoscenza del bersaglio); lo scope di ATLAS nel run principale non usa il bersaglio. La sezione 7 riporta ATLAS anche con lo scope oracolo, e LTL-Sketcher con il limite di dimensione alzato.
- **Pressione di memoria della macchina.** Con due worker da 2,5 GiB su 7,6 GB di RAM l'OOM killer del kernel può intervenire prima del cap per unità. Nel run principale non ci sono `error` (nessuna unità colpita); nella fase di sensibilità 9 unità sì, rieseguite in serie (sezione 7).
- **Identificabilità.** L'obiettivo J è dichiarato e unico per tutti; i risultati di H1 valgono per questo obiettivo. Un obiettivo diverso (per esempio senza penalità di indebolimento, o con un riferimento R diverso) sposterebbe il punto ottimo; non è stato provato.
- **Dieci task per cella.** Le quote per cella hanno intervalli larghi (un task = 3,3 punti percentuali su 30 unità); i confronti appaiati su 170 coppie (sezione 4) sono la base per H2.

## 10. File

- Protocollo: [RP1-protocol.md](RP1-protocol.md).
- Codice: `experiments/rp1_repair/`; test: `tests/test_rp1.py`.
- Benchmark congelato: `results/rp1_repair/benchmark/` (`tasks.jsonl`, `manifest.json`).
- Run principale: `results/rp1_repair/raw/units.jsonl` (3.570 righe con hash `02f3ef4459467c69`), `driver.log`.
- Tabelle derivate: `results/rp1_repair/derived/` (`cells.csv`, `regime.csv`, `arms.csv`, `revtype.csv`, `summary.json`), da `derive.py`.
- Piloti: `results/rp1_repair_pilot/` (hash `6dcc5cafeb3b39ce`, `b96dc597a128d21a`, `82b7617659cc7a5b`).
- Sensibilità: `results/rp1_repair_sens/units.jsonl`, `sens.log` (hash `78b1f98b7d3fd835`).
