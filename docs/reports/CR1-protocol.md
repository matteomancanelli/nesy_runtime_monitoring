# CR1: protocollo preregistrato

Workstream CR1 del [piano di dicembre](PIANO-ATTACCO-2026-12.md): vettorizzare la rete fattorizzata e rifare i tempi a parità di output. Scritto l'8 dicembre 2026, prima del lancio lungo. Il codice è in `experiments/cr1_vectorized/` e in `src/monitors/progression/vectorized.py`; i risultati vanno in `results/cr1_vectorized/`. Nessun risultato congelato viene riscritto.

## 1. Domande e ipotesi

Il piano non fissa soglie di vittoria. Le previsioni qui sotto vengono dal pilota (sezione 8). Servono a rendere visibile, dopo il run, quanto il risultato si discosta da quanto ci si aspettava; non decidono "vince" o "perde".

- **H1 (equivalenza; criterio binario).** La rete vettorizzata dà bit identici alla rete per modulo attuale (`structured._StructuredNet`): stato successivo, `sat`, `vio` e bit `last` a ogni cella.
  - *Successo:* 0 discrepanze su tutto il gate (sezione 4).
  - *Fallimento:* anche una sola discrepanza. Il driver si ferma; è un bug, non un risultato. Nessun tempo della rete vettorizzata è valido finché H1 non passa.
- **H2 (prima/dopo).** A parità di contratto, il costo per traccia della rete vettorizzata è molto più basso di quello della rete per modulo, a ogni b.
  - *Previsione dal pilota:* circa 130× a b=16 su BPIC 2017 e 2–3 ordini di grandezza a b=1 e b=128.
  - *Cosa si riporta:* la tabella prima/dopo per b e K. Se il rapporto misurato a b=128 scende sotto 20×, il report lo segnala come scostamento dalla previsione e ne cerca la causa.
- **H3 (posizione rispetto a DeepDFA rilasciato).** Su BPIC 2017 (DFA di Spot con 24 stati) la rete vettorizzata resta più lenta di DeepDFA a ogni b, nel replay di monitoraggio.
  - *Previsione:* circa 10× a b=1 e circa 30× a b=128.
  - *Sulle famiglie sintetiche:* si riporta dove DeepDFA non si costruisce (cap di memoria) e la rete sì. Il confronto end-to-end con la costruzione e il crossover sono di CR2.
- **H4 (divario residuo con il DFA).** Dopo la vettorizzazione, il divario con la tabella di Spot si attribuisce a quattro fattori, ciascuno isolato da un controllo:
  - lavoro per cella: livelli di valutazione e numero di nonzeri contro una lookup;
  - overhead di dispatch per operazione tensoriale: lo isolano b=1 contro b=128 e `DFA_batch`, che paga lo stesso dispatch torch con una sola gather per cella;
  - padding: celle elaborate contro celle offerte;
  - rappresentazione degli strati impilati: le ablazioni `root_vec_ell` e `root_vec_dense`.

  Il report deve dire quanta parte del divario resta, e perché.

## 2. Metodi e versioni

Tutti i metodi ricevono lo stesso input: bit booleani (b, L, |atomi|) più le lunghezze. La decodifica nel formato nativo avviene dentro la regione cronometrata.

| Metodo | Cosa è | Ruolo | Ottimizzazione dichiarata |
|---|---|---|---|
| `root_old` | `_StructuredNet` con il driver congelato `RootMonitor` (WS-A). Un modulo CILP denso per nodo di chiusura e per radice, in un ciclo Python | "prima" | nessuna: codice esistente, invariato |
| `root_vec` | `VectorizedStructuredNet`, backend CSR. Stesse regole, pesi e bias. Uno strato impilato per livello di profondità più uno strato di riattivazione; layout feature-major | "dopo" | impilamento per livello, matrici sparse CSR con `addmm`, layout (n, B), chiusura riordinata per livello. Nessun `torch.compile`, nessun CUDA graph, nessun kernel scritto a mano |
| `DeepDFA` | DeepDFA rilasciato (`third_party/DeepDFA` @ e74c5f5), `ProbabilisticAutoma` inizializzato con `initFromDfa` dalla stessa tabella di Spot, temperatura 1e-3; driver congelato di WS-A | confronto principale (implementazione rilasciata) | nessuna |
| `DFA` | tabella di Spot 2.16.3 percorsa da un ciclo Python per traccia (controllo congelato di WS-A) | controllo costruito in casa (ablazione) | nessuna oltre la lookup |
| `DFA_batch` | stessa tabella, lookup in batch con torch: una gather per cella | tecnica standard (piano, regola 3), ablazione | scritta una volta, senza tuning |
| `root_vec_ell`, `root_vec_dense` | stessa rete vettorizzata con strati ELL (padding raggruppato per forma) o densi | ablazioni di rappresentazione | come `root_vec` |

Per i metodi a DFA, la costruzione comprende Spot (`ltlf2dfa -H`), il parse dell'HOA e la minimizzazione: stessa pipeline di WS-A. Lydia non entra in CR1, perché qui si misura il costo del monitoraggio della rete; la costruzione è materia di CR2, dove Lydia va riportato accanto a Spot.

**Versioni e ambiente.**
- Python 3.11.15, torch 2.6.0+cu124, numpy 2.4.4, Spot 2.16.3.
- DeepDFA @ e74c5f5, con pythomata dal venv `data/venv-deepdfa`.
- Ogni record porta l'impronta completa: git SHA, hash del codice, versioni, thread, affinità, dispositivo, CPU.

## 3. Contratto di output

Due modalità, tenute separate per tutti i metodi:
- **(a) `final`:** solo il verdetto finale di ogni traccia, cioè l'accettazione "se finisse ora" all'ultima cella. È l'output del monitor `root` congelato.
- **(b) `prefix`:** il verdetto "se finisse ora" dopo ogni cella. Viene restituito al chiamante come array booleano (b, L) e non scartato.

Il verdetto irrevocabile non fa parte di CR1 (è materia di CR4): sul modello BPIC la rete per radice non ha la testa aggregata.

Altre regole del contratto:
- Nessuna terminazione anticipata per nessun metodo.
- I metodi in batch elaborano anche le celle di padding fino alla lunghezza massima del proprio batch. Il padding si dichiara: ogni record riporta `offered_cells` e `processed_cells`.
- Nel pilota, su BPIC, `processed/offered` vale 1,00 a b=1, 1,98 a b=16 e 2,40–2,75 a b=128.
- `root_old` registra il bit di ogni cella in entrambe le modalità: è il driver congelato. Per K ≥ 1000 la modalità (a) di `root_old` non è cronometrata a parte, perché esegue lo stesso codice della (b).

## 4. Gate di equivalenza (fase `gate`, più un'unità nella fase `bpic`)

1. **pytest.**
   - `tests/test_progression_vectorized.py` (nuovo) controlla tre cose:
     - identità delle regole impilate con i moduli per nodo e per radice;
     - lockstep su CPU e CUDA per i tre backend;
     - riesecuzione dei test comportamentali di `test_progression_structured.py` e `test_root_factorization.py` con la rete vettorizzata.
   - Gli stessi due file originali vengono eseguiti anche invariati.
2. **Formule sintetiche P1** (le 7 di `experiments/crisp/run.py`). Lockstep rete vecchia contro vettorizzata in tutti e tre i backend:
   - sul grafo per radice e sul grafo aggregato con testa sat/vio non banale;
   - 256 tracce, L=32;
   - i bit di `root_vec` confrontati anche con la tabella di Spot.
3. **Famiglie E3 esistenti.** Lockstep e confronto con il valutatore diretto della famiglia (tracce cronometrate più tracce di gate):
   - resp n = 2…32 (passo 2);
   - delayG k = 1…32;
   - delayF k = 1…11.
   - Per delayF k ≥ 12 la rete vecchia non si costruisce sotto il cap; lì la rete vettorizzata si confronta solo con il valutatore, nelle celle `syn`.
4. **BPIC 2017, lockstep a stato completo** sulle prime 2.048 tracce del log.
5. **BPIC 2017, tutti i 1.202.267 prefissi.**
   - I bit "se finisse ora" di `root_vec` (tutti e tre i backend) vengono confrontati con due riferimenti:
     - i bit della rete vecchia, salvati dalla cella di tempo `root_old`, K=31.509, b=128, `prefix`;
     - i bit della tabella di Spot, salvati una volta in `results/cr1_vectorized/ref/`.
   - Anche ogni cella di tempo controlla le proprie uscite contro il riferimento, fuori dalla regione cronometrata.

Qualsiasi discrepanza ferma il driver.

## 5. Griglia

**BPIC 2017** (modello `bpic2017_loan__i0.75__s0.8`: 478 vincoli, 541 radici, 974 nodi di chiusura, 9 proposizioni, one-hot più "other").
- Tracce: permutazione con seed delle 31.509 pratiche, le prime K (stessa selezione di WS-A). Batch tagliati alla lunghezza massima propria.
- K ∈ {1, 10², 10³, 10⁴, 31.509}; b ∈ {1, 16, 128}; modalità (a) e (b).
- `DFA`, `DFA_batch`, `DeepDFA`, `root_vec`: 5 ripetizioni per K ≤ 10³, 3 per K ≥ 10⁴. Seed congelati 1103, 2207, 3301, 4409, 5501.
- `root_old`, celle esplicite:
  - K=1: tutti i b, entrambe le modalità, 5 ripetizioni;
  - K=100: tutti i b, entrambe le modalità, 1 ripetizione;
  - K=1000: tutti i b, modalità (b), 1 ripetizione;
  - K=10⁴: b=128, modalità (b), 1 ripetizione;
  - K=31.509: b=128, modalità (b), 1 ripetizione (cella di riferimento per il gate 5).
  - Le altre celle si registrano come `not_run` con la stima. Per esempio K=31.509 a b=1 richiederebbe circa 17 h.
- **Ablazioni:** `root_vec_ell` e `root_vec_dense`, K=1000, tutti i b, modalità (b), 3 ripetizioni.

**Famiglie sintetiche** (`experiments/crisp/families.py`, L=32, 128 tracce cronometrate, tracce di gate).
- resp n ∈ {2, 4, 6, 8, 10, 16, 24, 32}.
- delayG k ∈ {1, 4, 8, 12, 16, 20, 21, 24, 28, 32}.
- delayF k ∈ {1, 2, 4, 6, 8, 10, 11, 12, 13, 14}.
- Metodi `DFA`, `DFA_batch`, `DeepDFA`, `root_old`, `root_vec`.
- Per ogni cella (famiglia, taglia, metodo, ripetizione) si misurano la costruzione e, per ogni (b, modalità), la prima chiamata e lo stato a regime. L'ordine di (b, modalità) è mescolato con il seed.
- Ripetizioni: 5; 3 se la ripetizione 0 ha superato 300 s; 1 se ha superato 1.200 s.
- **Regola di stop:** se un (famiglia, metodo) fallisce alla ripetizione 0 su una taglia, le taglie maggiori non si eseguono e si registrano.

## 6. Metriche e misura

- **Costruzione:** cronometrata una volta per processo, dopo tutti gli import (gli import sono uguali per tutti i metodi e restano fuori).
- **Primo replay:** il monitoraggio delle K tracce in ⌈K/b⌉ batch subito dopo la costruzione, nello stesso processo nuovo.
  - Si spezza in segmenti di almeno 300 s. Ogni segmento scrive un record con fsync (e i bit, per la cella di riferimento).
  - Il primo replay è la somma dei segmenti.
- **Replay a regime:** lo stesso replay ripetuto nello stesso processo, misurato solo se il primo replay dura al massimo 120 s e non è stato ripreso in un altro processo. Le regole di misura sono quelle di WS-A:
  - fino a 5 s: 2 warm-up e 7 blocchi da almeno 30 ms;
  - 5–60 s: 3 blocchi;
  - 60–120 s: 1 blocco;
  - sopra 120 s il regime non si misura e si dichiara: a K grande primo replay e regime coincidono quasi.
- Si riportano anche:
  - costo per traccia (replay / K);
  - celle offerte ed elaborate;
  - byte dei tensori persistenti;
  - RSS di picco;
  - discrepanze contro il riferimento;
  - load average all'inizio e alla fine di ogni unità.
- Statistica: mediana sulle ripetizioni, con minimo e massimo.

## 7. Ambiente, cap e ripresa

**Macchina:** Intel i7-12700H (20 thread logici), 7 GiB di RAM, WSL2, RTX 3050 Laptop 4 GiB.

**Limiti dichiarati:**
- WSL2 virtualizza l'orologio, e l'orologio di parete viene corretto. Nel pilota ho visto 1 s di deriva su 3 s di unità.
- Con 7 GiB di RAM il cap per worker resta a 2,5 GiB, come in WS-A.
- Nessun tempo GPU in CR1: CUDA è nascosto ai worker, e CR3 farà la GPU. La GPU serve solo ai test di equivalenza su CUDA nel gate.

**Isolamento:**
- Un worker alla volta, ciascuno in un processo nuovo.
- Ogni worker è vincolato con `taskset -c 2`, con 1 thread (`torch.set_num_threads(1)`, `set_num_interop_threads(1)`, `OMP/MKL/OPENBLAS_NUM_THREADS=1`).
- Nessun test o sviluppo in parallelo durante le misure: la macchina resta altrimenti ferma.

**Cap:**
- RSS dell'albero di processi 2,5 GiB (watchdog);
- costruzione 900 s;
- worker: max(1.800 s, 3× la stima).

**Ripresa:**
- **Record.** Ogni unità completata appende un record a `results/cr1_vectorized/raw/<fase>.jsonl` (flush + fsync), con questi campi:
  - `unit_id` e `cfg_hash`;
  - git SHA e hash del codice;
  - versioni, thread, affinità e dispositivo;
  - timestamp e load average.
- **Al riavvio:**
  - le unità registrate si saltano;
  - una cella di tempo registrata con un'impronta diversa da quella corrente (codice, versioni, thread, affinità, dispositivo, CPU) si rifà, e la discrepanza va in `raw/discrepancies.jsonl`;
  - le celle lunghe riprendono dall'ultimo segmento registrato con la stessa impronta.
- **Sospensioni.** Se durante un segmento o un'unità l'orologio di parete e quello monotono divergono di più di 5 s (sospensione di Windows/WSL), il segmento si rifà subito e l'unità si riesegue una volta, con un flag.
- **Scritture.** I file derivati si scrivono in modo atomico (file temporaneo + rename). Il riferimento Spot e i bit della rete vecchia si salvano una volta in `results/cr1_vectorized/ref/` e si riusano.
- **Osservabilità.** Il comando `status` stampa le unità fatte sul totale e il tempo stimato rimanente. `driver.log` riceve una riga di heartbeat ogni 60 s, e `heartbeat.json` dice l'unità corrente.
- **Esclusione reciproca.** Un lock impedisce due driver contemporanei.

## 8. Pilota (8 dicembre, meno di un'ora, directory di prova fuori da `results/`)

**Lockstep.** Esatto (0 discrepanze) sulle 25 formule di test, sui grafi per radice e su 20 passi di BPIC, per CSR, ELL e denso.

**Costo per passo su BPIC (1 thread):**

| b | vecchia | CSR | ELL | densa |
|---:|---:|---:|---:|---:|
| 1 | 52 ms | 0,46 ms | 0,8 ms | — |
| 16 | 87 ms | 0,68 ms | 1,3 ms | — |
| 128 | 354 ms | 2,2 ms | 4,8 ms | 12,8 ms |

**Celle BPIC a K=100, b=16** (primo replay; 0 discrepanze contro Spot in entrambe le modalità):

| Metodo | Primo replay |
|---|---:|
| `root_old` | 41 s |
| `root_vec` | 0,31 s |
| DeepDFA | 0,03 s |
| `DFA_batch` | 0,011 s |
| `DFA` | 0,0004–0,0008 s |

**Costruzione della rete su BPIC:** circa 9 s, di cui circa 7,6 s per il grafo di progressione in Python (comune a vecchia e nuova) e 0,2 s per la rete.

**Pilota sintetico** (core 4, in parallelo ad altro lavoro: valido solo per le stime):

| Famiglia | Metodo | Costruzione | b=1 | b=16 | b=128 |
|---|---|---:|---:|---:|---:|
| delayF k=11 | `root_vec` | 249 s (grafo di progressione) | 34 ms/traccia | 2,7 ms | 1,4 ms |
| resp n=32 | `root_vec` | — | 6,3 ms | 0,46 ms | 0,09 ms |
| resp n=32 | `root_old` | — | 263 ms | 17,8 ms | 4,3 ms |
| delayG k=32 | `root_old` | — | 102 ms | 7,1 ms | 1,1 ms |
| resp n=10 | DFA | 372 s | — | — | — |
| resp n=10 | DeepDFA | 492 s (picco di 2,42 GiB, vicino al cap) | — | — | — |

**Prova generale del gate** (cartella di prova): 70 unità su 70 `ok`.
- 0 discrepanze in lockstep su 1.086.336 confronti di cella.
- 0 discrepanze contro i riferimenti su 1.841.601 prefissi.

**Ripresa provata:** worker ucciso dopo 2 segmenti, ripreso dal batch 2, 0 discrepanze, ogni traccia salvata una volta.

**Scomposizione per cella su BPIC** (`root_vec`, CSR):

| b | `root_vec` | `DFA_batch` |
|---:|---|---|
| 1 | 0,50 ms per cella, 119 operazioni torch | 15 µs per cella, 9 operazioni |
| 128 | 1,94 ms per cella (valutazione 0,93 ms, riattivazione 0,70 ms) | — |

**Lancio.** L'8 dicembre l'autore ha autorizzato il lancio del piano completo dopo il pilota sintetico, senza ulteriore revisione, e ha chiesto di non interrompere nessuna esecuzione.

## 9. Durata stimata e ordine

Stime dal pilota, con un worker alla volta su un core. `driver.py status` le aggiorna con le durate osservate.

| Fase | Unità | Stima | Voci principali |
|---|---:|---:|---|
| `gate` | 70 | circa 0,5 h | delayF k=10–11 con la rete vecchia (circa 15 min); lockstep BPIC su 2.048 tracce (circa 10 min) |
| `bpic` | 559 (di cui 2 di gate o riferimento) | circa 8,5 h | `root_old` circa 4,4 h, di cui la cella di riferimento K=31.509 b=128 circa 2,25 h, K=10⁴ circa 1 h e K=1000 b=1 circa 0,5 h; `root_vec` circa 3 h, di cui b=1 K=31.509 circa 1 h; DeepDFA, DFA e `DFA_batch` circa 1 h |
| `syn` | 700 | circa 5 h | costruzioni vicino al muro: resp 10 per i metodi a DFA, delayF 10–11 per le reti, e i fallimenti a 900 s di delayF 12 |
| `ablation` | 27 | circa 0,5 h | ELL e denso su BPIC K=1000; scomposizione per cella |
| **Totale** | | **circa 14–15 h** | due notti; il run riprende da solo |

**Ordine.**
1. `gate`.
2. `bpic`: prima la cella di riferimento `root_old`, poi `gate_bpic_full`, poi le altre celle in ordine mescolato con seed 0, così metodi e ore della notte si alternano.
3. `syn`: per taglie crescenti, con la regola di stop.
4. `ablation`.

Se un gate fallisce, il driver si ferma prima dei tempi.

**Lancio** (dalla radice del repo):

```bash
bash experiments/cr1_vectorized/run_overnight.sh            # tutte le fasi
data/venv-deepdfa/bin/python experiments/cr1_vectorized/driver.py status
tail -f results/cr1_vectorized/driver.log
kill "$(cat results/cr1_vectorized/driver.pid)"              # ferma; si riprende con lo stesso comando
```

**Ripresa.** Lo stesso comando di lancio, dopo un crash, una sospensione o un arresto voluto. Le unità registrate si saltano, e la cella lunga in corso riparte dall'ultimo segmento. Fra una notte e l'altra il driver va fermato prima di usare la macchina, e rilanciato la sera dopo.

**Variante ridotta** (circa 9–10 h, una notte lunga), se l'autore preferisce:
- 3 ripetizioni invece di 5 sulla griglia sintetica;
- `root_vec` a b=1 e K=31.509 con 1 ripetizione;
- senza `root_old` a K=10⁴.

Le celle tolte si registrano come `not_run`.

## 10. Cosa conta come risultato

- **H1** si giudica solo sul gate.
- **H2–H4** si giudicano sulle tabelle derivate (`experiments/cr1_vectorized/derive.py`):
  - `bpic_cells.csv` e `bpic_compare.csv`;
  - `syn_cells.csv` e `syn_compare.csv`;
  - `regime_map.csv`, con l'etichetta vince/perde/pareggia per regime: perde se gli intervalli min–max sulle ripetizioni sono disgiunti a sfavore della rete, pareggia se si sovrappongono; con una sola ripetizione vale una banda di 1,1×.
- Un'unità registrata con stato diverso da `ok` resta nei dati con la sua causa. Non si scarta e non si sostituisce.
