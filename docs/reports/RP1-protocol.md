# RP1: protocollo del benchmark di repair senza rete

Workstream RP1 del [piano di dicembre](PIANO-ATTACCO-2026-12.md). Questo protocollo è scritto prima del run completo, dopo un pilota su un task per cella (sezione 9). Il report finale sarà `docs/reports/RP1-repair-benchmark.md`.

## 1. Domande e ipotesi

Il piano chiede la mappa dei regimi in cui le baseline simboliche di repair esplodono o perdono qualità, prima di introdurre la rete (RP2). Le ipotesi sotto sono previsioni dichiarate, non criteri di successo per un metodo.

- **G0 (correttezza dell'impianto; binario).**
  - I tre valutatori concordano: LTLf vettoriale (`FiniteEval`), valutatore incrementale dello Stage 0 e valutatore LTL su lazo applicato alla traduzione con `end`.
  - Il campionamento uniforme dal DFA resta nel linguaggio.
  - MaxSAT e S0 concordano sull'ottimo di un task piccolo.
  - Verificato da `tests/test_rp1.py` (4 test).
- **H1 (soli positivi: il bersaglio non è identificato).** Nel braccio A1 i metodi trovano spesso una riparazione con J ≤ J(φ*), ma raramente equivalente a φ*. *Previsione:* successo sull'obiettivo ≥ 50% e equivalenza al bersaglio < 30% per S0, S1 e MaxSAT alla cella base.
- **H2 (poche negative esperte).** A parità di tracce totali, A2 (positive + 5 negative) recupera il bersaglio più spesso di A3 (positive + 5 positive in più). L'effetto è maggiore quando le revisioni includono rafforzamenti (inserimento di un vincolo, finestra limitata).
- **H3 (enumeratori).** Il tempo al primo candidato ammissibile e la qualità di S0 e S1 peggiorano con:
  - la dimensione dell'alfabeto m (l'inserimento di letterali ha 4m alternative per sito);
  - la dimensione della formula (k vincoli).
  S0 (profondità ≤ 2) non raggiunge bersagli lontani: la sua equivalenza al bersaglio cala con r.
- **H4 (MaxSAT diretto).** La codifica cresce come siti × alternative × posizioni. *Previsione:* il MaxSAT si ferma (budget o cap di memoria) a P=200, a L ∈ [16, 32], a k=8 e a m=24.
- **H5 (strumenti rilasciati su lazo).**
  - ATLAS è limitato dalla grandezza dello scope (nodi di t(φ0)) e dalla lunghezza delle tracce: si ferma per k ≥ 4 e L ∈ [16, 32].
  - LTL-Sketcher, con localizzazione oracolo, è rapido quando i buchi sono piccoli, ma in A1 restituisce completamenti minimi e spesso banali.
  - Nessuno dei due ha una tolleranza: con rumore ν > 0 entrambi tornano senza soluzione.

**Criterio del piano.** RP1 deve produrre la mappa dei regimi. Si dichiara prima del run:
- un metodo **esplode** in una cella se in almeno metà dei task (per braccio) non restituisce un candidato ammissibile entro il budget (stati `budget`, `cap`, `timeout`, `error`);
- **perde qualità** se, sui task in cui restituisce un candidato, l'equivalenza al bersaglio è sotto il 50% oppure l'accuratezza mediana sul test è sotto 0,9.

Se nessuna baseline esplode né perde qualità entro la griglia, il report lo dice e RP2 va riconsiderato.

## 2. Il problema

- **Input:** φ0 (congiunzione di k vincoli Declare su m attività), un log di training (il braccio), un campione di riferimento R dichiarato.
- **Output:** una formula φ'.
- **Obiettivo unico, uguale per tutti:** J(φ') = TED(φ0, φ') + λ·W(φ').
  - TED: distanza di edit d'albero ordinato con costo unitario (Zhang–Shasha, pacchetto `zss`). È la misura comune del costo degli edit, indipendente dallo spazio di edit di ciascun metodo.
  - W: frazione di R accettata da φ' e rifiutata da φ0 (indebolimento).
  - λ = |φ0|.
- **Ammissibilità (tolleranza):**
  - almeno ⌈(1 − τ)·P⌉ positive accettate;
  - in A2, almeno ⌈(1 − τ)·N⌉ negative rifiutate;
  - τ = ν, cioè la tolleranza dichiarata è uguale al tasso di rumore.
- **Successo sull'obiettivo:** φ' ammissibile e J(φ') ≤ J(φ*).
- **Recupero del bersaglio:** φ' equivalente a φ* (Spot) e accuratezza sul test.
- **Controlli sempre registrati:** φ0 invariata e la tautologia `true`.

## 3. Generatore di task (diverso dalla grammatica di ricerca)

- **φ0:** k vincoli Declare distinti, estratti a caso dagli 8 template (existence, absence, response, precedence, chain response, not coexistence, responded existence, not succession) su m attività.
- **φ\*:** r revisioni applicate a oggetti vincolo, non alla sintassi:
  - rilassamento di chain response in response;
  - alternativa nel bersaglio (b → b ∨ c);
  - eccezione con un atomo nuovo, assente da φ0 (C → C ∨ F e: la "sottorete contestuale" del 2015, lo spazio cresce con l'alfabeto);
  - eliminazione di un vincolo;
  - operatore non standard a finestra (chain response entro 2 passi, oppure response entro 3 passi, che è un rafforzamento);
  - inserimento di un nuovo vincolo (rafforzamento).
  Il tipo è uniforme fra quelli applicabili; il vincolo è uniforme.
- **Scarto:** φ* equivalente a φ0, oppure un linguaggio, o il suo complemento, senza parole di lunghezza in [Lmin, Lmax].
- **Campioni** (lunghezza uniforme in [Lmin, Lmax]; parola uniforme data la lunghezza, tramite conteggio sul DFA minimo di Spot 2.16.3 `ltlf2dfa`, lettere one-hot):
  - P positive da L(φ*); una frazione ν sostituita da parole di L(¬φ*), cioè violazioni vere lasciate nel log;
  - 5 negative esperte da L(¬φ*), di cui 2 da L(φ0 ∧ ¬φ*) quando non è vuoto;
  - 5 positive di controllo da L(φ*);
  - R: 200 parole uniformi su tutte le parole;
  - test: 250 da L(φ*) e 250 da L(¬φ*).
- **Bracci:**
  - A1: le P positive;
  - A2: A1 più le 5 negative;
  - A3: A1 più le 5 positive di controllo, a parità di tracce con A2.
- **Raggiungibilità, registrata a posteriori:** TED(φ0, φ*) e se un metodo ha prodotto un φ' equivalente.

## 4. Metodi e versioni

| Metodo | Tipo | Spazio di ricerca | Note |
|---|---|---|---|
| S0 | enumerazione per costo (Stage 0) | grammatica dello Stage 0, ≤ 2 edit | anytime: continua dopo il primo ammissibile e tiene il J migliore |
| S1 | best-first con localizzatore di sensitività (Stage 0) | stessa grammatica, ≤ 3 edit | idem |
| MaxSAT | codifica diretta, Open-WBO 2.1 (linear search, anytime) | un'alternativa della grammatica per sito, edit non annidati in numero illimitato | stesso obiettivo, con il costo della grammatica come costo degli edit (uguale a TED per edit non sovrapposti) |
| ATLAS | rilasciato (ICSE 2025), commit `e0cd7f8`, AlloyMax + Open-WBO | DAG con scope = nodi di t(φ0) + variabili + 6 | posa del repair come nel loro benchmark `robot/RAtrace` (`maxsome` sugli archi di t(φ0)); positive e negative vincoli duri |
| LTL-Sketcher | rilasciato, commit `17723af`, z3 | completamento di uno sketch | localizzazione oracolo: buchi di tipo 0 ai vincoli rivisti (eliminato → buco; inserito → congiunto buco; modificato → buchi ai sottoalberi diversi, più un disgiunto buco per un'eccezione nuova) |
| φ0 invariata, `true` | controlli | — | — |

- **Semantica.** ATLAS e LTL-Sketcher lavorano su lazi. Una traccia finita w è data come w·{end}^ω e φ0 come t(φ0), con la traduzione con `end` di `core.py` (esatta, controllata da G0). Le loro uscite sono valutate sugli stessi lazi; per loro TED e J sono calcolati nello spazio tradotto: TED(t(φ0), φ') contro TED(t(φ0), t(φ*)).
- **Roy et al. (apprendimento da soli positivi):** nessun codice rilasciato trovato; assente, e dichiarato.
- **Cosa è ottimizzato.** Nulla oltre il rilascio per ATLAS e LTL-Sketcher. Per S0 e S1, la cache incrementale dello Stage 0. Per MaxSAT, propagazione delle costanti nella codifica.
- **Codifica MaxSAT: deviazione dichiarata prima del run.** La prima versione, a bit-vector con z3 Optimize, non dava alcun modello in 300 s sul task base e ignorava il timeout durante il bit-blasting. È stata sostituita da CNF pesata e Open-WBO.

## 5. Griglia

- **Cella base:** k=2, m=6, r=2, P=50, L ∈ [8, 16], ν=0.
- **Assi variati uno alla volta:**
  - r ∈ {1, 2, 3, 4, 5};
  - k ∈ {1, 2, 4, 8};
  - m ∈ {4, 6, 12, 24};
  - P ∈ {10, 50, 200};
  - L ∈ {[4, 8], [8, 16], [16, 32]};
  - ν ∈ {0, 0,05, 0,1}.
- **Dimensione:** 17 celle × 10 task (seed 7000–7009, gli stessi in ogni cella, quindi task appaiati lungo gli assi) × 3 bracci × 7 metodi = 3.570 unità, di cui 2.550 cronometrate.
- **Benchmark congelato:** `results/rp1_repair/benchmark/tasks.jsonl`.

## 6. Metriche

Per ogni unità:
- tempo al primo candidato ammissibile e tempo del J migliore (per ATLAS e LTL-Sketcher il tempo dell'unica soluzione);
- J, TED, W, ammissibilità, successo sull'obiettivo;
- equivalenza al bersaglio (Spot: DFA dello xor su lettere one-hot per LTLf; `ltl2tgba` + `autfilt --is-empty` sotto l'ipotesi di codifica per le uscite su lazo);
- accuratezza, TPR e TNR sul test;
- stato:
  - `exhausted` = nessun candidato nello spazio (o UNSAT);
  - `budget` = ricerca interrotta dal budget;
  - `cap`, `timeout`, `error`.

Si distingue sempre "nessun candidato entro il budget" da "ricerca interrotta".

## 7. Ambiente, budget e cap

- **Budget comune:** 60 s per (task, braccio, metodo).
- **Cap per unità:** 2,5 GiB di RSS dell'albero di processi, come in CR2 (controllato ogni 0,5 s); 180 s di wall (comprende l'avvio della JVM, la codifica e il punteggio). Il pilota con 1,5 GiB faceva fallire ATLAS su ogni task, anche con k=1: da solo ha un picco di 1,86 GiB (JVM più la memoria nativa di Open-WBO). Era un artefatto del cap, non un regime.
- **Esecuzione:**
  - due worker in parallelo, ciascuno con `taskset` su una CPU logica di un core fisico distinto (CPU 2, 4); con 7,6 GB di RAM, tre worker da 2,5 GiB rischierebbero l'OOM killer;
  - un thread per worker. ATLAS gira in una sola JVM tramite il suo punto d'ingresso rilasciato `--_run` (la CLI ne lancia una seconda che eredita `-Xmx`), con `-XX:ActiveProcessorCount=1`, GC seriale, `-Xms64m -Xmx1100m` e `java.io.tmpdir` nella cartella temporanea dell'unità; il budget è imposto dal wrapper. Un `OutOfMemoryError` della JVM è registrato come `cap` (limite di memoria), non come `error`.
  - Ogni strumento esterno resta nel gruppo di processi del worker, così il cap di memoria conta anche i suoi figli (per ATLAS, il suo `open-wbo`). Allo scadere del budget il wrapper uccide lo strumento con tutto il suo albero di processi; a fine unità il driver uccide ogni processo rimasto nel gruppo del worker e ne registra il numero (`leftover_procs`).
  - Heap di ATLAS: la maggior parte della sua memoria è il figlio `open-wbo`, non lo heap. Con `-Xmx1100m` i picchi dell'albero sono i più bassi fra le configurazioni provate (sezione 9); uno heap più grande fa solo crescere la JVM e porta più unità oltre il cap comune. È quindi la configurazione più favorevole ad ATLAS sotto il cap.
  - Il budget di MaxSAT comprende la codifica: se la costruzione della CNF lo supera, l'unità termina con `budget`, fase `encoding`.
  - Il parallelismo condivide la cache L3 e la memoria: i tempi assoluti sono indicativi. I confronti fra metodi sono equi, perché ogni metodo gira nelle stesse condizioni e nello stesso ordine interlacciato.
- **Ambiente:**
  - `data/venv-rp1`: Python 3.11 dell'env `nesy-monitoring`, più z3-solver 4.13.4.0, python-sat 1.8.dev16, zss 1.2.0, lark, pytictoc, graphviz;
  - Java 17, Maven 3.6.3;
  - Spot 2.16.3.
- **Ripresa:** `raw/units.jsonl` append-only con fsync. Si saltano le unità già fatte con lo stesso hash del codice. Stato e ETA con `driver.py status`.

## 8. Lancio

```bash
data/venv-rp1/bin/python experiments/rp1_repair/build_benchmark.py      # una volta, congela
setsid nohup data/venv-rp1/bin/python experiments/rp1_repair/driver.py run \
  > results/rp1_repair/driver.out 2>&1 < /dev/null &
data/venv-rp1/bin/python experiments/rp1_repair/driver.py status
```

## 9. Pilota

Un task per cella (seed 7000), tutti i bracci e i metodi: 357 unità, in `results/rp1_repair_pilot/`.

**Pilota 1** (hash `6dcc5cafeb3b39ce`, 10 dicembre 05:13–06:49). Ha trovato un difetto del wrapper che invalida i suoi tempi:
- ATLAS lancia un proprio processo `open-wbo`. Allo scadere del budget il wrapper uccideva solo la JVM e il solutore restava orfano, ancora vincolato alla CPU 2, con fino a 1,1 GB di RSS ciascuno (5 orfani a fine pilota, più 8,2 GB di file WCNF in `/tmp`).
- Conseguenze: contesa di CPU per le unità successive sulla CPU 2, e un'unità ATLAS (ν=0,1, A3) uccisa dall'OOM killer del kernel, registrata come `error` senza output.
- Altri esiti anomali: due ATLAS con `OutOfMemoryError` del heap JVM a k=4 (`-Xmx1100m`, più stretto del cap comune), e due MaxSAT con `timeout` a 180 s perché la codifica non controllava il budget.
- Tre MaxSAT a k=8 superano il cap di 2,5 GiB durante la codifica: è un muro di memoria, non un difetto.

Correzioni (sezione 7): alberi di processi uccisi per intero, pulizia del gruppo a fine unità, OOM della JVM come `cap`, budget di MaxSAT esteso alla codifica. Rieseguite a mano, le tre unità difettose danno `found` in 17 s (ATLAS, ν=0,1), `budget` a 60 s (ATLAS, k=4) e `budget` a 60 s (MaxSAT, L=[16, 32]), senza processi residui.

**Pilota 2** (hash `b96dc597a128d21a`, 06:55–08:06). Nessun `error`, nessun `timeout`, nessun processo residuo; gli unici `cap` sono i tre MaxSAT a k=8.
- Stati: S0 42 `exhausted` / 9 `budget`; S1 45 `budget` / 6 `exhausted`; MaxSAT 35 `optimal` / 13 `budget` / 3 `cap`; ATLAS 31 `found` / 20 `budget`; LTL-Sketcher 35 `found` / 12 `exhausted` / 4 `budget`.
- Equivalenti al bersaglio (su 51 unità): S0 25, S1 19, MaxSAT 19, LTL-Sketcher 11, ATLAS 7.
- Difetto trovato: per uccidere gli orfani avevo messo ogni strumento in una sessione propria, che però usciva dal gruppo misurato dal driver. Per ATLAS e LTL-Sketcher il cap di 2,5 GiB non era applicato: picco registrato di ATLAS 0,11 GiB, mentre l'unità ATLAS k=4, A2 rieseguita a mano arriva a circa 4 GB fra JVM e `open-wbo`. I risultati di ATLAS del pilota 2 includono quindi unità che con il cap comune sarebbero `cap`.
- Correzione: lo strumento resta nel gruppo del worker e allo scadere del budget si uccide il suo albero (trovato tramite i genitori in `/proc`). Verificata a mano: nessun processo residuo.

**Pilota 3** (hash `82b7617659cc7a5b`, 08:08–08:30, solo ATLAS e LTL-Sketcher, 102 unità, con `-Xmx2048m`).
- Nessun `error`, nessun `timeout`, nessun processo residuo dopo unità terminate normalmente. Ora il cap misura anche gli strumenti: picco massimo ATLAS 2,79 GiB, LTL-Sketcher 0,63 GiB.
- ATLAS: 22 `found`, 17 `budget`, 12 `cap`; 5 equivalenti al bersaglio. LTL-Sketcher invariato rispetto al pilota 2 (35 `found`, 12 `exhausted`, 4 `budget`; 11 equivalenti).
- Diversi `cap` di ATLAS cadevano appena sopra il limite (2,68–2,70 GB) e nel pilota 1, con `-Xmx1100m`, le stesse unità trovavano il bersaglio sotto il cap. Prova a mano su quattro di queste unità (picco dell'albero, CPU 2, nessun'altra misura in corso):

| Unità | `-Xmx2048m` + free ratio 10/20 | `-Xmx1100m` | `-Xmx1100m` + free ratio 10/20 |
|---|---|---|---|
| r=1, A3 | 2,36 GiB, risultato | 2,31 GiB, risultato | — |
| k=4, A1 | 3,56 GiB, risultato | OOM dello heap a 1,20 GiB | — |
| m=24, A1 | 2,89 GiB, risultato | 2,63 GiB, risultato | 2,61 GiB, risultato |
| m=12, A3 | 2,53 GiB, risultato | 2,38 GiB, risultato | 2,39 GiB, risultato |

  Con `-Xmx1100m` i picchi sono sempre i più bassi; dove serve più memoria (k=4) ATLAS supera comunque il cap con qualsiasi heap. Si torna quindi a `-Xmx1100m`. ATLAS lavora vicino al cap anche sulla cella base: è un risultato da riportare, non un artefatto.
- Il conteggio `leftover_procs` ora riguarda solo le unità terminate normalmente (dopo un kill per cap il gruppo sta già morendo).

**Durata attesa del run completo:** circa 10–11 h con due worker (ETA del driver sul pilota 2).


## 10. Fase di sensibilità (dichiarata dopo il run principale, prima di eseguirla)

Il run principale (`results/rp1_repair`, hash `02f3ef4459467c69`, 3.570 unità, 10 dicembre 08:37–20:01) resta il risultato "come rilasciato". Nell'analisi sono emersi due limiti di configurazione degli strumenti su lazo che non sono proprietà del paradigma:

- **LTL-Sketcher, limite di dimensione.** Il rilascio fissa `global_variables.maximumSize = 30`: la soluzione completa, sketch compreso, deve avere meno di 30 nodi. 87 dei 170 task hanno t(φ*) con almeno 30 nodi (tutti i 20 di k=4 e k=8; da 2 a 8 negli altri). A mano, le unità `exhausted` a k=4 e k=8 danno SAT al controllo di esistenza del tool ma nessuna soluzione entro 30 nodi (sketch di 40–93 nodi); le `exhausted` con rumore sono invece UNSAT, come previsto (nessuna tolleranza).
- **ATLAS, scope.** Lo scope del run principale è nodi di t(φ0) + variabili + 6. In 153 unità su 510 (più 46 senza informazione perché uccise dal cap) t(φ*) non ci sta; a k=1, 9 task su 10.

Varianti, applicate cambiando attributi dei moduli a runtime (`experiments/rp1_repair/sens.py`), senza toccare i file del run principale:
- **S-SK:** LTL-Sketcher con `maximumSize = 200`, sui 87 task con |t(φ*)| ≥ 30 × 3 bracci = 261 unità. Sugli altri task il bersaglio sta sotto il limite di default, quindi il default non può cambiare l'esito.
- **S-AT:** ATLAS con lo scope allargato quanto basta a contenere t(φ*) (conoscenza oracolo della dimensione del bersaglio, come lo sketch oracolo di LTL-Sketcher), sui 57 task in cui non ci stava × 3 bracci = 171 unità.

Stesso benchmark, bracci, budget (60 s), CPU (2, 4), cap di 2,5 GiB sull'albero e cap di wall (180 s) del run principale. Uscite in `results/rp1_repair_sens/units.jsonl`. Il report riporta entrambe le versioni; i verdetti su H5 tengono conto della sensibilità.

Prova a mano prima del lancio: k=4|0, A1, S-SK → `found` in 10,9 s (nel run principale `exhausted`); k=1|0, A1, S-AT → `found` in 10,9 s con scope 28. Durata attesa: circa 1,5 h.

**Rilancio dopo la fase di sensibilità (dichiarato prima di eseguirlo).** 9 unità S-AT su 171 sono finite in `error`: 8 con la JVM uccisa da SIGKILL e una con `SATAbortedException` (il suo `open-wbo` ucciso). `dmesg` registra uccisioni dell'OOM killer globale del kernel su `java` e `open-wbo`, con lo swap pieno: due worker da 2,5 GiB più gli altri processi della macchina superavano la RAM prima del cap per unità. Queste 9 unità si rieseguono una alla volta (un solo worker, CPU 2, stesso cap e stesso budget), aggiunte allo stesso `units.jsonl` con `"rerun": "serial after kernel OOM"`; l'analisi usa l'ultimo record per unità.
