# CR3: protocollo preregistrato

Workstream CR3 del [piano di dicembre](PIANO-ATTACCO-2026-12.md): la GPU. Scritto il 10 dicembre 2026, dopo la fine di CR2 e prima di qualsiasi misura su GPU. Recepisce le decisioni dell'autore del 10 dicembre (hardware Colab, costruzione su Colab, metodi, bracci di fusione, domanda principale), che prevalgono sul testo del piano dove differiscono.

- **Codice:** `experiments/cr3_gpu/` (driver, worker, runner, derive, preparazione di BPIC).
- **Notebook:** `notebooks/CR3_colab.ipynb`, eseguibile su Colab con "Esegui tutto".
- **Risultati:** su Google Drive, in `MyDrive/nesy_cr3/<run_id>/`. Alla fine l'autore li copia in `results/cr3_gpu/<run_id>/`, dove si congelano.
- **CR1 e CR2:** nessun loro file viene modificato. CR3 li importa così come sono: famiglie, generatori di tracce, riferimenti, costruzioni, regola di misura a regime.

## 1. Domanda e ipotesi

**Domanda principale** (decisione 5 dell'autore). Quanto sposta la GPU il crossover end-to-end K\* sulle famiglie a formula singola vicine al muro di costruzione (`delayG`, `nestedG`, `delayF`)? Su queste famiglie gli automi locali coincidono con il DFA globale. BPIC 2017 resta come ancora su dati reali.

CR3 **non** mette alla prova la frase "come gli automi locali, ma su GPU": CR2 ha già mostrato che sulle congiunzioni gli automi locali battono la rete.

Le previsioni vengono da CR1, CR2 e dall'aritmetica dei kernel, e servono a rendere visibili gli scostamenti.

- **G0 (correttezza; binario).** Il gate della sezione 6 passa. In ogni cella, ogni metodo su ogni dispositivo e braccio dà gli stessi bit *stop-now* e lo stesso verdetto finale del riferimento. Una sola discrepanza ferma il driver: è un bug, non un risultato.
- **H1 (la rete su GPU contro la CPU della stessa VM).**
  - *Latenza (b=1):* la GPU in eager non accelera la rete, perché ogni passo lancia circa 120 kernel minuscoli. Previsione: costo per traccia sulla GPU tra 0,5 e 2 volte quello della CPU a 1 thread.
  - *Throughput (b ≥ 1.024):* la GPU è almeno 10 volte più veloce della CPU a 1 thread, su BPIC e vicino al muro.
- **H2 (spostamento di K\*, la domanda principale).**
  - *Ambito:* `delayG` k ∈ {20, 21} e `nestedG` k ∈ {17, 18}, a b ≥ 1.024.
  - *Previsione:* l'intervallo di K in cui la rete è il metodo più economico end-to-end si allarga di almeno 10 volte quando sono ammesse le configurazioni GPU, rispetto alle sole configurazioni CPU della stessa VM.
  - *Ordini di grandezza:* in CR2 K\* valeva circa 9×10⁵ a b=128, su CPU. Contro i baseline principali la previsione è K\* ≥ 10⁷, oppure "la rete vince sempre". Contro i controlli di tecnica standard su GPU (`DFA_batch`, `local_batch`) lo spostamento previsto è minore: la gather sulla GPU accelera anch'essa.
- **H3 (BPIC, ancora).** La GPU non cambia il vincitore su BPIC: la tabella Spot o i controlli batch su GPU vincono per ogni K e ogni b. A b=8.192 il divario fra rete e `DFA_batch`, entrambi su GPU, resta fra 3× e 30×.
- **H4 (controcaso `delayF`).** La GPU non cambia il vincitore contro la tabella Spot e contro gli automi locali, a nessun b e a nessun K. Contro DeepDFA la rete vince da k ≥ 8, come su CPU.
- **H5 (CUDA graphs).**
  - *Previsione:* i graph riducono a b=1 il costo per traccia di ogni metodo torch su GPU. Il guadagno relativo è maggiore per la rete, che lancia più kernel per passo: fra 3× e 10× per la rete, fra 1,5× e 4× per `DFA_batch`.
  - *Effetto sulle altre ipotesi:* non cambiano i verdetti di H2 e H3.
  - *Se la cattura fallisce* per un metodo, la cella si registra come `capture_error`: è un risultato e si riporta.
- **H6 (DeepDFA su GPU).**
  - A n piccolo DeepDFA è il metodo che guadagna di più dalla GPU, perché fa prodotti densi.
  - A n ≈ 4×10³ (`delayG` 12, `delayF` 12) il replay resta più lento di quello della rete su GPU. Il `step` rilasciato ricalcola a ogni passo la softmax su tutte le |Σ|·|Q|² transizioni.
  - Su una L4 entra in memoria fino a b=128 e non a b=1.024.

## 2. Carichi

| Carico | Taglie | Formula | Note |
|---|---|---|---|
| BPIC 2017 | — | modello Winkler `bpic2017_loan__i0.75__s0.8`, 478 vincoli | 31.509 tracce; DFA minimo di 24 stati; rete con 541 radici |
| `delayG` | 4, 8, 12, 16, **18, 20, 21**, 24, 64 | G(a → Xᵏ b) | muro di Spot a 22 (CR2) |
| `nestedG` | 4, 8, 12, **16, 17, 18**, 24, 64 | G(a → Xᵏ(b ∨ X³ c)) | muro di Spot a 19 (CR2) |
| `delayF` | 4, 8, **10, 12** | F(a ∧ Xᵏ b) | controcaso: il muro è quello della rete (806 s a k=13 in CR2) |

- **Taglie vicine al muro** (in grassetto): dalla tabella finale dei muri di CR2 (`results/cr2_construction_wall/derived/walls.csv`, 2,5 GiB di RSS e 900 s). Si includono sia l'ultima taglia costruita sia una taglia più sotto (`delayG` 20, `nestedG` 17): vicino al muro il picco di RSS di Spot è di 2,1–2,3 GiB, e su un'altra macchina potrebbe superare il cap.
- **Oltre il muro** (`delayG` 24 e 64, `nestedG` 24 e 64) c'è solo la rete. Servono a misurarne il replay su GPU dove nessun metodo generale si costruisce.
- **Costruibilità.** Un metodo entra nella griglia solo alle taglie a cui CR2 lo ha costruito:
  - tabella Spot e automi locali: `delayG` ≤ 21, `nestedG` ≤ 18, `delayF` ≤ 13;
  - DeepDFA: `delayG` ≤ 12, `nestedG` ≤ 8, `delayF` ≤ 12.

  Il muro non si rimisura in CR3. Se su Colab una costruzione supera il cap, si registra come `cap` e vale la regola di stop di CR2.
- **Tracce sintetiche.** Il generatore è quello di CR2 (`families_cr2.timing_traces`, lunghezza 2k+10, trigger precoce, risposta presente e assente al passo esatto). Si generano 8.192 tracce per seme, e ogni cella usa le prime N(b) = max(256, b).
- **Tracce BPIC.** Si usa la permutazione congelata di WS-A e CR1 per seme e se ne prendono le prime N(b). In ogni batch il padding arriva alla lunghezza massima del batch, come in CR1.
- **Semi.** 1103, 2207 e 3301: una ripetizione per seme.

## 3. Metodi

| Metodo | Cosa è | Dispositivi | Ruolo |
|---|---|---|---|
| `DFA` | tabella Spot 2.16.3 (`ltlf2dfa`, MTDFA, minimizzata) percorsa da un ciclo Python per traccia (CR2 `TableLoop` = CR1 `DFA`) | solo CPU | **confronto principale** |
| `DeepDFA` | DeepDFA rilasciato @ e74c5f5, inizializzato dalla stessa tabella Spot; `step` rilasciato a temperatura 10⁻³ | CPU, GPU | **confronto principale** |
| `DFA_batch` | la stessa tabella, una gather torch per cella (CR2 `TableGather`) | CPU, GPU | controllo di tecnica standard, sezione separata |
| `local_batch` | automi locali impilati, una gather per cella (CR2 `LocalGather`) | CPU, GPU | controllo di tecnica standard, sezione separata |
| `root_vec` | la rete fattorizzata vettorizzata di CR1, CSR | CPU, GPU | metodo in studio |

**Dettagli dichiarati.**

- **Runner di CR3.** Sono riscritture, parametriche nel dispositivo, dei cicli di replay di CR1 e CR2, operazione per operazione (`experiments/cr3_gpu/runners.py`). Gli adattatori di CR1 e CR2 creano i tensori su CPU, e il modulo rilasciato di DeepDFA fissa il dispositivo all'import. Il gate verifica su CPU che ogni runner dia bit identici all'adattatore che riscrive, cella per cella, padding compreso.
- **`DFA` resta solo su CPU.** Nessuno strumento rilasciato percorre una tabella Spot su GPU; la sua versione su GPU è `DFA_batch`, che è un controllo.
- **DeepDFA.**
  - La costruzione cronometrata è quella di CR1: tabella Spot più `initFromDfa` rilasciato, su CPU.
  - Le unità di misura caricano gli stessi tensori per scatter dalla tabella salvata. Il gate verifica l'uguaglianza esatta con `initFromDfa`.
  - Il forward è lo `step` rilasciato, non modificato, inclusa la softmax sull'intero tensore delle transizioni a ogni passo. Non si ottimizza.
- **`local_batch` sulle famiglie a formula singola.** L'unico automa locale è la tabella globale: stessa chiamata a Spot sulla stessa formula. Costruzione e artefatto sono quelli del DFA globale. Su BPIC gli automi locali sono 478 tabelle Spot.
- **Fuori da CR3.** Lydia, che in CR2 entra solo con la costruzione e il cui replay non è misurato. Il buffer scritto a mano, che è un controllo Python di CR2 e non ha una versione GPU. ProgMon, di cui non sono disponibili né il codice né le istanze.

## 4. Bracci, dispositivi e misure

- **Bracci su GPU.** Sono identici per ogni metodo torch.
  - `eager`: braccio principale.
  - `cudagraphs`: un unico wrapper generico (`CudaGraphArm`). Per ogni forma di input fa due chiamate di riscaldamento su uno stream separato, poi una cattura; da lì in avanti copia gli input nei buffer statici e chiama `replay`. Le copie stanno dentro la regione cronometrata. Per DeepDFA il wrapper avvolge la funzione che chiama lo `step` rilasciato, senza modificarlo.

  Niente `torch.compile`, niente kernel scritti a mano.
- **CPU della stessa VM**, sempre in eager.
  - *1 thread*, fissato con `taskset`: è il riferimento principale, come in CR1 e CR2.
  - *Tutte le vCPU*: solo per i metodi torch e per b ≥ 128. È un braccio secondario dichiarato: risponde alla domanda "GPU contro un solo core".
- **Le due misure.** Si fanno su ogni cella, in sola modalità *prefix*: il verdetto *se finisse ora* a ogni cella più quello finale. La modalità *final* è già in CR1.
  - **End-to-end:** bit NumPy in ingresso, verdetti NumPy in uscita. Comprende decodifica, copia host→device, replay e copia device→host: il contratto di CR1 e CR2.
  - **Sul dispositivo:** input già codificati e già sul dispositivo, output lasciati sul dispositivo.

  Ogni chiamata cronometrata termina con `torch.cuda.synchronize()`, e prima di leggere il timer si sincronizza.
- **Batch.**
  - Latenza: b=1.
  - Throughput: b ∈ {16, 128, 1.024, 8.192}.
  - Ogni cella elabora N(b) = max(256, b) tracce in ⌈N/b⌉ batch.
- **Procedura di una cella.**
  1. Un passaggio di riscaldamento, oppure di cattura per i graph: una chiamata per ogni forma di input distinta, non cronometrata. Il tempo di cattura si registra.
  2. End-to-end: primo replay, poi replay a regime con la regola congelata di WS-A (`common_cr1.measure`): 2 riscaldamenti e 7 blocchi sotto 5 s, 3 blocchi fra 5 e 60 s, 1 blocco fra 60 e 120 s, nessuno sopra.
  3. Sul dispositivo: primo replay più replay a regime, con la stessa regola.

  Costo per traccia: la mediana a regime divisa per N, oppure il primo replay se il regime non è misurato.
- **Celle lente** (dichiarato, vale per ogni metodo).
  - Se il primo replay end-to-end supera 300 s, la misura sul dispositivo non si fa: su CPU differisce dall'end-to-end per decodifica e copie, che sono trascurabili rispetto a quei tempi.
  - Il controllo degli output sul dispositivo si salta se il primo replay sul dispositivo supera 60 s. Il controllo end-to-end, sulla stessa funzione, resta.
- **Costruzione.**
  - Si cronometra a parte, sulla CPU della stessa VM, con CUDA nascosto, 1 thread fissato, e con i cap di CR2: 2,5 GiB di RSS sull'albero di processi e 900 s.
  - Si fanno 3 ripetizioni, con la regola di budget di CR2: se la ripetizione 0 supera 400 s se ne fanno 2, se supera 1.200 s una sola.
  - La ripetizione 0 salva l'artefatto (tabella, tabelle locali, grafo della progression) su Drive.
- **Costo C usato per K\*.** È la somma di:
  - la costruzione;
  - l'inizializzazione sul dispositivo: copia della tabella, costruzione della rete sul dispositivo o caricamento dei tensori di DeepDFA;
  - la cattura, solo nel braccio graph.

  L'inizializzazione del contesto CUDA (`cuda_init_s`) si registra a parte e non entra in C, come l'import di torch in CR2.
- **Memoria.**
  - Le unità di misura hanno un cap di sicurezza sulla RSS dell'host pari a min(8 GiB, 60% della RAM).
  - Fattibilità di DeepDFA su CPU: la regola di CR1 e CR2 (working set del passo + 600 MB < 2,5 GiB).
  - Fattibilità di DeepDFA su GPU: working set del passo < 90% della memoria del dispositivo.
  - Un OOM CUDA si registra come `cap`, e i b più grandi della stessa unità come `not_run`.

## 5. Metriche e tabelle derivate

`experiments/cr3_gpu/derive.py` produce i file seguenti in `derived/`:

- `construction.csv`: per carico e metodo, mediana, minimo e massimo della costruzione sulla CPU della VM.
- `replay.csv`: per (carico, metodo, dispositivo, braccio, thread, b), il costo per traccia end-to-end e sul dispositivo (mediana, minimo e massimo sulle ripetizioni), il primo replay a freddo, l'inizializzazione sul dispositivo, la cattura, il padding e il picco di memoria sul dispositivo.
- `speedup.csv`: GPU (eager e graph) contro la CPU a 1 thread e a tutte le vCPU, per entrambe le misure.
- `crossover.csv`: ogni configurazione della rete contro ogni configurazione di baseline, con costo C + K·r, K\* e verdetto (regola di CR2: sotto, sopra, sempre, mai). Ci sono anche la versione conservativa (C e r peggiori per la rete, migliori per il baseline) e quella ottimistica.
- `kstar_shift.csv`: per carico e b (più la variante "b migliore", in cui ogni configurazione sceglie il proprio b), l'intervallo di K ∈ [1, 10⁸] in cui la rete è il metodo più economico end-to-end, calcolato in tre modi:
  - con le sole configurazioni CPU;
  - con la GPU ammessa;
  - nella versione conservativa.

  Il calcolo si fa una volta contro i soli baseline principali e una volta con i controlli aggiunti.
- `regime_map.csv`: il vincitore a K ∈ {10², …, 10⁷} (più l'intero log per BPIC), con la sola CPU e con la GPU ammessa, e il flag `gpu_changes_winner`.
- `gate_summary.json` e un `summary.md` automatico.

## 6. Correttezza (parte `gate`, prima di tutto il resto)

1. `pytest tests/test_progression_vectorized.py` sulla VM, con la GPU visibile: comprende i test di lockstep su CUDA di CR1.
2. Riferimento BPIC: la tabella Spot sull'intero log (1.202.267 prefissi), salvata una volta. I codici di BPIC devono coincidere con gli array congelati (sha256 di `codes` e `lengths`), altrimenti ci si ferma.
3. Per BPIC (2.048 tracce) e per le famiglie alle taglie del gate di CR2 (`delayG` 1, 3, 8; `nestedG` 1, 2, 5, 8; `delayF` 1, 3, 6), su tracce cronometrate e tracce di gate:
   - ogni runner di CR3 su CPU contro l'adattatore di CR1 o CR2 che riscrive, cella per cella, padding compreso;
   - ogni runner su CPU in eager, su GPU in eager e su GPU con i graph, contro il riferimento (WS-A, valutatore LTLf di CR2, tabella Spot), sia end-to-end sia sul dispositivo;
   - `root_vec` su GPU (eager e graph) contro `root_vec` su CPU: **bit identici** su ogni cella, padding compreso;
   - i tensori di DeepDFA caricati per scatter contro quelli scritti da `initFromDfa` rilasciato: uguaglianza esatta. La softmax a temperatura 10⁻³ deve dare 0 e 1 esatti su ogni dispositivo.
4. In ogni cella della griglia, gli output si confrontano con il riferimento fuori dalla regione cronometrata.

Ogni discrepanza ferma il driver. Un errore di cattura dei graph si registra e non ferma il gate, ma il braccio graph di quel metodo risulterà `capture_error`.

## 7. Ambiente, esecuzione e ripresa

- **Hardware.** Colab Pro, con GPU L4 di preferenza e T4 come ripiego. Il modello effettivo, il driver, la CPU, le vCPU e la RAM si registrano in ogni record e in `env.json`.
- **Software.**
  - Il torch già presente su Colab, con versione e CUDA registrate.
  - Spot 2.16.3 da conda-forge con micromamba, in un prefisso separato, collegato al percorso che il codice congelato si aspetta (`data/spot-2.16.3/bin/ltlf2dfa`).
  - DeepDFA dal submodule pinnato (e74c5f5) e pythomata 0.3.2.
- **BPIC.**
  - `experiments/cr3_gpu/prep_bpic.py` scarica il log da 4TU con controllo MD5 e applica la pipeline congelata (`slim_xes.py`, poi `reallog_prep.py`).
  - Il risultato deve coincidere con gli array congelati.
  - La copia verificata si conserva su Drive.
- **Ordine.** gate → bpic → synth → cpu-ref → derive. Dentro una parte vengono prima le costruzioni, poi le unità di misura, dalla più economica alla più costosa. Un'unità di misura vale (carico, metodo, dispositivo, braccio, thread, ripetizione); dentro, una cella per b.
- **Processi e cap.**
  - Ogni unità gira in un processo nuovo.
  - Con un thread il processo è fissato al core 1.
  - Un watchdog controlla la RSS dell'albero di processi.
  - Timeout: 3.600 s per unità e 1.200 s per cella.
- **Registri e ripresa.**
  - JSONL append-only su Drive (`raw/{gate,build,timing,units,discrepancies}.jsonl`), con flush e fsync a ogni riga. Una riga per cella.
  - Alla ripresa (`--resume`) si saltano le celle registrate con uno stato finale (`ok`, `cap`, `timeout`, `not_run`, `capture_error`) e un ambiente invariato.
  - Le chiavi d'ambiente sono: hash del codice, versioni di Python, torch, CUDA e numpy, CPU, numero di vCPU, GPU, driver, Spot. Se cambiano, la cella si rifà e la differenza va in `discrepancies.jsonl`.

  Una nuova sessione su un altro tipo di GPU o di CPU rifà quindi le celle di misura. Conviene tenere lo stesso tipo di runtime.
- **Limiti di Drive.** Drive sincronizza in modo asincrono: se la VM muore, le ultime righe possono andare perse, e allora si rifanno.
- **Stop.** `gate_fail`, `output_mismatch` ed `error` fermano il driver.
- **Portatile.** Solo un test di fumo minuscolo, su CPU, senza misure in corso (`--smoke`). I suoi numeri non sono risultati.

## 8. Durata e budget

La stima statica del driver (`driver.py --plan`) usa i costi di CR2 dove esistono e, altrove, costi per passo approssimati. Va presa come ordine di grandezza; `--status` la ricalibra sulle unità già finite.

Stima statica (`--plan`, 10 dicembre, non calibrata, con i tempi della CPU del portatile):

| Parte | Unità | Celle | Stima |
|---|---:|---:|---:|
| gate | 13 | — | 0,2–0,3 h (478 costruzioni Spot per gli automi locali di BPIC) |
| costruzioni (condivise fra le parti) | 153 | — | ≈ 1,6 h |
| bpic (GPU) | 24 | 120 | ≈ 0,3 h |
| synth (GPU) | 384 | 1.920 | ≈ 5 h (pesano la rete a b=1 e DeepDFA a n ≈ 4×10³) |
| cpu-ref (CPU) | 462 | 1.902 | ≤ 8,5 h, di cui ≤ 4,8 h per DeepDFA a n ≈ 4×10³ prima della regola di budget, che lo porta a 1–2 ripetizioni |

Il totale previsto è di 12–17 ore di runtime. La CPU di Colab può essere più lenta di quella del portatile, e le parti si possono distribuire su più sessioni grazie alla ripresa. La stima calibrata sulle prime unità (`--status`) va nel report. Il notebook stampa `--status` prima e dopo ogni parte.

## 9. Lancio e ripresa

Si apre `notebooks/CR3_colab.ipynb` su Colab, si sceglie il runtime GPU L4 e si fa "Esegui tutto".

- **Prima del lancio:** nei Secrets di Colab serve `GITHUB_TOKEN`, un token di sola lettura sul repo privato.
- **Celle del notebook, in ordine:**
  1. configurazione;
  2. Drive;
  3. clone allo SHA pinnato e submodule DeepDFA;
  4. Spot con micromamba;
  5. dipendenze;
  6. `env.json`;
  7. BPIC;
  8. le parti, una per cella: gate, poi bpic, synth e cpu-ref, ognuna con `--resume`;
  9. derive.
- **Se la sessione cade,** "Esegui tutto" riprende dall'ultima cella registrata.
- **Stato:**

  ```bash
  python experiments/cr3_gpu/driver.py --out <cartella su Drive> --status
  ```

## 10. Cosa conta come risultato

- **G0** si giudica sul gate e sui controlli di ogni cella.
- **H1–H6** si giudicano sulle tabelle derivate.
- **Criterio della domanda principale.** La tesi "la GPU cambia il vincitore" è sostenuta se esiste almeno un carico vicino al muro, fra `delayG` 18–21 e `nestedG` 16–18, e un b in cui vale questo:
  - il K massimo fino a cui la rete è la più economica, **in versione conservativa con la GPU ammessa**, supera il K massimo **con la sola CPU** (stessa VM, stessi baseline, stessi controlli);
  - l'intervallo di K in cui il vincitore cambia interseca [10², 10⁷].

  Si riporta il fattore di spostamento. Lo spostamento si dice "rilevante" se è almeno 10×.
  - Il verdetto si dà due volte: contro i soli baseline principali (tabella Spot e DeepDFA) e con i controlli di tecnica standard aggiunti (`DFA_batch` e `local_batch` su CPU e GPU).
  - Se il criterio non vale in nessun regime, la tesi "in più c'è la GPU" cade per il monitoraggio crisp, e il report lo dice.
- **BPIC e `delayF`** si riportano comunque, come ancora e controcaso.
- **Il braccio CUDA graphs** si riporta accanto all'eager, senza sostituirlo. Se cambia un verdetto rispetto all'eager, lo si dice esplicitamente.

## 11. Deviazioni dichiarate rispetto al piano

- **Hardware:** Colab Pro (L4, oppure T4), non la RTX 3050 del portatile. È una decisione dell'autore, e la macchina è la stessa per costruzione e replay.
- **`DFA` solo su CPU:** non esiste una versione rilasciata su GPU della tabella Spot. La gather su GPU è riportata come controllo.
- **Ciò che CR3 non include:** Lydia, il buffer e la modalità *final*.
- **Caricamento di DeepDFA per scatter** nelle unità di misura, verificato identico nel gate. La costruzione cronometrata resta quella rilasciata.
- **Regole per le celle lente:** quelle della sezione 4.
- **Cap di sicurezza** per le unità di misura: 8 GiB, oppure il 60% della RAM se è minore. La costruzione mantiene i 2,5 GiB di CR2.
