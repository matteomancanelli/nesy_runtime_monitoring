# CR2: protocollo preregistrato

Workstream CR2 del [piano di dicembre](PIANO-ATTACCO-2026-12.md): lo studio sul limite di costruzione e i punti di crossover. Scritto il 9 dicembre 2026, prima del lancio, mentre CR1 misurava ancora. Il codice è in `experiments/cr2_construction_wall/`; i risultati vanno in `results/cr2_construction_wall/`. Nessun risultato congelato viene riscritto, e nessun file di CR1 viene modificato: CR2 importa gli adattatori di CR1 (`experiments/cr1_vectorized/methods.py`) e la rete vettorizzata così come sono.

**Autorizzazione.** L'autore ha chiesto, il 9 dicembre verso le 02:30, di accodare CR2 a CR1 e di farlo partire senza attendere la sua approvazione. Il lancio avviene con `run_after_cr1.sh` (sezione 8).

## 1. Domande e ipotesi

Il piano fissa un solo criterio: il contributo regge se, su almeno una famiglia *non* risolta dagli automi locali, la rete vince end-to-end in un intervallo di K realistico, e se il controcaso è documentato. Le previsioni sotto vengono da CR1 e da WS-A e servono a rendere visibili gli scostamenti.

- **G0 (correttezza; binario).**
  - I riferimenti concordano fra loro alle taglie del gate (sezione 4).
  - In ogni unità della griglia, ogni metodo dà gli stessi bit *stop-now* e lo stesso verdetto finale del riferimento, sulle tracce cronometrate e sulle tracce di gate.
  - Una sola discrepanza ferma il driver: è un bug, non un risultato.
- **H1 (muro di costruzione).** Il DFA globale di Spot e quello di Lydia si fermano (cap di memoria o timeout) a una taglia finita su `resp`, `delayG` e `nestedG`. La rete si costruisce fino alle taglie più grandi della griglia, in meno di qualche secondo.
  - *Previsione:* Spot si ferma a `resp` n ≈ 11–12 e a `delayG` k ≈ 22–24 (in CR1, con il vecchio cap su `RLIMIT_AS`, si fermava a n=16 e a k=24); `nestedG` k ≈ 17–20.
  - *`declare_mix`:* nessuna previsione.
- **H2 (controcaso).** Su `delayF` = F(a ∧ X^k b) la costruzione della rete cresce come 2^k e si ferma (900 s) a k ≈ 12–13, mentre Spot costruisce in meno di un secondo. Va mostrato.
- **H3 (automi locali).**
  - Su `resp` e `declare_mix`, cioè congiunzioni, gli automi locali si costruiscono in tempo circa lineare in n. Nel replay costano quanto la rete o meno, quindi lì la rete non vince.
  - Su `delayG` e `nestedG`, formule singole, gli automi locali coincidono con il DFA globale e incontrano lo stesso muro.
- **H4 (criterio del piano).** Su `delayG` e `nestedG`, vicino al muro, la rete vince end-to-end contro ogni baseline che si costruisce fino a K* ≥ 10⁵ tracce. Oltre il muro è il solo metodo generale che gira.
  - *Previsione:* a `delayG` k=21 Spot costa circa 77 s, la rete circa 0,04 s, e il divario di replay è dell'ordine di 0,1 ms per traccia a b=128, quindi K* ≈ 10⁵–10⁶.
  - *Intervallo realistico, dichiarato:* K da 10² a 10⁶. BPIC 2017 ha 31.509 tracce.
- **H5 (controllo dichiarato).** Il buffer simbolico scritto a mano per le famiglie a ritardo batte tutti, a ogni taglia. È un controllo, non un concorrente: mostra quanto costa un circuito specializzato per la famiglia, non un compilatore generale.

## 2. Famiglie

| Famiglia | Formula | Alfabeto | Tracce | Risolta dagli automi locali? |
|---|---|---|---|---|
| `resp` (WS-A) | ⋀ᵢ G(aᵢ → F bᵢ), n congiunti | one-hot, 2n attività + "altro" | L = 32, lettera uniforme | sì (un DFA a 2 stati per congiunto) |
| `delayG` (WS-A) | G(a → Xᵏ b) | booleano {a, b} | L = 2k+10 | no (una formula) |
| `delayF` (controcaso, WS-A) | F(a ∧ Xᵏ b) | booleano {a, b} | L = 2k+10 | no |
| `nestedG` (nuova) | G(a → Xᵏ(b ∨ Xʲ c)), j = 3 | booleano {a, b, c} | L = 2(k+j)+10 | no |
| `declare_mix` (nuova) | n vincoli Declare su attività condivise | one-hot | L = 32 | sì |

Dettagli:
- **Tracce a ritardo.**
  - Il trigger `a` è forzato presto, a t₀ ∈ [0, 5), e ha poi probabilità 0,1 per passo; `b` e `c` hanno probabilità 0,5.
  - Al passo esatto t₀+k la risposta `b` è presente nelle tracce pari e assente nelle dispari.
  - In `nestedG`, nelle tracce dispari, `c` al passo t₀+k+j è presente in metà dei casi e assente nell'altra metà.
  - Così ogni obbligo matura anche a k=64, e ci sono casi con la risposta presente e assente al passo esatto.
- **`declare_mix`.**
  - I vincoli sono i primi n di un'unica sequenza con seme fisso (20261209), quindi le taglie sono annidate.
  - Gli otto template sono le codifiche Winkler/BPIC già usate da WS-A: response, precedence, alternate response, alternate precedence, chain response, chain precedence, not chain response, responded existence.
  - Il vincolo i sceglie due attività distinte da un insieme di i/2+2 attività, quindi le attività sono condivise. I duplicati si ripescano.
  - Ogni template è soddisfatto da una traccia di sole lettere "altro", quindi ogni congiunzione è soddisfacibile.
- **Taglie della griglia.**

  | Famiglia | Taglie |
  |---|---|
  | `resp` | 2, 4, 6, 8, 10, 11, 12, 16, 24, 32, 48, 64 |
  | `delayG` | 1, 4, 8, 12, 16, 18, 20, 21, 22, 24, 28, 32, 40, 48, 64 |
  | `delayF` | 1, 2, 4, 6, 8, 9, 10, 11, 12, 13 |
  | `nestedG` | 1, 2, 4, 8, 12, 14, 16, 17, 18, 19, 20, 24, 32, 48, 64 |
  | `declare_mix` | 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 64 |

## 3. Metodi e versioni

Tutti i metodi ricevono lo stesso input: bit booleani (b, L, |atomi|) più le lunghezze. Restituiscono lo stesso output: il verdetto *stop-now* dopo ogni cella e il verdetto finale. Non c'è terminazione anticipata per nessuno, e la decodifica avviene dentro la regione cronometrata. Un *gruppo* si costruisce una volta per unità. La costruzione di un metodo è la costruzione condivisa del gruppo più l'inizializzazione propria del metodo.

| Gruppo | Metodi | Cosa è | Ruolo |
|---|---|---|---|
| `global` | `DFA`, `DFA_batch` | Spot 2.16.3 `ltlf2dfa` (MTDFA), poi parse HOA e minimizzazione: la pipeline di WS-A e CR1. Replay con un ciclo Python per traccia, oppure con una gather torch per cella. | confronto principale |
| `lydia` | `lydia` | Lydia (`/usr/local/bin/lydia`, binario rilasciato), sola costruzione (`-s`) | confronto principale, accanto a Spot |
| `local` | `local`, `local_batch` | un DFA Spot per vincolo (automi locali, stile Maggi); *stop-now* = AND dei bit locali. Ciclo Python, oppure tabelle impilate con una gather per cella. | baseline richiesta dal piano |
| `deepdfa` | `DeepDFA` | DeepDFA rilasciato @ e74c5f5, inizializzato dalla stessa tabella Spot (l'adattatore di CR1) | rappresentazione neurale tensoriale |
| `root_vec` | `root_vec` | la rete fattorizzata vettorizzata di CR1 (CSR) | metodo in studio |
| `buffer` | `buffer` | registro a scorrimento simbolico scritto a mano per famiglia, ciclo Python per traccia; solo famiglie a ritardo | controllo dichiarato |

Per Lydia il replay non si misura. Il suo DFA è lo stesso DFA minimo a meno di isomorfismo, ma estrarne la tabella non fa parte del binario. La curva end-to-end di Lydia usa quindi la costruzione di Lydia più il replay della tabella Spot, ed è dichiarata come limite inferiore.

ProgMon non entra in CR2: le istanze e il codice non sono disponibili (CR4 li chiede per email).

## 4. Correttezza

- **Fase `gate`, prima della griglia.**
  - `pytest tests/test_progression_vectorized.py`.
  - Per ogni famiglia, alle taglie del gate (`resp` 2, 4, 6; `delayG` 1, 3, 8; `delayF` 1, 3, 6; `nestedG` 1, 2, 5, 8; `declare_mix` 4, 8, 12), sulle tracce cronometrate e di gate:
    - il valutatore LTLf diretto contro i valutatori diretti di WS-A, dove esistono;
    - il valutatore LTLf contro la tabella Spot;
    - il buffer contro il valutatore.
  - Ogni discrepanza ferma il driver.
- **Riferimento della griglia.**
  - Per `resp`, `delayG` e `delayF`: i valutatori diretti di WS-A (`experiments/crisp/families.py`).
  - Per `nestedG` e `declare_mix`: il valutatore LTLf diretto (`families_cr2.LTLfEvaluator`). Implementa la semantica LTLf su tracce finite a ogni prefisso: X forte falso all'ultima posizione, X debole vero. Condivide con la rete soltanto il parser; nulla con Spot, Lydia, la progression o i monitor.
- **In ogni unità `cell`.** Ogni metodo del gruppo produce l'output *prefix* e *final*, che si confronta con il riferimento, fuori dalla regione cronometrata. Una discrepanza dà `output_mismatch` e il driver si ferma.

## 5. Metriche

- **Costruzione.** Secondi per metodo, come mediana sulle ripetizioni. Si registrano anche gli stadi (Spot, parse HOA, minimizzazione; grafo e rete), la RSS di picco dell'albero di processi, gli stati del DFA (Spot minimo, Spot grezzo, Lydia, somma e massimo degli automi locali) e le dimensioni della rete.
- **Replay.** Per b ∈ {1, 16, 128}, in modalità *prefix*: 256 tracce in ⌈256/b⌉ batch.
  - Si misura il primo replay e poi i replay a regime con la regola congelata di WS-A (`common_cr1.measure`): 2 warm-up e 7 blocchi sotto 5 s, 3 blocchi fra 5 e 60 s, 1 blocco fra 60 e 120 s, nessuno sopra.
  - Costo per traccia r_b: la mediana a regime divisa per 256, oppure il primo replay se il regime non è misurato.
  - Si registrano le celle offerte e quelle elaborate. La modalità *final* è in CR1 e qui non si ripete.
- **End-to-end.** costo(K, b) = C + K · r_b, per K da 1 a 10⁷.
  - Crossover K* per ogni famiglia, taglia, b e baseline. L'intervallo si ottiene da min e max di C e r_b sulle ripetizioni.
  - Il modello è lineare in K perché ogni metodo processa le tracce in modo indipendente, una volta costruito. Non si fa alcuna estrapolazione oltre il muro: dove la baseline non si costruisce, la cella è "solo la rete".
- **Tabella dei muri.** Per famiglia e metodo, la prima taglia con `cap` alla ripetizione 0, con il motivo (memoria o timeout) e lo stadio.

## 6. Ambiente, cap e ripresa

- **Macchina.** Portatile Windows con WSL2, 20 CPU logiche, 7 GiB di RAM visibili a WSL, RTX 3050 da 4 GiB (non usata: CR2 è solo CPU; la GPU è CR3).
- **Ambiente software.** `data/venv-deepdfa` con Python 3.11.15, torch 2.6.0+cu124 e numpy 2.4.4; Spot 2.16.3 e Lydia come da manifest.
- **Esecuzione.**
  - Un'unità alla volta, ciascuna in un processo nuovo, `taskset -c 2` (lo stesso core di CR1), 1 thread.
  - Nessun test né sviluppo in parallelo durante le misure.
- **Memoria: lo stesso criterio per tutti.**
  - La RSS dell'albero di processi del worker, figli Spot e Lydia compresi, ha un cap di 2,5 GiB, verificato ogni 0,2 s.
  - Sui figli Spot e Lydia resta un `RLIMIT_AS` di 6 GiB, solo come rete di sicurezza per la macchina.
  - *Deviazione dichiarata rispetto a WS-A e CR1:* lì Spot aveva `RLIMIT_AS` 2,5 GiB e un timeout di 180 s. Il piano chiede lo stesso criterio di memoria per tutti, cioè la RSS.
- **Timeout.** 900 s per ogni costruzione (allarme nel worker) e 3600 s per unità.
- **Sensibilità del muro (fase `sens`).** Spot e Lydia da soli, alla prima taglia in cui si sono fermati, con cap di 5 GiB e 1800 s, una ripetizione. Mostra quanto il muro dipende dal cap.
- **Ripetizioni.**
  - 3, con i semi congelati 1103, 2207, 3301.
  - Se la ripetizione 0 dura più di 400 s se ne fanno 2; se dura più di 1200 s, una sola.
  - *Regola di stop:* se un gruppo fallisce alla ripetizione 0 di una taglia, le taglie più grandi della stessa famiglia sono `not_run`.
- **Registri.**
  - JSONL append-only in `results/cr2_construction_wall/raw/{gate,grid,sens}.jsonl`, con flush e fsync.
  - Ogni record porta unit id, hash della configurazione, impronta (SHA git, hash del codice, versioni, thread, affinità, CPU, versione di Lydia), load average e timestamp: lo schema di CR1 e `p4_wall`.
- **Ripresa e controlli.**
  - Le unità registrate si saltano alla ripresa.
  - Un record ok con impronta diversa si riesegue e la discrepanza va in `raw/discrepancies.jsonl`.
  - Un'unità con deriva fra orologio di parete e monotono oltre 5 s (sospensione di WSL) si riesegue una volta.
  - Heartbeat ogni 60 s in `driver.log` e `heartbeat.json`.
  - Il driver si ferma su `gate_fail`, `output_mismatch` ed `error`. Gli errori di memoria si classificano come `cap`.

## 7. Durata

1.065 unità di griglia più 17 di gate. La stima statica è al massimo di circa 10 h. La regola di stop taglia una parte delle unità; le celle vicino al muro durano fino a 900 s di costruzione per ripetizione, e le riesecuzioni per deriva dell'orologio aggiungono tempo. Stima realistica: 8–12 h dopo la fine di CR1.

## 8. Lancio e ripresa

- **Lancio accodato (fatto il 9 dicembre).**

  ```bash
  setsid nohup bash experiments/cr2_construction_wall/run_after_cr1.sh \
      >> results/cr2_construction_wall/chain.log 2>&1 < /dev/null &
  ```

  Lo script attende che il processo del driver CR1 termini. Se il log di CR1 finisce con `ALL_DONE`, esegue `experiments/cr1_vectorized/derive.py` e poi avvia il driver CR2 (fasi `gate grid sens`). Altrimenti CR2 non parte.
- **Ripresa.** Le unità completate si saltano.

  ```bash
  bash experiments/cr2_construction_wall/run_overnight.sh
  ```

- **Stato e ETA.**

  ```bash
  data/venv-deepdfa/bin/python experiments/cr2_construction_wall/driver.py status
  ```

- **Arresto.** `kill "$(cat results/cr2_construction_wall/driver.pid)"`; poi si riprende con il comando sopra.

**Nessun pilota prima del lancio.** Mentre CR1 misurava non si potevano eseguire test. Prima del lancio si sono fatti solo controlli da pochi millisecondi su un altro core fisico, a priorità minima: la sintassi di Lydia, e il valutatore LTLf contro i valutatori WS-A e contro il buffer su taglie minime (0 discrepanze). Fa da pilota la fase `gate`: il driver si ferma al primo errore o alla prima discrepanza.

## 9. Cosa conta come risultato

- **G0** si giudica sul gate e sui controlli di ogni unità.
- **H1–H5** si giudicano sulle tabelle derivate: muri, curve end-to-end e K*.
- **Il criterio del piano** è soddisfatto se su `delayG` o `nestedG` esiste una taglia in cui la rete vince end-to-end contro Spot, Lydia, gli automi locali e DeepDFA (quelli che si costruiscono) per tutti i K in un intervallo che contiene [10², 10⁵]. Se non succede, il report lo dice.
- **Il controcaso `delayF`** si riporta comunque.
- **Modelli Declare reali.** Il report dice esplicitamente che sui modelli Declare reali ricostruiti Spot costruisce tutto, con il numero ricontrollato sui risultati di WS-A.
