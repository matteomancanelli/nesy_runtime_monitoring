# Piano di attacco: dicembre 2026 – gennaio 2027

Questo è il piano operativo per le sessioni parallele (Claude Code o Codex) che ripartono da capo su tutte le direzioni. Le motivazioni sono in [RESEARCH-DIRECTIONS-Claude.md](RESEARCH-DIRECTIONS-Claude.md), che ogni sessione deve leggere per prima. [RESEARCH-DIRECTIONS-ChatGPT.md](RESEARCH-DIRECTIONS-ChatGPT.md) e [BENCHMARK-CHECKLIST.md](BENCHMARK-CHECKLIST.md) sono riferimenti secondari. Il piano è stato scritto il 7 dicembre 2026 su indicazione di Matteo e, per sua istruzione esplicita, prevale sui verdetti di ROADMAP.md e dei report precedenti.

## 0. Prima di iniziare (una volta sola)

## 1. Regole comuni a tutte le sessioni

Queste regole servono a evitare il bias delle sessioni precedenti in entrambe le direzioni: né baseline favorite, né rete favorita.

1. **Ripartire da zero sui verdetti.** I report precedenti (`WS-*.md`, `SUMMARY`, `REVIEW`, `DIRECTION-codex`) sono *dati*: numeri, percorsi, codice riusabile. Non sono conclusioni da ereditare. Ogni numero riusato va rigenerato o ricontrollato sui risultati grezzi.
2. **Preregistrare.** Prima di lanciare run di più di un'ora, scrivere `docs/reports/<ID>-protocol.md` con:
   - ipotesi;
   - metodi e versioni;
   - griglia;
   - metriche;
   - budget e cap;
   - criterio di successo e criterio di fallimento.
   Poi eseguire tutta la griglia. Non ci si ferma al primo pilota negativo, né al primo positivo.
3. **Gerarchia dei confronti.**
   - **Confronto principale:** contro le implementazioni *rilasciate* (Spot, Lydia, NeSyA, DeepDFA, DiffLTLf, ATLAS…).
   - **Controlli costruiti in casa** (DFA sparso, buffer circolare, selettore simbolico, lookup ottimizzato): vanno riportati, ma come *ablazioni* che spiegano da dove viene il guadagno. Non sostituiscono il confronto principale.
   - **Tecniche note e standard** (automi locali per congiunto, lookup DFA in batch su GPU): vanno incluse, perché un revisore le chiederà.
4. **Stesso contratto per tutti.** In ogni confronto valgono stesso input, stesso output, stesse operazioni cronometrate e stesso criterio di memoria. Le celle di padding si dichiarano. Le modalità di output da tenere separate sono: verdetto finale, verdetto *se finisse ora* a ogni prefisso, verdetto irrevocabile.
5. **Stesso sforzo di ottimizzazione.** La rete non si ottimizza più delle baseline, e le baseline non si ottimizzano più della rete. Per ogni metodo si dichiara cosa è stato ottimizzato.
6. **Mappa delle vittorie.** Ogni report deve dire *dove* la rete vince, dove perde e dove pareggia, con i regimi espliciti (dimensione, batch, numero di tracce, dispositivo, rumore). Un verdetto globale "vince" o "perde" non basta.
7. **Attribuire i gap.** Ogni differenza va attribuita a implementazione, rappresentazione, algoritmo o paradigma, indicando quale controllo la isola.
8. **Output.**
   - Codice in `experiments/<id>_<nome>/`.
   - Risultati in `results/<id>_<nome>/`, senza mai sovrascrivere risultati congelati.
   - Report in `docs/reports/<ID>-<topic>.md`, con un verdetto per ogni ipotesi, numeri, percorsi e caveat.
   - Prove in `docs/theory/`.
   - Non modificare ROADMAP.md né docs/EVIDENCE.md.
9. **Disciplina dei claim** (da CLAUDE.md):
   - fuzzy non è probabilità;
   - "stop now" non è successo futuro;
   - nessun claim GPU senza misure GPU;
   - la fattorizzazione non è un'idea neurale originale.

## 2. Workstream

| ID | Direzione | Cosa produce | Dipende da | Stima |
|---|---|---|---|---|
| CR1 | Crisp | Rete fattorizzata vettorizzata e tempi rifatti a parità di output | — | 2–3 giorni |
| CR2 | Crisp | Studio sistematico del limite di costruzione e punti di crossover | CR1 per i tempi | 3–4 giorni |
| CR3 | Crisp | Benchmark GPU | CR1 | 2 giorni |
| CR4 | Crisp | Anticipazione: violazioni irrevocabili su BPIC 2017 e ProgMon | — (ProgMon: email) | 2–3 giorni |
| PR1 | Probabilistico | Estensione probabilistica alla progression e input categorici | — | 4–5 giorni |
| PR2 | Fuzzy | Teoria dello score fuzzy in streaming ed esperimento | — | 3–4 giorni più revisione |
| RP1 | Repair | Benchmark a due bracci con sole baseline simboliche | — | 4–5 giorni |
| RP2 | Repair | Repair con rete rilassata e gradienti | RP1 congelato | 5–7 giorni |

Si possono lanciare subito in parallelo: CR1, CR4, PR1, PR2, RP1. CR2 e CR3 partono quando CR1 ha superato il controllo di equivalenza. RP2 parte quando il benchmark di RP1 è congelato.

---

### CR1. Vettorizzare la rete fattorizzata e rifare i tempi

**Obiettivo.** Eliminare il ciclo Python per nodo e per radice e misurare il metodo, non l'interprete.

**Cosa esiste.**
- `src/monitors/progression/structured.py`: lo step visita in Python i nodi della chiusura e le radici.
- I driver sono `experiments/crisp/worker.py` e `monitors.py`.
- Il controllo dei bit è `experiments/crisp/replay_root_bits.py`.
- I tempi vecchi sono in `results/crisp/p1/derived/reallog_combined.csv`: 213 ms per traccia a b=128, 2 h 15 min sull'intero BPIC 2017.

**Compiti.**
1. Implementare uno step tensoriale. I nodi dello stesso livello si calcolano in un'unica operazione, con matrici raggruppate o block-sparse, e i padding dei congiunti vanno raggruppati per forma. Serve CPU con PyTorch, e lo stesso codice deve girare su CUDA.
2. **Gate di equivalenza, obbligatorio.** Bit identici all'implementazione attuale su:
   - BPIC 2017, 1.202.267 prefissi;
   - tutte le famiglie sintetiche esistenti;
   - i test in `tests/test_progression_structured.py` e `tests/test_root_factorization.py`.
3. Rifare i tempi di BPIC 2017 e della griglia sintetica con lo **stesso contratto di output** per tutti: Spot table, DeepDFA rilasciato, rete vettorizzata. Due modalità:
   - (a) solo verdetto finale;
   - (b) verdetto *se finisse ora* a ogni prefisso, restituito e non scartato.

   Registrare le celle offerte e quelle elaborate.
4. Separare costruzione, primo replay e replay a regime per K ∈ {1, 10², 10³, 10⁴, 31.509} e b ∈ {1, 16, 128}.

**Criterio.** Nessuna soglia di vittoria. Il risultato è la tabella prima/dopo e la posizione rispetto a DeepDFA rilasciato, che è l'altra rappresentazione neurale tensoriale. Il report deve dire esplicitamente quanto del divario con il DFA resta dopo la vettorizzazione, e perché.

**Report.** `docs/reports/CR1-vectorized.md`.

---

### CR2. Lo studio sul limite di costruzione

**Obiettivo.** Trasformare il risultato già osservato (vicino al limite di Spot la rete vince end-to-end, e il DFA recupera solo dopo migliaia o decine di migliaia di tracce) in uno studio sistematico.

**Cosa esiste.**
- Codice: `experiments/crisp/families.py`, `e3_families.py`, `p4_wall.py`.
- Risultati: `results/crisp/p2_e3/`, `results/crisp/p4_wall/`.

**Famiglie.**
- Response disgiunte, per n crescente.
- $G(a\to X^k b)$ per k crescente.
- Il **controcaso** $F(a\land X^k b)$, dove anche la rete cresce come $2^k$. Va mostrato.
- Almeno due famiglie nuove, ad esempio:
  - congiunzioni miste di template Declare con attività condivise;
  - catene di Precedence o Alternate Response;
  - ritardi annidati del tipo $G(a\to X^{k}(b\lor X^{j}c))$.

**Baseline.**
- Spot MTDFA globale e Lydia: confronto principale.
- **Automi locali per congiunto**, cioè un DFA Spot per vincolo, in stile Maggi. Attenzione: sulle famiglie con una sola formula, come $G(a\to X^k b)$, gli automi locali coincidono con il DFA globale e incontrano lo stesso limite. Lo studio deve mostrare questa distinzione.
- DeepDFA rilasciato.
- Buffer circolare simbolico sulle famiglie a ritardo, come controllo dichiarato.
- ProgMon, se disponibile.

**Protocollo.**
- Stesso criterio di memoria per tutti: RSS dell'albero dei processi. Dichiarare cap e timeout.
- Tracce abbastanza lunghe, ad esempio $2k+10$, con trigger precoci, perché gli obblighi maturino anche a k=32. Includere casi con risposta presente e assente al passo esatto.
- Usare la rete vettorizzata di CR1.

**Output.** Curve di costo end-to-end in funzione di K, per ogni b. Punto di crossover per ogni famiglia e baseline. Tabella dei punti in cui ogni costruzione si ferma.

**Criterio.** Il contributo regge se, su almeno una famiglia *non* risolta dagli automi locali, la rete vince end-to-end in un intervallo di K realistico e il controcaso è documentato. Va detto esplicitamente che sui modelli Declare reali ricostruiti Spot costruisce tutto.

**Report.** `docs/reports/CR2-construction-wall.md`.

---

### CR3. GPU

**Obiettivo.** Verificare o smentire la tesi "come gli automi locali, ma in batch su GPU".

**Hardware.** La RTX 3050 da 4 GiB del portatile. Dichiararne i limiti.

**Metodi.**
- Rete vettorizzata di CR1.
- DeepDFA rilasciato: confronto principale tra rappresentazioni neurali.
- Lookup DFA in batch con `gather` su tensori: controllo standard, che un revisore chiederà.
- Le stesse misure su CPU per riferimento.

**Protocollo.**
- Sincronizzare prima di leggere i tempi.
- Separare dati già sul dispositivo e percorso end-to-end con i trasferimenti.
- Misurare la latenza su una traccia e il throughput a batch grandi.
- Carichi: BPIC 2017 e due famiglie di CR2, una vicina al limite.

**Criterio.** Riportare la mappa dei regimi in cui la GPU cambia il vincitore. Se non lo cambia mai, la tesi "in più c'è la GPU" cade e va detto.

**Report.** `docs/reports/CR3-gpu.md`.

---

### CR4. Anticipazione e ProgMon

**Obiettivo.** Capire quanto la fattorizzazione conserva dei verdetti irrevocabili e posizionarsi rispetto a ProgMon.

**Cosa esiste.**
- 14.335 violazioni irrevocabili individuate da Spot su BPIC 2017, in `results/crisp/p1/derived/reallog_first_definite.json`.
- La teoria è T2 in `docs/theory/root_factorization.md`: soddisfazione irrevocabile esatta, violazione irrevocabile corretta ma incompleta.

**Compiti.**
1. Con etichette locali esatte, misurare quante delle 14.335 violazioni emergono, a quale prefisso e con quale ritardo rispetto a Spot.
2. Se mancano spesso, aggiungere un controllo congiunto selettivo, cioè un test di soddisfacibilità solo sui congiunti attivi in conflitto. Misurarne frequenza e costo.
3. Confrontare con ProgMon sullo stesso output anticipatorio e sulle stesse istanze, se le istanze o il codice arrivano. Altrimenti usare la ricostruzione esistente in `experiments/winkler_pm/` e dichiararlo.

**Criterio.** Riportare la copertura e il ritardo. Se il controllo selettivo raggiunge gli stessi verdetti di ProgMon a costo inferiore misurato, è un risultato. Altrimenti si documenta il limite.

**Report.** `docs/reports/CR4-anticipation.md`.

---

### PR1. Probabilistico sulla progression e input categorici

**Obiettivo.** Superare la copertura attuale. Oggi l'estensione probabilistica è derivata dalla costruzione bounded-event e ammette 0 formule su 10 di ∂LTLf.

**Cosa esiste.**
- Codice: `src/monitors/rulerunner/probabilistic*.py`, `src/monitors/nesya.py`, `src/monitors/sparse_probability.py`, `experiments/fuzzy_exact/` (formule ∂LTLf da `third_party/DiffLTLf`).
- Risultati: `results/q3_nesya/`.
- Teoria: `docs/theory/probabilistic_semantics.md`.

**Compiti.**
1. **Approssimazione per nodo sulla progression.** Propagare una probabilità per nodo o radice assumendo l'indipendenza. Questo copre tutto LTLf.
2. **Riferimenti esatti.**
   - NeSyA ufficiale: confronto principale.
   - Una belief esatta sugli stati della progression, su casi piccoli: controllo.
3. **Modello di osservazione categorico** (un'attività per istante, classi mutuamente esclusive) per tutti i metodi. Misurare quanto cambia l'errore rispetto all'ipotesi Bernoulli.
4. **Griglia.**
   - Formule: le 10 di ∂LTLf, il corpus e una formula con testimoni sovrapposti.
   - Ritardi: 1, 2, 4, 8, 16.
   - Lunghezze: 24, 128, 512.
   - Misure: forward e forward più backward separati, float32 e float64.
5. **Metriche.** Errore massimo e medio di probabilità e di gradiente contro l'esatto, tempo, memoria, copertura.

**Criterio.** Il risultato è una frontiera errore/costo. È interessante se, sulle formule che oggi non sono ammesse, l'approssimazione resta entro un errore dichiarato con costo molto inferiore a NeSyA. Il DFA sparso resta un'ablazione.

**Report.** `docs/reports/PR1-progression-probabilistic.md`.

---

### PR2. Score fuzzy in streaming: teoria ed esperimento

**Obiettivo.** Consolidare il candidato teorico più originale. Ha due parti:
- **separazione:** lo score product-fuzzy di ∂LTLf su `G(a→F b)` non è calcolabile esattamente in streaming con uno stato continuo di dimensione finita;
- **approssimazione:** $K$ somme di potenze, $O(K)$ per evento, errore $\le(1-\hat S_t)/K\le 1/K$.

La derivazione è in RESEARCH-DIRECTIONS-ChatGPT.md §3 e in DIRECTION-codex.md §2.

**Compiti.**
1. **Novità bibliografica.** Cercare in logica temporale quantitativa e fuzzy, nel monitoring di semantiche robuste o quantitative, negli algoritmi di streaming per prodotti, nelle somme di potenze e identità di Newton, nelle approssimazioni della serie logaritmica e nella valutazione incrementale di ∂LTLf e T-ILR. Salvare i paper in `papers/` e riportare ogni lavoro vicino, con la differenza.
2. **Scrivere le prove complete** in `docs/theory/fuzzy_streaming.md`: ipotesi, modello di stato (continuo o discontinuo), invarianza del dominio, limite d'errore uniforme anche agli estremi 0 e 1.
3. **Generalizzazione.** Per quali formule oltre a Response valgono la separazione e l'approssimazione? Va cercata almeno una classe sintattica.
4. **Esperimento.**
   - Calcolare lo score esatto di ∂LTLf a ogni prefisso con DiffLTLf, l'implementazione rilasciata.
   - Confrontarlo con la ricorrenza a vari K: errore effettivo, memoria in funzione della lunghezza, tempo per evento.
   - Contare quante decisioni a soglia sono certificabili, cioè con margine maggiore del limite d'errore.
   - Tracce lunghe fino a $10^4$ eventi.
5. **Caso d'uso.** Proporre almeno uno scenario in cui uno score fuzzy online serva davvero, ad esempio un allarme a soglia su una traccia percettiva.

**Criterio.** Il risultato è pubblicabile solo se:
- la novità è confermata;
- le prove superano la revisione esterna (azione dell'autore);
- l'esperimento mostra memoria costante ed errore entro il limite.

Se un lavoro precedente contiene già il risultato, il report lo dice e la direzione si ridimensiona.

**Report.** `docs/reports/PR2-fuzzy-streaming.md`.

---

### RP1. Benchmark di repair senza rete

**Obiettivo.** Costruire il benchmark *giusto*, cioè quello che le sessioni precedenti non hanno testato, e misurare quanto sono forti le baseline simboliche prima di introdurre la rete.

**Cosa esiste.**
- Codice: `experiments/repair/` (grammatica, S0 enumerazione per costo, S1 localizzatore, controllo di equivalenza).
- Risultati: `results/repair/stage0_v1/`.
- Il paper del 2015 (`papers/IJCNN 2015.pdf`) fornisce i tipi di edit e i due scenari sulle tracce.

Limiti noti dello Stage 0, da non ripetere:
- tracce etichettate 25+/25−;
- errori generati con la stessa grammatica della ricerca, chiusa per inversi;
- solo uno o due edit.

**Il problema.**
- **Input:** formula iniziale $\varphi_0$ e log.
- **Output:** $\varphi'$ con pochi edit.
- **Obiettivo unico per tutti i metodi, in tre termini:**
  - (a) numero e costo degli edit;
  - (b) indebolimento semantico, cioè quante tracce in più $\varphi'$ accetta rispetto a $\varphi_0$ su un campione di riferimento dichiarato, oppure verdetti invariati fuori dal contesto dell'eccezione, quando è nota;
  - (c) tolleranza: una frazione dichiarata di tracce del log può restare non conforme, perché i log reali contengono violazioni vere.
- **Controllo:** registrare sempre la formula tautologica.

**I due bracci.** Tutto il resto resta fisso.
1. Sole tracce positive, con l'obiettivo (a)+(b)+(c).
2. Positive più poche negative etichettate da un esperto (secondo scenario del 2015).

Aggiungere un controllo con più positive a parità di numero totale di tracce.

**Generatore di task.** Le corruzioni vengono da un meccanismo *diverso* dalla grammatica di ricerca. Si registra a posteriori se la correzione è raggiungibile entro il budget.

Tipi di modifica da includere:
- da 1 a 5 edit;
- rilassamento di operatori;
- operatori non standard;
- **eccezioni con atomi nuovi**, cioè la "sottorete contestuale" del 2015, il caso in cui lo spazio cresce con l'alfabeto;
- inserimento di sottoformule.

Dove possibile, usare revisioni documentate di regole di processo reali (Declare su log BPIC).

**Baseline.**
- S0 e S1 esistenti, con cache incrementale.
- ATLAS rilasciato (MaxSAT, semantica da adattare al finito), da mettere in `third_party/` pinnato.
- Un encoding SAT/MaxSAT diretto con lo stesso spazio di edit.
- LTL-Sketcher come baseline con localizzazione oracolo.
- Roy et al. per l'apprendimento da soli positivi.

**Scalabilità.** Variare separatamente:
- numero di edit;
- dimensione della formula;
- dimensione dell'alfabeto;
- numero e lunghezza delle tracce;
- rumore.

Riportare timeout e distinguere "nessun candidato entro il budget" da "ricerca interrotta".

**Metriche.**
- Tempo al primo candidato che soddisfa l'obiettivo.
- Successo entro un tempo comune.
- Costo degli edit.
- Indebolimento.
- Equivalenza al bersaglio.
- Accordo su tracce nuove.

**Criterio.** RP1 deve produrre la mappa dei regimi in cui le baseline simboliche esplodono o perdono qualità. Se non ce ne sono entro scale realistiche, il report lo dice, e RP2 va riconsiderato prima di partire.

**Report.** `docs/reports/RP1-repair-benchmark.md`. Il benchmark congelato va in `results/rp1_*/benchmark/`.

---

### RP2. Repair con RuleRunner

**Obiettivo.** Verificare se la rete aiuta dove RP1 mostra che il simbolico fatica.

**Metodo.**
- Rilassamento continuo degli operatori e degli atomi sulla rete compilata. Le eccezioni sono gate su atomi nuovi, come le sottoreti contestuali del 2015.
- I gradienti sulle tracce localizzano e propongono gli edit, anche su più nodi insieme.
- Ogni candidato è discretizzato e verificato simbolicamente.
- L'obiettivo è lo stesso di RP1.

**Controlli obbligatori.**
- S1 con informazione identica: se la rete serve solo a localizzare e S1 fa lo stesso, il vantaggio non è neurale.
- Le baseline di RP1 sullo stesso budget di tempo.
- Un'ablazione senza i segnali interni della rete.

**Criterio.** Va preregistrato in RP2-protocol.md. Un esito positivo richiede un vantaggio riproducibile, rispetto a S1 *e* alla migliore baseline di RP1, in almeno un regime di RP1 in cui il simbolico fatica, a parità di tempo e senza perdere qualità sull'indebolimento. Un esito che regge solo sui casi piccoli conta come negativo.

**Seguito.** Se RP2 è positivo, il passo naturale è aggiungere input soft o percettivi (H8).

**Report.** `docs/reports/RP2-neural-repair.md`.

---

## 3. Calendario e punti di decisione

Le date di ICML vengono da `docs/sessions/briefing-direction-2026-12-05.md`. La scadenza del workshop è indicata dall'autore. Verificare entrambe sulle call ufficiali.

| Settimana | Lavoro | Decisione |
|---|---|---|
| 7–13 dic | Partono CR1, CR4, PR1, PR2 (letteratura e prove), RP1 (generatore e baseline). Email a Winkler. | — |
| 14–20 dic | CR2 e CR3 sulla rete vettorizzata. PR1 e RP1 eseguono le griglie. PR2: revisione esterna delle prove. | 20 dic: cosa entra nel workshop |
| 21–27 dic | Paper breve per il workshop AAAI NeSy Bridge (scadenza 27 dic): bug, correzioni, fattorizzazione e limite di costruzione, se CR1 e CR2 sono pronti. Prima verificare che il workshop non sia archivale. RP2 parte se RP1 lo giustifica. | — |
| 28 dic – 5 gen | Si completano PR1, PR2 e RP2. | **5 gen: gate ICML.** Si sceglie il pezzo più maturo tra fuzzy/probabilistico (PR1+PR2) e repair (RP1+RP2). Se nessuno supera il proprio criterio, ICML si salta. |
| 6–22 gen | Scrittura del paper ICML (abstract 14 gen, paper 22 gen). I testi sono scritti dagli autori. | — |
| dopo | Versione completa del pezzo crisp per la conferenza o il journal NeSy. Il pezzo non usato per ICML va a NeurIPS o NeSy. | — |

Pezzi e destinazioni possibili, da confermare con i risultati:
- **Pezzo crisp:** CR1–CR4 più il bug e le correzioni. Workshop, poi NeSy conferenza o journal.
- **Pezzo fuzzy/probabilistico:** PR1 e PR2. ICML se supera il gate, altrimenti NeurIPS o NeSy.
- **Pezzo repair:** RP1 e RP2. ICML se supera il gate, altrimenti NeurIPS.

## 4. Testo da incollare all'avvio di ogni sessione

Sostituire `<ID>` con il codice del workstream (CR1, CR2, CR3, CR4, PR1, PR2, RP1, RP2).

```text
Lavori sul progetto RuleRunner (repo nesy_runtime_monitoring, clone git con submodule in third_party/).
Leggi nell'ordine:
1. docs/reports/PIANO-ATTACCO-2026-12.md, sezione 1 e il workstream <ID>;
2. docs/reports/RESEARCH-DIRECTIONS-Claude.md;
3. CLAUDE.md, solo per ambiente e disciplina dei claim.
Per istruzione dell'autore, questo piano prevale su ROADMAP.md e sui verdetti dei report precedenti.
Tratta i report precedenti come dati (numeri, codice, percorsi), non come conclusioni:
rigenera o ricontrolla ogni numero che riusi.
Esegui solo il workstream <ID>. Prima di run più lunghi di un'ora scrivi docs/reports/<ID>-protocol.md
(ipotesi, metodi e versioni, griglia, metriche, cap, criteri di successo e fallimento) e poi esegui
l'intera griglia, senza fermarti al primo pilota negativo o positivo.
Confronto principale contro implementazioni rilasciate; i controlli costruiti in casa sono ablazioni.
Stesso input, output e operazioni cronometrate per tutti i metodi. Nessuna ottimizzazione asimmetrica.
Chiudi con docs/reports/<ID>-<topic>.md: verdetto per ipotesi, mappa dei regimi in cui la rete vince,
perde o pareggia, numeri, percorsi dei risultati, attribuzione dei gap, caveat.
Non modificare ROADMAP.md né docs/EVIDENCE.md e non sovrascrivere risultati congelati.

Esecuzione lunga e ripresa (requisito vincolante):
- I run girano di notte senza supervisione e possono interrompersi (crash, sospensione di Windows/WSL).
  Ogni run deve poter ripartire dall'ultimo checkpoint senza rifare il lavoro completato.
- Unità di lavoro piccole: una cella della griglia (metodo × configurazione × ripetizione), oppure un
  blocco di tracce o di task per le celle che durano ore. Si perde al massimo un'unità.
- Ogni unità completata scrive un record in un JSONL append-only (flush + fsync) con id dell'unità, hash
  della configurazione, git SHA, versioni e timestamp. Al riavvio le unità registrate si saltano.
  Riusa lo schema di experiments/crisp/p4_wall.py.
- I file derivati si scrivono in modo atomico (file temporaneo + rename). Gli output di riferimento
  costosi si salvano su disco una volta e si riusano.
- Un comando --status stampa unità fatte/totali e il tempo stimato rimanente. Un log con heartbeat
  periodico in results/<id>_<nome>/.
- Per le celle di tempo, alla ripresa si verifica che codice e ambiente siano invariati (SHA, thread,
  dispositivo); se cambiano, la cella si rifà e la discrepanza si registra.
- Il lancio avviene con uno script (es. experiments/<id>_<nome>/run_overnight.sh) dentro tmux o con
  setsid nohup, staccato dalla sessione Claude, così il run sopravvive alla chiusura dell'editor.
- Tempi solo a macchina altrimenti ferma: thread fissati (torch.set_num_threads, taskset), dichiarati
  nel protocollo; nessun test o sviluppo in parallelo durante le misure.
- Macchina: 20 core, 7 GiB di RAM, WSL2, RTX 3050 4 GiB. Dichiara i limiti.
Prima di ogni lancio lungo mostrami il protocollo, il comando di lancio, la stima della durata e come si
riprende, e aspetta il mio ok.
```
