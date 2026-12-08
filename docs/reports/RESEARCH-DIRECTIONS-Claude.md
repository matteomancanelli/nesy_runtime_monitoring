# RuleRunner: direzioni di ricerca rilette dopo la discussione del 7 dicembre 2026

Questo documento registra la discussione tra Matteo e Claude del 7 dicembre 2026. Raccoglie le obiezioni dell'autore, le verifiche fatte sul repository e i suggerimenti per gli esperimenti. Va letto accanto al [riepilogo di ChatGPT](RESEARCH-DIRECTIONS-ChatGPT.md) e alla [checklist delle baseline](BENCHMARK-CHECKLIST.md). La scelta della venue è esclusa e verrà discussa a parte.

Etichette usate:
- **[verificato]**: controllato su file, codice o risultati del repo.
- **[autore]**: posizione o decisione di Matteo.
- **[parere]**: valutazione di Claude.
- **[da verificare]**: affermazione plausibile non ancora controllata.

## 0. Perché le sessioni precedenti sembravano sempre negative

**[parere]** Le sessioni non hanno favorito le baseline truccando i confronti. Il problema è che l'asticella si è spostata nel tempo. All'inizio la regola era confrontarsi con le **implementazioni rilasciate** (vedi `CLAUDE.md`). Poi la domanda è diventata "batte il miglior algoritmo simbolico possibile?". Con una specifica nota, input crisp e CPU, la rete è una compilazione esatta di un algoritmo simbolico. Quindi un'implementazione simbolica ben fatta dello stesso calcolo la pareggia o la batte sempre. Molti test "falliti" ripetono questo stesso fatto strutturale.

Ci sono però confronti che penalizzano davvero la rete **[verificato]**:
- **Il tempo su BPIC 2017 misura il prototipo.** Le 2 h 15 min (213 ms per traccia a batch 128, contro 0,003 ms del DFA) vengono da un ciclo Python che visita a ogni passo tutti i nodi e le 541 radici (`src/monitors/progression/structured.py`). La vettorizzazione (H10, stimata in 1–2 giorni) era approvata e non è mai partita.
- **Il lavoro misurato non è lo stesso.** La rete calcola e conserva il verdetto *se finisse ora* a ogni prefisso, mentre il DFA nel percorso cronometrato restituisce solo il verdetto finale.
- **Il padding.** A batch 128 la rete elabora 2,41 volte le celle effettive, il DFA esattamente quelle offerte.
- **Le baseline di riferimento sono cambiate.** Le baseline costruite in casa sono diventate il confronto principale. Esempi: il DFA sparso contro NeSyA (si passa da circa 20.000× a 5–7×) e il selettore simbolico discriminativo in H7b. Come controlli sono legittimi, ma secondo le regole del progetto vanno nelle ablazioni, non nel titolo.

**Conseguenza.** La rete può vincere solo dove il simbolico non arriva da solo: GPU e batch, input soft, gradienti, repair o apprendimento. Proprio queste parti sono le meno testate. Il lavoro da fare è dimostrarle, non dichiararle.

## 1. Correttezza e log reali

**[autore]** È la parte certa e già esplorata a fondo. Al momento non c'è altro da esplorare.

**[parere]** Due aggiunte facoltative, se servono per un paper:
- contare quante *pratiche* cambiano verdetto applicando il modello intero, non solo i singoli vincoli;
- presentare il difetto come lezione generale, cioè la perdita di allineamento tra istanze nelle compilazioni neurali con registri condivisi.

## 2. Scalabilità crisp e fattorizzazione

### 2.1 Cosa vuol dire "non vettorizzato"

**[verificato]** A ogni evento il circuito attuale visita uno per uno, in Python, i nodi della chiusura e le radici. Vettorizzare vuol dire calcolare tutti i nodi dello stesso livello in un'unica operazione su tensori, raggruppati o block-sparse, come fa una vera rete. Finché il ciclo resta, ogni tempo misurato è contestabile: misura l'overhead dell'interprete, non il metodo. Per confronto, il DeepDFA rilasciato, che è tensoriale, gira a 0,045 ms per traccia a batch 128 su BPIC 2017.

### 2.2 Il risultato positivo rimasto sepolto

**[verificato]** Vicino al limite di costruzione di Spot, la rete vince già end-to-end, costruzione più monitoring, anche contro la sola compilazione di Spot senza il parser del progetto. Dati da `results/crisp/p2_e3/derived/combined_two_constructions.csv`:

| Famiglia | Batch | Tracce necessarie al DFA per recuperare (contro la sola compilazione Spot) | (contro la costruzione completa) |
|---|---:|---:|---:|
| $G(a\to X^{20}b)$ | 128 | ~17.700 | ~67.700 |
| $G(a\to X^{21}b)$ | 128 | ~41.700 | ~149.400 |
| 8 Response disgiunte | 128 | ~1.400 | ~18.400 |
| 10 Response disgiunte | 128 | ~49.100 | ~431.600 |
| $G(a\to X^{21}b)$ | 1 | ~400 | ~1.460 |

Sotto un tetto di 2,5 GiB, Spot si ferma a $k=22$ su $G(a\to X^k b)$ e a 11 Response disgiunte. La rete costruisce in meno di un secondo fino a 32 in entrambi i casi. A batch 1 il vantaggio si riduce molto: il costo per traccia della rete (circa 53 ms) pesa, ed è proprio il costo del ciclo Python.

**[autore]** È un contributo da rivendicare ed espandere. Il DFA è più veloce *a monitorare*, ma se costruirlo costa troppo, end-to-end perde.

**[parere]** D'accordo, con tre avvertenze da gestire nel paper:
1. **È un risultato sintetico.** Sui modelli Declare reali ricostruiti dalle istanze di Winkler, Spot MTDFA costruisce 80/80 modelli (il più lento in 22 s) e Lydia 79/80. Non esiste un modello reale costruito solo dalla rete.
2. **Esistono soluzioni simboliche dedicate.** Un buffer circolare simbolico risolve le famiglie a ritardo con memoria minima. Il controllo misurato usa 938 B su $F(a\land X^{12}b)$; nella discussione a voce l'avevo attribuito per errore a $G(a\to X^k b)$, dove però vale la stessa idea. Un revisore lo farà notare.
3. **Il controcaso c'è.** Su $F(a\land X^k b)$ anche la rete cresce come $2^k$ e si ferma prima di Spot ($k=12$). Va mostrato apertamente.

### 2.3 Gli automi locali di Maggi come baseline

**[parere]** Nel monitoraggio Declare di Maggi et al. ogni vincolo è compilato in un piccolo automa separato, invece che in un unico DFA per l'intero modello. Sul crisp puro è la stessa idea della fattorizzazione per radici. Quindi aggira lo stesso limite di costruzione e non si può presentare la fattorizzazione come contributo originale.

**[autore]** Va bene così. La posizione è: "sul monitoring crisp facciamo la stessa cosa degli automi locali, ma la rete in più supporta batch su GPU, input soft e repair". Le differenze crisp con Maggi, migliori o peggiori, si misurano.

**[parere]** Questa posizione regge solo se GPU, input soft e repair vengono **dimostrati**. Oggi nessuno dei tre è misurato sul circuito fattorizzato. Il test GPU non è mai stato eseguito (la checklist lo prevede). Attenzione anche al permanente: a livello di radice la violazione irrevocabile è corretta ma incompleta (T2), perché due obblighi singolarmente soddisfacibili possono essere incompatibili. Gli automi locali hanno lo stesso limite, a meno di un controllo congiunto.

### 2.4 ProgMon (Winkler et al.)

**[verificato]** ProgMon fa monitoring *anticipatorio* con progressione più controlli di soddisfacibilità LTLf. Il loro abstract dice che la progressione spesso dà un verdetto dove la costruzione dell'automa non termina, *soprattutto nel caso aritmetico*. Nel caso proposizionale indicano come miglior compromesso il metodo combinato. Sulle loro 3.637 coppie formula/traccia, ProgMon risolve 3.535 casi contro 2.621 di Spot e di Lydia. Sulla nostra ricostruzione, invece, Spot costruisce tutto.

**[parere]** La discrepanza sta quasi certamente nelle istanze: le nostre sono una ricostruzione, non le loro. Nella discussione a voce ho attribuito l'esplosione a formule con molti `X` annidati o con conteggi. È una spiegazione da conoscenza generale, non verificata sulle loro istanze. Il test più economico e decisivo è ottenere le istanze originali: l'email agli autori è già scritta in `docs/sessions/draft-email-winkler.md` e non è stata inviata.

**Posizionamento.** La rete è una progressione compilata, quindi sul crisp ProgMon è la baseline naturale, più di Spot. Va chiarito se la rete sia anticipatoria quanto ProgMon. Oggi lo è solo in parte: la soddisfazione irrevocabile è esatta, la violazione irrevocabile è corretta ma incompleta.

### 2.5 Esperimenti per questa direzione

1. **Vettorizzare la rete (H10)** prima di ogni nuova misura di tempo. Poi rifare BPIC 2017 con lo stesso output per tutti (verdetto a ogni prefisso, oppure solo finale per tutti), registrando anche le celle di padding.
2. **Studio sistematico del limite di costruzione.**
   - Far crescere $k$ e il numero di congiunti, aggiungere altre famiglie oltre alle due attuali e mostrare il punto di crossover a più valori di batch e di numero di tracce.
   - Includere il controcaso $F(a\land X^k b)$.
   - Usare tracce abbastanza lunghe perché gli obblighi maturino anche a $k=32$: oggi le tracce sono lunghe al massimo 32 eventi e nessun obbligo matura.
3. **Confronto crisp diretto con gli automi locali** (Maggi, oppure DFA Spot per congiunto) in tempo e memoria, con lo stesso alfabeto e lo stesso verdetto.
4. **Il buffer circolare** come controllo dichiarato sulle famiglie a ritardo.
5. **GPU.** Rete raggruppata contro lookup DFA in batch, con dati già sul dispositivo e percorso end-to-end separati.
6. **ProgMon.** Inviare l'email, poi confronto sullo stesso output anticipatorio e sulle stesse istanze.

## 3. Monitoring probabilistico e score fuzzy

### 3.1 Cosa copre davvero l'estensione probabilistica

**[autore]** L'analisi probabilistica è stata sviluppata solo per la costruzione bounded-event, non per quella a progression.

**[verificato]** È corretto. `docs/theory/probabilistic_semantics.md` descrive l'estensione come derivata dall'organizzazione bounded-event. Il compilatore ammette solo tre forme:
- `F β` e `G β` read-once;
- `F β` e `G β` con due occorrenze dello stesso atomo;
- composizioni booleane di clausole ammesse con atomi disgiunti.

Per questo ammette 0 delle 10 formule complete del benchmark ∂LTLf.

### 3.2 Si può estendere alla progression?

**[parere]**
- **Copertura: sì.** Con la progression tutte le formule LTLf diventerebbero ammissibili.
- **Esattezza: costa.** Con input incerti lo stato della progressione diventa una distribuzione su insiemi di formule progredite. Tenerla esatta costa quanto una belief sugli stati dell'automa, cioè quello che fa NeSyA.
- **Una probabilità per nodo è un'approssimazione.** Equivale ad assumere che i nodi siano indipendenti. Nelle formule annidate le sottoformule condividono gli eventi, quindi sono correlate.

La domanda sperimentale diventa quindi: quanto si allontana l'approssimazione dalla probabilità esatta di NeSyA, e quanto è più veloce.

### 3.3 Bernoulli e input categorici

**[parere]** È un problema distinto e vale per entrambe le costruzioni. Le uscite softmax di un percettore descrivono eventi *mutuamente esclusivi*, non variabili Bernoulli indipendenti. Su Declare (un'attività per istante) il prodotto delle probabilità locali esatte devia quasi quanto il fuzzy (WS-B). Senza un modello di osservazione categorico, il lavoro resta debole sul piano percettivo, che è quello che interessa al ML.

### 3.4 Il confronto con NeSyA

**[verificato]** Per $F(a\land X^8 b)$, lunghezza 24, batch 16, CPU, float64:

| Metodo | Forward | Forward + backward |
|---|---:|---:|
| Ricorrenza a eventi | 0,95 ms | 2,48 ms |
| DFA sparso (in casa) | 5,36 ms | 18,62 ms |
| NeSyA ufficiale | 203,93 ms | 51,22 s |

**[parere]** Il titolo è il confronto con NeSyA ufficiale (circa 20.000× in forward più backward). Il DFA sparso è un'ablazione: dice da dove viene il guadagno. Ci sono però dei limiti:
- con ritardi brevi il vantaggio quasi sparisce (a $k=1$: 2,2 ms contro 4,1 e 5,4);
- sul caso composto il DFA sparso è pari o leggermente più veloce;
- il distacco da NeSyA viene soprattutto dal backward della sua implementazione densa.

### 3.5 Il risultato teorico sul fuzzy in streaming

**[parere]** È il contributo più originale di questa direzione. Ha due parti.
- **Separazione.** Lo score product-fuzzy di ∂LTLf su `G(a → F b)` non si calcola esattamente in streaming con uno stato reale continuo di dimensione finita: dopo $n$ passi servono almeno $n$ coordinate. La probabilità esatta invece richiede uno stato binario più un numero.
- **Approssimazione.** Si mantengono $K$ somme di potenze $M_k$, con $O(K)$ lavoro per evento. L'errore è $0\le\hat S_t-S_t\le(1-\hat S_t)/K\le 1/K$, indipendente dalla lunghezza della traccia. $K$ è il numero di termini della serie logaritmica troncata, non una discretizzazione. Per un errore dell'1% servono 100 scalari.

Il messaggio sarebbe: score fuzzy online con memoria limitata e garanzia d'errore, che la valutazione offline di ∂LTLf non dà.

Prima di puntarci sopra servono:
1. **Novità.** Cercare in letteratura, anche sulla logica temporale quantitativa e sullo streaming di prodotti in generale.
2. **Prove.** Farle rileggere da qualcuno esterno. Per ora sono state derivate in una discussione con ChatGPT e controllate solo numericamente.
3. **Costo pratico di $K$.** Misurare memoria, tempo per evento ed errore effettivo contro lo score esatto calcolato agli stessi prefissi.
4. **Generalità.** Oggi la ricorrenza è per Response. Va capito se si estende ad altre formule o a una classe.
5. **Caso d'uso.** Trovarne uno in cui uno score fuzzy online serva davvero, per esempio un allarme a soglia certificabile.

### 3.6 Esperimenti per questa direzione

1. Approssimazione per nodo sulla progression, contro NeSyA esatto: errore, tempo, copertura delle 10 formule di ∂LTLf.
2. Modello di osservazione categorico (anche solo un oracolo esatto su modelli piccoli) e misura di quanto cambia rispetto all'ipotesi Bernoulli.
3. Studio piccolo sulla ricorrenza fuzzy: errore contro $K$, memoria, tempo per evento, decisioni a soglia certificabili.
4. Replica del confronto con NeSyA a più ritardi e con una formula a testimoni sovrapposti.

## 4. Repair locale della specifica

### 4.1 Cosa è stato testato davvero

**[verificato]** Da `WS-D-repair.md` (Stage 0):
- **Tracce.** Per ogni task 25 positive e 25 negative, etichettate usando la formula bersaglio.
- **Errori.** Uno o due edit introdotti artificialmente, generati con la **stessa grammatica** usata dalla ricerca. La grammatica era chiusa per inversi, quindi la correzione giusta stava sempre entro uno o due passi.
- **Grammatica.** Sostituire un atomo, negare o togliere una negazione, scambiare `X/WX/F/G`, scambiare `∧↔∨`, `U↔R`, `→↔∧`, cancellare un operatore, indebolire `ψ → ψ ∨ p`, rafforzare `ψ → ψ ∧ p`, aggiungere un template Declare alla radice.
- **Ricerca.**
  - S0 enumera l'intorno per costo.
  - S1 prima localizza i punti sospetti e poi enumera. S1 risolve l'83% dei 1.200 task a due edit entro $10^5$ valutazioni, con mediana 0,76 s. Solo 141 risultati su 1.200 sono equivalenti alla formula bersaglio.
  - Sui task piccoli la sola enumerazione per costo risolve 141/150 task a un edit.

### 4.2 Le obiezioni dell'autore e la loro verifica

**[autore] "Non voglio tracce etichettate. Ho una specifica e un log: la specifica va adattata a tutte le tracce."** Corretto. Questo setting non è mai stato testato e i risultati attuali non dicono nulla in merito.

**[autore] "Al simbolico venivano fornite le modifiche candidate."** Vero solo in parte. La correzione non veniva suggerita: c'era una grammatica generica e una forza bruta sull'intorno a uno o due edit. Il vantaggio implicito per il simbolico c'era però, perché gli errori erano generati dalla stessa grammatica e restavano entro uno o due passi.

**[autore] "Lo spazio delle specifiche è enorme: col simbolico fai forza bruta su tutto lo spazio? È una follia."**

**[parere]** Se "minimo" significa pochi edit, lo spazio non è quello di tutte le formule ma un intorno locale. La sua dimensione cresce come nodi × tipi di edit (al quadrato per due edit), e ogni candidato costa circa 0,1 ms con la tabella sottoformula × posizione. Ecco perché il simbolico ci riesce. L'intuizione dell'autore regge nei regimi che il benchmark non ha toccato:
- tre o più edit;
- edit che inseriscono sottoformule intere, dove lo spazio cresce con l'alfabeto;
- formule grandi;
- log lunghi e rumorosi.

Lì l'enumerazione esplode. Va misurato.

### 4.3 Il problema della soluzione banale

**[parere, accolto dall'autore]** Con sole tracce positive vince sempre l'indebolimento. Cancellare il vincolo, o portarlo verso `true`, rende compliant tutto il log con un edit solo. Quindi la funzione obiettivo deve avere tre termini:
1. **pochi edit sulla formula** [autore];
2. **minimo indebolimento semantico**: per esempio quante tracce in più la nuova specifica accetta rispetto a quella iniziale, su un campione di riferimento dichiarato. Oppure, quando l'eccezione è nota, verdetti invariati fuori dal suo contesto;
3. **tolleranza al rumore**: in un log reale non tutte le tracce sono conformi, quindi trattarle tutte come positive fa assorbire alla specifica anche le violazioni vere.

Come controllo va sempre registrata la formula tautologica.

### 4.4 Il paper del 2015 come riferimento per gli edit

**[verificato]** Perotti, d'Avila Garcez, Boella, *Neural-Symbolic Monitoring and Adaptation*, IJCNN 2015 (`papers/IJCNN 2015.pdf`). Dichiara già l'obiettivo dell'autore: data una formula e delle tracce, trovare la modifica minima della formula che massimizza le tracce classificate bene.

- **Tracce.** Considera due scenari: tutte le traiettorie osservate prese come positive, oppure un esperto che corregge alcuni verdetti.
- **Un nodo alla volta.** L'apprendimento è limitato a un singolo nodo dell'albero, per preservare la struttura e l'estraibilità.
- **Abduzione all'indietro.** Si propaga in avanti il verdetto. Se è sbagliato, si propaga all'indietro (abduzione) l'uscita desiderata fino al nodo scelto, costruendo un training set locale per ogni nodo.
- **Scelta del nodo.** Si allena ogni sottorete, si sceglie il nodo che migliora di più e si itera.
- **Tre tipi di edit:**
  - rilassare un operatore (`∧ → ∨`);
  - apprendere un operatore non standard (l'esempio è uno XOR);
  - aggiungere un'eccezione con un atomo nuovo tramite "sottoreti contestuali" (la regola vale tranne in un contesto).

**[parere]**
- **Il terzo tipo di edit è il più promettente.** È esattamente l'inserimento di sottoformule con atomi nuovi, dove l'enumerazione cresce con l'alfabeto e il simbolico fatica.
- **Così com'è, il metodo del 2015 non mostra un vantaggio neurale.** La propagazione all'indietro è una localizzazione, come S1, e la tabella di verità di un singolo operatore si impara anche contando.
- **Dove può nascere il vantaggio.** Rilassando più nodi insieme, con eccezioni e rumore, usando i gradienti per proporre gli edit e verificando poi i candidati simbolicamente.

### 4.5 Tracce etichettate o solo positive?

**[parere]**
- **Le negative rendono il problema ben posto.** Cancellare il vincolo fa accettare le tracce cattive e viene penalizzato.
- **Non risolvono l'identificabilità.** Con 25+25 tracce, solo 141 correzioni su 1.200 erano equivalenti al bersaglio.
- **Hanno un costo.** Servono un esperto o un oracolo, mentre nel process mining di solito c'è solo il log.

Proposta: **due bracci dello stesso benchmark**.
1. Sole positive, con penalità sull'indebolimento e tolleranza.
2. Positive più poche negative etichettate da un esperto, come nel secondo scenario del 2015.

Tutto il resto resta fisso. Il confronto tra i due bracci misura quanto valgono le etichette. Va aggiunto un controllo con più positive a parità di numero di tracce.

### 4.6 Esperimenti per questa direzione

1. **Un benchmark non favorevole al simbolico.**
   - Errori con tre o più edit e con inserimento di sottoformule e di atomi nuovi.
   - Formule grandi e log rumorosi.
   - Corruzioni generate con un meccanismo *diverso* dalla grammatica di ricerca, registrando a posteriori se la correzione è raggiungibile entro il budget.
   - Dove possibile, modifiche documentate di regole di processo reali.
2. **Un obiettivo unico per tutti i metodi:** pochi edit, minimo indebolimento, tolleranza (§4.3).
3. **Baseline:**
   - forza bruta locale (S0);
   - localizzatore simbolico S1;
   - ATLAS (MaxSAT, rilasciato; la semantica va adattata al caso finito);
   - un encoding SAT/MaxSAT diretto;
   - LTL-Sketcher come baseline con localizzazione oracolo;
   - Roy et al. per la sintesi da soli positivi.
4. **RuleRunner.** Rilassamento continuo di operatori e atomi sulla rete, gradienti sulle tracce per localizzare e proporre gli edit, verifica simbolica dei candidati.
5. **Il controllo onesto è contro S1.** Se la rete serve solo a localizzare e S1 fa lo stesso, il vantaggio non è neurale.
6. **Curve di scalabilità.** Al crescere di edit, dimensione della formula, alfabeto, lunghezza e rumore del log. Mostrare dove il simbolico esplode, se esplode.

**[parere] Prospettiva realistica.** Che RuleRunner vada meglio è plausibile ma non garantito. L'unico indizio vicino, H7b, è a favore del simbolico a parità di informazione. Il claim realistico è "scala meglio e regge il rumore negli spazi di edit grandi, con qualche perdita di ottimalità", non "batte tutti ovunque". Sui casi piccoli ed esatti il simbolico probabilmente resta migliore.

## 5. Apprendimento della specifica (H7, H7b, H8)

**[verificato]** In H7b il confronto era leale: il selettore simbolico riceveva le stesse feature e le stesse etichette, e ha recuperato 45/330 specifiche esatte contro 35/330 dei gate. **[parere]** L'esperimento era però una selezione di feature su moduli fissi, quindi non poteva mostrare un vantaggio neurale. Il test che conta, percezione e specifica insieme (H8), non è mai stato eseguito. Se il repair (§4) diventa la direzione principale, ne è il naturale proseguimento.

## 6. Ordine di lavoro suggerito

| Passo | Cosa | Costo indicativo | Cosa decide |
|---|---|---|---|
| 1 | Vettorizzare la rete fattorizzata (H10) | 1–2 giorni | Se ogni tempo successivo è difendibile |
| 2 | Inviare l'email a Winkler et al. per le istanze originali | mezz'ora più l'attesa | Se il limite di costruzione si vede su modelli reali |
| 3 | Studio sistematico del limite di costruzione, con automi locali, buffer circolare e controcaso | 2–3 giorni | Quanto pesa il contributo di scalabilità |
| 4 | Benchmark di repair a due bracci con baseline simboliche forti (prima senza rete) | 3–5 giorni | Se esiste margine per la rete nel repair |
| 5 | Repair con rete rilassata e gradienti, contro S1 | dopo il passo 4 | Se il vantaggio è neurale |
| 6 | Novità bibliografica e revisione delle prove sul fuzzy in streaming, poi esperimento piccolo | 1–2 giorni più revisione esterna | Se la parte teorica regge da sola |
| 7 | Test GPU e input categorici | 2–4 giorni | Se la posizione "come Maggi, ma con GPU e input soft" è dimostrata |

## 7. Regole da tenere

- Confronto principale contro le **implementazioni rilasciate**. I controlli costruiti in casa vanno nelle ablazioni.
- Per ogni confronto: stesso input, stesso output, stesse operazioni cronometrate, padding dichiarato.
- Non presentare la fattorizzazione come originale: è nota (Maggi, Bauer e Falcone, ProgMon). Il contributo è la sua realizzazione in una rete con garanzie, più ciò che la rete aggiunge, una volta dimostrato.
- Non dire nulla sulla GPU senza misure GPU.
- Tenere distinti il verdetto *se finisse ora*, quello permanente e quello anticipatorio, e tenere distinti score fuzzy e probabilità.
- Nel repair, registrare sempre la soluzione tautologica come controllo.
