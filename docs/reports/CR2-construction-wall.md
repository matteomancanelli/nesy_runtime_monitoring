# CR2: muro di costruzione, crossover end-to-end e controcaso

Workstream CR2 del [piano di dicembre](PIANO-ATTACCO-2026-12.md). Il protocollo preregistrato è [CR2-protocol.md](CR2-protocol.md). Il run è partito il 9 dicembre alle 12:19 (subito dopo CR1, in catena automatica) ed è finito il 10 dicembre alle 04:11 con `ALL_DONE`. È stato fermato una volta su richiesta dell'autore (dalle 16:59 alle 19:07 del 9 dicembre) e ripreso senza perdita di dati. Ogni numero qui sotto è rigenerato da `results/cr2_construction_wall/`; nessun numero viene da report precedenti, salvo il ricontrollo della sezione 7, rifatto sui file grezzi di `results/winkler_pm/`.

## In breve

- **G0 (correttezza): passa.**
  - Gate: 17 unità ok, 0 discrepanze su 81.815 prefissi; 121 test passati.
  - Griglia: 0 discrepanze su 13.491.539 prefissi controllati (bit *stop-now* e verdetto finale, ogni metodo contro il riferimento diretto).
- **H1 (muro): passa, con le previsioni centrate.** Con 2,5 GiB di RSS per albero di processi e 900 s, il DFA globale di Spot si ferma a `resp` n=11, `delayG` k=22 e `nestedG` k=19; Lydia a n=24, k=21 e k=18. La rete si costruisce fino a 64 su tutte e tre, in al più 0,87 s.
- **H2 (controcaso): confermato.** Su `delayF` = F(a ∧ X^k b) la rete raddoppia a ogni k (2^k radici; 806 s a k=13), mentre Spot costruisce in 0,15 s. Nel replay la rete è circa 2.700× più lenta della tabella a k=13. Qui la rete non vince mai.
- **H3 (automi locali): confermato.** Su `resp` e `declare_mix` gli automi locali si costruiscono in tempo quasi lineare e battono la rete in replay a ogni taglia: la rete non vince lì. Su `delayG` e `nestedG` (una formula sola) locale = globale e il muro è lo stesso.
- **H4 (criterio del piano): soddisfatto, con una precisazione su b=1.**
  - Il criterio (la rete batte ogni baseline generale che si costruisce per ogni K in [10², 10⁵]) vale su `delayG` e `nestedG`.
  - Vicino al muro, a b=128, il crossover K* è ≈ 9×10⁵ tracce contro la tabella Spot (`delayG` k=21) e ≈ 10⁶ (`nestedG` k=18), come previsto.
  - A b=1 il crossover vicino al muro è più basso, ≈ 9×10³: lì il criterio vale solo oltre il muro.
  - Oltre il muro la rete è l'unico metodo generale che gira.
- **H5 (buffer scritto a mano): confermato solo end-to-end.** Il buffer si costruisce in ~10 µs e vince end-to-end su ogni K realistico. Nel replay per traccia, però, la tabella Spot percorsa in Python è più veloce del buffer dove si costruisce (per esempio 0,0032 contro 0,0054 ms/traccia a `delayG` k=21, b=128).
- **Sensibilità al cap.** A 4 GiB Spot costruisce `delayG` k=22 e `nestedG` k=19 (4.194.304 stati ciascuno): il muro si sposta di un passo. Gli stati raddoppiano a ogni passo, quindi la posizione del muro cresce come log₂ della memoria. Lydia non si sposta su nessuna famiglia.
- **`declare_mix` (nessuna previsione).** Le congiunzioni casuali di vincoli Declare collassano: il DFA globale ha 3–12 stati fino a 48 vincoli. A 64 vincoli (25 attività), però, Spot e Lydia superano il cap anche a 4 GiB. Gli automi locali e la rete si costruiscono in ~1 s.
- **Benchmark reale (ricontrollo).** Sui modelli Declare reali ricostruiti (Winkler et al.) Spot 2.16.3 MTDFA costruisce tutti gli 80 modelli in al più 21,8 s. Il muro dunque non compare su quel benchmark: è un fenomeno delle famiglie con annidamento temporale profondo sotto G.

## 1. Cosa è stato fatto

- **Codice:** `experiments/cr2_construction_wall/`.
  - `families_cr2.py`: famiglie, valutatore diretto LTLf vettorizzato (riferimento), generatori di tracce.
  - `methods_cr2.py`: runner (tabella in Python, gather batch, automi locali, buffer), costruzione condivisa, wrapper Lydia e Spot da solo.
  - `common_cr2.py`, `worker.py`, `driver.py`, `derive.py`, `run_after_cr1.sh`, `run_overnight.sh`.
  - Fingerprint del codice: `37ae1d95a3595676` (invariato per tutto il run).
- **Famiglie:**
  - `resp`: ∧ᵢ G(aᵢ → F bᵢ), n ∈ {2, …, 64}.
  - `delayG`: G(a → X^k b), k ∈ {1, …, 64}.
  - `nestedG`: G(a → X^k (b ∨ X³ c)), k ∈ {1, …, 64}.
  - `delayF` (controcaso): F(a ∧ X^k b), k ∈ {1, …, 13}.
  - `declare_mix`: congiunzione di n vincoli Declare (8 template di Winkler et al.) su un pool di ⌊n/2⌋+2 attività condivise, seed 20261209, duplicati riestratti; n ∈ {4, …, 64}.
- **Metodi (stesso contratto di input e output):**
  - generali: tabella Spot 2.16.3 `ltlf2dfa` percorsa in Python (`DFA`) e con gather batch (`DFA_batch`); Lydia (solo costruzione); automi locali Spot, uno per congiunto (`local`, `local_batch`); DeepDFA rilasciato; rete vettorizzata di CR1 (`root_vec`);
  - controllo dichiarato: buffer a registri a scorrimento scritto a mano per le famiglie a ritardo (`buffer`).
- **Metriche:** costo di costruzione C, costo di replay per traccia r a b ∈ {1, 16, 128}, costo end-to-end C + K·r, crossover K*, picco di RSS dell'albero di processi.
- **Ambiente:** CPU, un thread, `taskset` sul core 2, WSL2 su laptop; 3 seed × 256 tracce cronometrate per cella; tre ripetizioni di costruzione.

## 2. Muri di costruzione

Taglia più grande costruita / prima taglia che fallisce, con cap di 2,5 GiB di RSS e 900 s (`derived/walls.csv`). Il costo è la mediana della costruzione alla taglia più grande costruita.

| Famiglia | Tabella Spot (DFA) | Lydia | Automi locali | DeepDFA | Rete (`root_vec`) |
|---|---|---|---|---|---|
| `resp` | 10 (313 s) / 11 | 16 (0,27 s) / 24 | 64 (0,78 s) | 10 (391 s) / 11 | 64 (0,87 s) |
| `delayG` | 21 (78 s) / 22 | 20 (24 s) / 21 | 21 (78 s) / 22 | 12 (248 s) / 16 | 64 (0,15 s) |
| `nestedG` | 18 (107 s) / 19 | 17 (30 s) / 18 | 18 (104 s) / 19 | 8 (120 s) / 12 | 64 (0,19 s) |
| `delayF` | 13 (0,15 s) | 13 (0,06 s) | 13 (0,15 s) | 12 (246 s) / 13, timeout | 13 (806 s) |
| `declare_mix` | 48 (0,29 s) / 64 | 48 (0,33 s) / 64 | 64 (0,90 s) | 48 (0,24 s) / 64 | 64 (1,11 s) |

- Tutti i fallimenti sono cap di memoria, tranne DeepDFA su `delayF` k=13 (timeout a 900 s). DeepDFA a `delayG` k=16 e `nestedG` k=12 fallisce con un errore di allocazione di PyTorch (richiesta di 64 e 32 GB), contato come cap.
- DeepDFA, DFA e DFA_batch dipendono dallo stesso automa Spot, quindi falliscono insieme o prima.
- **Stati del DFA vicino al muro:** `delayG` k=21 → 2.097.154; `nestedG` k=18 → 2.097.154; `resp` n=10 → 1.025. La rete alle stesse taglie ha 24, 24 e 20 radici.
- **Previsioni di H1:** Spot a `resp` 11–12 (osservato 11), `delayG` 22–24 (osservato 22), `nestedG` 17–20 (osservato 19).

## 3. Crossover end-to-end

K* è il numero di tracce oltre il quale il baseline diventa più conveniente della rete (`derived/crossover.csv`): sotto K* la rete costa meno end-to-end. Quando il baseline non si costruisce, la rete è l'unico metodo ("solo rete").

| Cella | b | Tabella Spot | Automi locali (batch) | Lydia (+ replay della tabella) | DeepDFA |
|---|---:|---:|---:|---:|---|
| `delayG` k=18 | 1 | 1,0×10³ | 1,0×10³ | 5,4×10² | solo rete |
| `delayG` k=18 | 128 | 1,1×10⁵ | 1,1×10⁵ | 5,8×10⁴ | solo rete |
| `delayG` k=21 | 1 | 8,4×10³ | 9,0×10³ | solo rete | solo rete |
| `delayG` k=21 | 128 | 8,9×10⁵ | 9,2×10⁵ | solo rete | solo rete |
| `nestedG` k=17 | 128 | 4,3×10⁵ | 4,5×10⁵ | 2,9×10⁵ | solo rete |
| `nestedG` k=18 | 1 | 9,7×10³ | 9,9×10³ | solo rete | solo rete |
| `nestedG` k=18 | 128 | 9,7×10⁵ | 9,4×10⁵ | solo rete | solo rete |
| `resp` n=10 | 128 | 6,1×10⁶ | 3,5×10² | la rete non vince mai | la rete vince sempre |

- **Criterio del piano** (`derived/criterion.json`: la rete batte ogni baseline generale costruibile su tutto K ∈ [10², 10⁵]): soddisfatto.
  - `delayG`: a (k=20, b=128), (21, 16), (21, 128) e per ogni b da k=22 in su.
  - `nestedG`: a (16, 128), (17, 128), (18, 16), (18, 128) e per ogni b da k=19 in su.
- **Perché b=1 è diverso.** Il crossover è il rapporto fra il divario di costruzione e quello di replay. A b=1 la rete paga il dispatch delle operazioni torch per ogni passo (lo stesso effetto misurato in CR1), quindi il divario di replay è circa 100× quello a b=128 e K* scende di due ordini di grandezza.
- **Replay a b=128, ms/traccia** (`derived/replay.csv`):

| Cella | DFA | DFA_batch | local_batch | buffer | Rete |
|---|---:|---:|---:|---:|---:|
| `delayG` k=21 | 0,0032 | 0,0059 | 0,0072 | 0,0054 | 0,091 |
| `delayG` k=64 | — | — | — | 0,017 | 0,30 |
| `nestedG` k=18 | 0,0034 | 0,0058 | 0,0065 | 0,0073 | 0,115 |
| `nestedG` k=64 | — | — | — | 0,022 | 0,42 |
| `resp` n=64 | — | — | 0,0175 | — | 0,110 |
| `declare_mix` n=48 | 0,0030 | 0,0056 | 0,0144 | — | 0,142 |

  Dove la tabella si costruisce, la rete è 28–47× più lenta della tabella in Python e 6–18× più lenta degli automi locali in batch. Il vantaggio della rete è tutto nella costruzione.

## 4. Controcaso `delayF`

| k | Rete: costruzione | Rete: radici | Rete: replay b=128 | Spot: costruzione | Spot: stati | DeepDFA: costruzione |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 14,8 s | 256 | 0,19 ms | 0,03 s | 257 | 0,96 s |
| 10 | 108 s | 1.024 | 0,64 ms | 0,03 s | 1.025 | 17,7 s |
| 12 | 418 s | 4.096 | 2,87 ms | 0,08 s | 4.097 | 246 s |
| 13 | 806 s | 8.192 | 5,98 ms | 0,15 s | 8.193 | timeout (900 s) |

- La rete cresce come 2^k sia nella costruzione sia nel replay, come la chiusura di progression di F(a ∧ X^k b) impone.
- Il DFA minimo cresce allo stesso modo (2^k + 1 stati), ma Spot lo costruisce in frazioni di secondo e lo percorre a costo costante per passo.
- Contro la tabella e gli automi locali la rete non vince mai, a nessun K. Contro DeepDFA vince da k ≥ 8 per K abbastanza grandi (K > 1,3×10⁴ a k=8, b=128; K > 33 a k=12, b=1), perché anche DeepDFA paga la dimensione densa.
- La griglia si ferma a k=13, quindi il timeout di 900 s della rete non è stato raggiunto (806 s a k=13). Al ritmo osservato (×2 per passo) cadrebbe a k=14.

## 5. Automi locali (H3)

- **`resp`.** Costruzione locale 0,78 s a n=64 (contro 0,87 s della rete). Nel replay a b=128 `local_batch` costa 0,0175 ms contro 0,110 della rete. La rete vince contro gli automi locali solo per K sotto qualche centinaio di tracce a n=10 e mai alle taglie più grandi.
- **`declare_mix`.** Stesso quadro: gli automi locali battono la rete su ogni K a ogni taglia, anche a n=64, dove il DFA globale non si costruisce.
- **`delayG` e `nestedG`.** Una formula sola: gli automi locali coincidono con il DFA globale (stessi stati, stessa costruzione, stesso muro).
- Questo delimita il contributo: il vantaggio della rete richiede una sottoformula singola il cui automa esplode, non una congiunzione di molti vincoli piccoli.

## 6. Sensibilità al cap di memoria

Fase `sens`: Spot o Lydia da soli, alla prima taglia fallita, con cap di 4 GiB e 1.800 s (`raw/sens.jsonl`).

| Unità | Esito | Dettaglio |
|---|---|---|
| Spot `delayG` k=22 | costruito | 50 s, 4.194.304 stati, picco 4,03 GB |
| Spot `nestedG` k=19 | costruito | 77 s, 4.194.304 stati, picco 4,25 GB |
| Spot `resp` n=11 | cap | oltre 4 GiB |
| Spot `declare_mix` n=64 | cap | 4,60 GB |
| Lydia `resp` n=24, `delayG` k=21, `nestedG` k=18, `declare_mix` n=64 | cap | out of memory o oltre 4 GiB |

- Raddoppiare la memoria sposta il muro di Spot di un passo sulle famiglie a ritardo, perché gli stati raddoppiano per passo. La posizione del muro è quindi un fatto della memoria disponibile, non una costante: va riportata con il cap.
- La costruzione "Spot da solo" (50 s a k=22) è più rapida della costruzione in griglia (78 s a k=21), perché quest'ultima comprende anche l'esportazione della tabella in Python.

## 7. Ricontrollo: Spot sui modelli Declare reali

Il piano chiedeva di ricontrollare l'affermazione "Spot costruisce tutti i modelli Declare reali". Rifatto sui file grezzi `results/winkler_pm/spotmt_*/results.jsonl` (Spot 2.16.3, backend MTDFA, 180 s e 2,5 GB):

| Impostazione | Modelli | Costruiti | Costruzione massima | Stati massimi |
|---|---:|---:|---:|---:|
| i0.75, s0.2 | 20 | 20 | 21,8 s | 3 |
| i0.75, s0.8 | 20 | 20 | 16,2 s | 996 |
| i0.9, s0.2 | 20 | 20 | 0,3 s | 6 |
| i0.9, s0.8 | 20 | 20 | 0,2 s | 501 |

L'affermazione regge: 80 su 80, al più 21,8 s. Insieme a `declare_mix`, questo dice che sui vincoli Declare il muro non è il caso tipico. Compare su `declare_mix` solo a 64 vincoli su 25 attività, una taglia oltre i modelli estratti dai log reali.

## 8. Deviazioni e caveat

- **Cap di memoria.** Rispetto a WS-A (RLIMIT_AS a 2,5 GiB, 180 s per Spot) il criterio è RSS dell'albero di processi a 2,5 GiB per tutti i metodi, 900 s per la costruzione. Dichiarato nel protocollo prima del run.
- **Cap di sensibilità abbassato a 4 GiB.** Al primo tentativo con 5 GiB il kernel ha ucciso `ltlf2dfa` (OOM killer, `rc=-9`, picco 5,2 GB) prima del watchdog. È stato cambiato solo il driver, fuori dal fingerprint: cap effettivo 4 GiB, SIGKILL contato come cap. La riga d'errore originale resta in `raw/sens.jsonl`.
- **Replay di Lydia non misurato.** Nel calcolo end-to-end, Lydia usa la propria costruzione più il replay della tabella Spot: un limite inferiore per Lydia, quindi favorevole a Lydia.
- **ProgMon assente:** il codice e le istanze non sono disponibili.
- **Interruzioni.** Una fermata chiesta dall'autore (16:59–19:07 del 9 dicembre) e 31 ripetizioni per salti dell'orologio di WSL; nessuna unità persa. Il riavvio della macchina del 9 mattina è avvenuto prima che CR2 partisse.
- **`declare_mix` collassa.** La famiglia non produce DFA grandi fino a 48 vincoli. La si riporta come risultato; non è stata cambiata durante il run.
- **Hardware.** Solo CPU, un thread, su un laptop in WSL2. Nessuna affermazione sulla GPU segue da questi tempi (è CR3).
- **Generalità del vantaggio.** Il vantaggio end-to-end della rete vale solo su famiglie con una singola sottoformula il cui automa esplode (`delayG`, `nestedG`, `resp` contro il DFA globale), non contro gli automi locali sulle congiunzioni né sul controcaso.

## 9. File

- Protocollo: `docs/reports/CR2-protocol.md`.
- Codice: `experiments/cr2_construction_wall/`.
- Grezzi: `results/cr2_construction_wall/raw/{gate,grid,sens,discrepancies}.jsonl`; log `driver.log`, `chain.log`.
- Derivati (`python experiments/cr2_construction_wall/derive.py`): `results/cr2_construction_wall/derived/{gate_summary.json, construction.csv, replay.csv, walls.csv, crossover.csv, e2e_curves.csv, criterion.json}`.
- Ricontrollo della sezione 7: `results/winkler_pm/spotmt_*/results.jsonl`.
