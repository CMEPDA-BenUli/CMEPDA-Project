CMEPDA Project Documentation
============================

Benvenuti nella documentazione ufficiale del progetto **CMEPDA**.

Nella fisica sperimentale delle alte energie — in particolare nei rivelatori a effetto
Cherenkov come i **RICH** (*Ring Imaging Cherenkov*) — il passaggio di particelle cariche
attraverso un radiatore può produrre coni di luce che, proiettati su un piano di fotorivelatori,
formano **anelli circolari**. Dal raggio :math:`r` e dalla posizione del centro
:math:`(x_c, y_c)` di ciascun anello è possibile risalire all'angolo di emissione
Cherenkov e quindi alla velocità e all'identità della particella.

La ricostruzione automatica di questi eventi presenta sfide rilevanti:

* Ogni evento può contenere un numero variabile di anelli.
* Gli anelli possono sovrapporsi parzialmente ed essere contaminati da rumore di fondo o efficienza finita dei sensori.

Per affrontare il problema end-to-end su dati simulati, il package
``cmepda`` implementa due approcci alternativi alla ricostruzione
degli anelli Cherenkov:

- **Deep Learning**: una rete neurale multi-testa basata su Keras 3 / TensorFlow.
- **Histogram su GPU**: un algoritmo basato su istogrammi radiali e peeling iterativo, implementato tramite PyCUDA.

La pipeline Deep Learning si articola nelle seguenti cinque fasi:


1. **Simulazione delle immagini**: generazione di immagini binarie :math:`64 \times 64` contenenti da :math:`1` a :math:`N_{\max}` anelli con parametri geometrici controllati.
2. **Addestramento della rete neurale**: utilizzo del layer custom ``AddCoords2D`` (CoordConv) per fornire a una rete convoluzionale multi-testa le coordinate normalizzate dei pixel, addestrata tramite funzione di costo mascherata e metriche invarianti alle permutazioni dei possibili ordini degli anelli all'interno dell'immagine.
3. **Valutazione delle predizioni**: stima simultanea del numero di anelli (classificazione) e dei parametri geometrici :math:`(x_c, y_c, r)` (regressione) sul test set, con calcolo dell'errore assoluto medio (MAE) e dell'accuratezza, oltre alla visualizzazione grafica delle curve di apprendimento e dei risultati ricostruiti.
4. **Fine-tuning selettivo**: adattamento di un modello ``.keras`` già addestrato tramite controllo dello stato allenabile dei layer, compilazione con learning rate e pesi dedicati e salvataggio del miglior checkpoint e del modello aggiornato.
5. **Inferenza su nuovi dati**: esecuzione diretta delle predizioni di conteggio e geometria :math:`(x_c, y_c, r)` su nuovi array di immagini con esportazione facoltativa in formato JSON e grafici.

Limiti fisici e complessità computazionale
------------------------------------------

L'architettura e la funzione di costo sono progettate per gestire eventi fino a un massimo di
:math:`N_{\max} = 6` anelli per immagine. Questa scelta riflette sia il dominio applicativo sia
la struttura algoritmica della loss:

- **Significato fisico**: nei rivelatori Cherenkov di riferimento (come i RICH), la molteplicità tipica di anelli ricostruiti per singolo evento non supera i **5 anelli** ; fissare :math:`N_{\max} = 6` copre quindi interamente lo spazio fisico di interesse lasciando un margine di sicurezza. Comunque nell'esperimento di ispirazione (NA62) per la natura dei decadimenti interessati la maggior parte degli eventi triggerati ha 1 o 3 anelli, con una frazione trascurabile di eventi a 5 anelli, per questo si mettono a disposizione anche modelli addestrati con :math:`N_{\max} = 3` anelli per applicazioni più specifiche.
- **Complessità della funzione di costo**: per garantire l'invarianza rispetto all'ordinamento degli anelli predetti, la loss custom valuta tutte le :math:`N!` permutazioni possibili tra predizioni e *ground truth*, con complessità fattoriale **O(N!)**. Fino a **N ≤ 6** (:math:`6! = 720` permutazioni) questo approccio è computazionalmente efficiente su GPU; qualora si volesse estendere il modello a molteplicità sensibilmente più elevate (:math:`N > 6`), risulterebbe preferibile sostituire il calcolo su tutte le permutazioni con l'**algoritmo ungherese** (*linear sum assignment*), con complessità polinomiale **O(N³)**.


Modelli pre-addestrati disponibili
----------------------------------

Nella repository sono messi a disposizione i pesi pre-addestrati dell'architettura
``RingModel_PermMultiHead`` addestrati su dataset simulati fino a **2.400.000** eventi
nelle principali configurazioni fisiche. I risultati e le metriche di valutazione di
ciascun modello sono riportati nella sezione **Risultati sperimentali** (pagina ``results``):



- **``model_3c_0.py``**: fino a **3 anelli**, **0 punti di rumore**,
  anelli generati internamente alla matrice :math:`64 \times 64`, addestrato su
  **1.700.000** eventi.
- **``model_3c_3.py``**: fino a **3 anelli**, **3 punti di rumore** (``NOISE_DOTS = 3``),
  anelli e centri ammessi anche fuori dalla matrice (``OUT_RING = 1``, ``OUT_CENTER = 1``),
  addestrato su **2.400.000** eventi.
- **``model_3c_5.py``**: fino a **3 anelli**, **5 punti di rumore** (``NOISE_DOTS = 5``),
  anelli e centri ammessi anche fuori dalla matrice (``OUT_RING = 1``, ``OUT_CENTER = 1``),
  addestrato su **2.400.000** eventi.
- **``model_5c_0.py``**: fino a **5 anelli**, **0 punti di rumore** (``NOISE_DOTS = 0``),
  anelli e centri ammessi anche fuori dalla matrice (``OUT_RING = 1``, ``OUT_CENTER = 1``),
  addestrato su **1.900.000** eventi.



Confronto tra rete neurale e algoritmo Histogram
------------------------------------------------

Il progetto implementa e confronta due approcci alternativi alla ricostruzione degli anelli Cherenkov:

- **Rete neurale (RingModel_PermMultiHead)**: approccio basato su Deep Learning, che predice simultaneamente il numero di anelli e i relativi parametri geometrici.
- **Histogram su GPU**: approccio algoritmico basato sul calcolo di istogrammi radiali e su una procedura iterativa di *peeling*, che individua progressivamente gli anelli e rimuove gli hit associati.

Entrambi gli approcci vengono valutati sullo stesso test set e confrontati utilizzando le medesime metriche: accuratezza sul conteggio degli anelli, MAE delle coordinate dei centri e dei raggi, MAE geometrico complessivo. Vengono inoltre confrontati i tempi di elaborazione, per analizzare il compromesso tra accuratezza e prestazioni computazionali.






.. toctree::
   :maxdepth: 2
   :caption: Indice dei contenuti:

   usage
   results
   api



