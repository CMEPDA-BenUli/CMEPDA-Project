
Risultati Sperimentali e Verifiche
==================================

Questa sezione raccoglie i test di verifica effettuati sui modelli pre-addestrati tramite il modulo di inferenza ``cmepda.predict``,
gli esperimenti di *domain adaptation* condotti con il modulo ``cmepda.fine_tuning`` e i risultati quantitativi
(accuratezza sul conteggio e MAE), corredati dalle specifiche di generazione dei dati, da esempi visivi delle predizioni
e dalle curve di addestramento (*loss history*) per i modelli principali.




Inferenza sui modelli pre-addestrati (``predict.py``)
-----------------------------------------------------

Tre modelli pre-addestrati sono stati valutati su campioni indipendenti generati con ``genera_dati`` (``OUT_RING = 1``, ``OUT_CENTER = 1``,
seed dedicati non visti in fase di addestramento). Per ciascun modello sono state misurate:

- **Accuratezza sul conteggio**: percentuale di eventi in cui il numero predetto di anelli coincide con quello reale.
- **MAE centro e raggio**: errore assoluto medio in pixel tra anelli reali e predetti, calcolato su tutti gli eventi tramite abbinamento ottimo invariante alle permutazioni.

.. list-table:: Riepilogo delle prestazioni dei modelli pre-addestrati (i parametri non specificati si riferiscono ai valori di default)
   :header-rows: 1
   :widths: 46 18 18 18

   * - Configurazione del modello
     - Accuratezza Conteggio
     - MAE Centro (px)
     - MAE Raggio (px)
   * - ``MAX_RINGS=3``, ``NOISE_DOTS=0``, ``OUT_RING=1``, ``OUT_CENTER=1``
     - **93.8%**
     - 4.21 ± 4.69
     - **1.73 ± 1.53**
   * - ``MAX_RINGS=3``, ``NOISE_DOTS=4``, ``OUT_RING=1``, ``OUT_CENTER=1``
     - **93.8%**
     - **3.89 ± 2.61**
     - 2.11 ± 1.65
   * - ``MAX_RINGS=5``, ``NOISE_DOTS=0``, ``OUT_RING=1``, ``OUT_CENTER=1``
     - **93.8%**
     - 6.57 ± 6.77
     - 2.00 ± 1.91

Confronto visivo delle predizioni
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. figure:: _static/predict/r3_n0_grid.png
   :width: 85%
   :align: center

   **Modello** ``MAX_RINGS=3``, ``NOISE_DOTS=0``, ``OUT_RING=1``, ``OUT_CENTER=1``: ricostruzione accurata sia degli anelli completi sia degli archi parziali tagliati dai bordi dell'immagine (errore relativo medio sul raggio: 12.36%).

.. figure:: _static/predict/r3_n4_grid.png
   :width: 85%
   :align: center

   **Modello** ``MAX_RINGS=3``, ``NOISE_DOTS=4``, ``OUT_RING=1``, ``OUT_CENTER=1``: la rete mantiene un'accuratezza del 93.8% ignorando efficacemente i 4 pixel isolati di rumore presenti in ciascun evento (errore relativo medio sul raggio: 14.75%).

.. figure:: _static/predict/r5_n0_grid.png
   :width: 85%
   :align: center

   **Modello** ``MAX_RINGS=5``, ``NOISE_DOTS=0``, ``OUT_RING=1``, ``OUT_CENTER=1``: anche in presenza di 5 anelli fortemente sovrapposti su una griglia **64 × 64**, l'accuratezza sul conteggio resta al 93.8% con un MAE sul raggio di 2.00 px (errore relativo: 14.09%).

Domain Adaptation tramite Fine-Tuning (``fine_tuning.py``)
----------------------------------------------------------

Per verificare l'efficacia del modulo ``cmepda.fine_tuning``, il modello ``MAX_RINGS=3``, ``NOISE_DOTS=0``, ``OUT_RING=1``, ``OUT_CENTER=1``
(addestrato su 650.000 eventi privi di rumore) è stato adattato a un dominio rumoroso
(``NOISE_DOTS=4``) attraverso due stadi progressivi, valutando sempre le prestazioni sullo
stesso test set indipendente di **500 eventi**:

1. **Prima del Fine-Tuning**: il modello iniziale viene applicato direttamente ai dati con rumore senza alcun riaddestramento.
2. **Primo Fine-Tuning (Partial FT su 5.000 eventi)**: vengono congelati i primi tre blocchi convoluzionali (``conv2d``, ``conv2d_1``, ``conv2d_2``) e riaddestrati solo gli strati profondi (``conv2d_3``, ``conv2d_4``, ``dense``, ``coords``, ``count``) con ``learning_rate = 1e-4``.
3. **Secondo Fine-Tuning (Full FT su 20.000 eventi)**: viene sbloccata l'intera rete con ``learning_rate = 5e-5`` su 20.000 eventi (~3% del dataset originale).

.. list-table:: Confronto delle prestazioni prima e dopo il fine-tuning (500 eventi con ``NOISE_DOTS=4``)
   :header-rows: 1
   :widths: 34 22 22 22

   * - Fase
     - Accuratezza Conteggio
     - MAE Centro (px)
     - MAE Raggio (px)
   * - **1. Prima del Fine-Tuning**
     - 58.80%
     - 8.68 ± 9.80
     - **2.53 ± 2.33**
   * - **2. Dopo (Partial FT, 5k eventi)**
     - 84.40% (+25.60%)
     - 8.95 ± 7.16
     - 2.72 ± 2.13
   * - **3. Dopo (Full FT, 20k eventi)**
     - **87.80% (+29.00%)**
     - **8.25 ± 6.47**
     - 2.61 ± **2.03**

Analisi del confronto
^^^^^^^^^^^^^^^^^^^^^

- **Prima del Fine-Tuning (58.80%)**: in assenza di fine-tuning, la rete sovrastima sistematicamente il numero di anelli interpretando i pixel isolati di fondo come archi parziali vicini ai bordi, con elevata dispersione nell'errore sul centro (± 9.80 px).
- **Partial Fine-Tuning su 5k eventi (84.40%)**: con meno dell'1% dei dati originali, il riaddestramento degli strati profondi elimina i falsi cerchi nel vuoto e recupera **+25.60 punti percentuali** sul conteggio, pur mostrando ancora qualche sdoppiamento su cluster densi (es. Evento #8).
- **Full Fine-Tuning su 20k eventi (87.80%)**: lo sblocco completo della rete consente anche ai filtri convoluzionali iniziali di filtrare il rumore, riducendo sia l'errore medio sul centro (**8.25 px**) sia la deviazione standard delle predizioni (**± 6.47 px** sul centro e **± 2.03 px** sul raggio).

.. figure:: _static/fine_tuning/01_prima_ft_grid.png
   :width: 85%
   :align: center

   **1. Prima del Fine-Tuning**: la rete genera falsi anelli per giustificare i punti isolati di rumore (es. Eventi #0, #3, #4, #8).

.. figure:: _static/fine_tuning/02_partial_ft_grid.png
   :width: 85%
   :align: center

   **2. Dopo il Primo Fine-Tuning (Partial FT, 5.000 eventi)**: eliminazione dei falsi cerchi nel vuoto e netto recupero sul conteggio (84.40%).

.. figure:: _static/fine_tuning/03_full_ft_grid.png
   :width: 85%
   :align: center

   **3. Dopo il Secondo Fine-Tuning (Full FT, 20.000 eventi)**: riduzione delle doppie predizioni su singoli anelli (es. Evento #8) e massima precisione geometrica (87.80%).






Risultati, generazione dati, esempi e Loss History dei modelli
--------------------------------------------------------------

Vengono qui riepilogati i parametri di generazione dei dati e i risultati sul test set
(accuratezza sul conteggio e errore assoluto medio **MAE**) per i modelli principali,
insieme a esempi visivi delle predizioni e alle curve di costo (*loss history*).

Specifiche di generazione dei dati e prestazioni
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Tutti i dataset sono costituiti da immagini :math:`64 \times 64` con raggi in
:math:`[9.0, 22.0]\,\text{px}` (``SIGMA_R = 0.7``) e numero di punti per anello in
``[9, 25]``, ma differiscono per numero massimo di cerchi, rumore e vincoli geometrici
rispetto ai bordi della matrice:

- **``OUT_RING = 0, OUT_CENTER = 0``**: l'intero anello deve restare dentro la matrice :math:`64 \times 64`.
- **``OUT_RING = 1, OUT_CENTER = 0``**: l'anello può uscire dai bordi, ma il centro resta dentro :math:`[0, 64)`.
- **``OUT_RING = 1, OUT_CENTER = 1``**: anche il centro può collocarsi fuori dalla matrice (archi parziali), con almeno ``MIN_DOT_OUT = 5`` punti visibili.

.. list-table:: Generazione dati, accuratezza sul conteggio e MAE dei modelli principali
   :header-rows: 1
   :widths: 18 26 12 13 13 18

   * - Modello
     - Generazione dati (cerchi, rumore, bordi, campioni)
     - Acc. conteggio
     - MAE totale
     - MAE centri
     - MAE raggi
   * - **``model_3c_0.py``** (``model_3c_0`` )
     - Fino a 3 cerchi, rumore ``0``, interni (:math:`64 \times 64`), 1.700.000 campioni
     - **98.92%**
     - **0.81 px**
     - 0.84 px
     - 0.74 px
   * - **``model_3c_3.py``** (``model_3c_3``)
     - Fino a 3 cerchi, rumore ``3``, ``OUT_RING=1, OUT_CENTER=1``, 2.400.000 campioni
     - **96.03%**
     - **2.13 px**
     - 2.26 px
     - 1.86 px
   * - **``model_3c_5.py``** (``model_3c_5``)
     - Fino a 3 cerchi, rumore ``5``, ``OUT_RING=1, OUT_CENTER=1``, 2.400.000 campioni
     - **94.42%**
     - **2.35 px**
     - 2.54 px
     - 1.97 px
   * - **``model_5c_0.py``** (``model_5c_0``)
     - Fino a 5 cerchi, rumore ``0``, ``OUT_RING=1, OUT_CENTER=1``, 1.900.000 campioni
     - **92.25%**
     - **2.67 px**
     - 2.94 px
     - 2.14 px

*(Nota: gli script dei modelli sono caricati nella repository e presentano leggere differenze architetturali e di configurazione tra loro.).*
*(Nota.2: in ``model_5c_0.py`` è riportata anche una verifica su 3 cerchi con rumore con accuratezza del conteggio al 33.54% e MAE complessivo di 14.69 px; questo mostra come poco rumore influisce sulle predizioni.)*

Esempi di predizioni e Loss History
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

I cerchi verdi sono quelli esatti da predirre, quelli rossi sono i predetti dalla NN.

.. figure:: _static/trained_models/test_predictions_3c_0.png
   :width: 85%
   :align: center

   **Esempio di predizioni (``model_3c_0``)**: fino a 3 anelli interni senza rumore (accuratezza conteggio 98.92%, MAE totale 0.81 px); ricostruzione molto precisa di centri e raggi su eventi puliti.

.. figure:: _static/trained_models/training_history_3c_0.png
   :width: 85%
   :align: center

   **Loss history (``model_3c_0``)**: andamento delle curve di training e validation (loss complessiva, conteggio e coordinate) durante l'addestramento su 1.700.000 eventi senza rumore.

.. figure:: _static/trained_models/test_predictions_3c_3.png
   :width: 85%
   :align: center

   **Esempio di predizioni (``model_3c_3``)**: fino a 3 anelli con 3 punti di rumore e bordi aperti (accuratezza conteggio 96.03%, MAE totale 2.13 px); buona separazione tra anelli/archi reali e punti spuri.

.. figure:: _static/trained_models/training_history_3c_3.png
   :width: 85%
   :align: center

   **Loss history (``model_3c_3``)**: evoluzione delle funzioni di costo su training e validation set su 2.400.000 eventi con ``NOISE_DOTS = 3``.

.. figure:: _static/trained_models/test_predictions_3c_5.png
   :width: 85%
   :align: center

   **Esempio di predizioni (``model_3c_5``)**: fino a 3 anelli con 5 punti di rumore e bordi aperti (accuratezza conteggio 94.42%, MAE totale 2.35 px); leggero aumento dell'incertezza geometrica al crescere del rumore.

.. figure:: _static/trained_models/training_history_3c_5.png
   :width: 85%
   :align: center

   **Loss history (``model_3c_5``)**: andamento della loss di addestramento e validazione su 2.400.000 eventi con ``NOISE_DOTS = 5``.

.. figure:: _static/trained_models/test_predictions_5c_0.png
   :width: 85%
   :align: center

   **Esempio di predizioni (``model_5c_0``)**: fino a 5 anelli senza rumore con bordi aperti (accuratezza conteggio 92.25%, MAE totale 2.67 px); ricostruzione in presenza di maggiore molteplicità e possibili sovrapposizioni.

.. figure:: _static/trained_models/test_predictions_5c_0_on_noise.png
   :width: 85%
   :align: center

   **Verifica fuori dominio su rumore (``model_5c_0``)**: test di ``model_5c_0`` su 3 anelli con rumore (accuratezza conteggio 33.54%, MAE totale 14.69 px), che illustra il degrado quando il rumore non è presente in training.

.. figure:: _static/trained_models/training_history_5c_0.png
   :width: 85%
   :align: center

   **Loss history (``model_5c_0``)**: andamento delle curve di training e validation loss durante l'addestramento su 1.900.000 eventi fino a 5 anelli senza rumore.



Confronto diretto tra rete neurale e algoritmo Histogram
--------------------------------------------------------

Il confronto sperimentale è stato effettuato sui medesimi **10.000 eventi** del test set ``dataset/test.npz``, generato con immagini di dimensione :math:`64 \times 64`, fino a 3 anelli per evento, 2 punti di rumore e possibilità di anelli e centri esterni alla matrice (``OUT_RING = 1``, ``OUT_CENTER = 1``).

Sono stati confrontati il modello neurale pre-addestrato ``ring_model_3c_3.keras`` e l'algoritmo Histogram implementato su GPU tramite PyCUDA.

.. list-table:: Confronto delle prestazioni sul test set (10.000 eventi)
   :header-rows: 1
   :widths: 18 14 14 14 14 13 13

   * - Metodo
     - Accuratezza (%)
     - MAE centri (px)
     - MAE raggi (px)
     - MAE totale (px)
     - Tempo totale (s)
     - Tempo medio (ms/evento)
   * - Rete neurale
     - **96.40**
     - **2.20**
     - 1.84
     - **2.08**
     - 8.998
     - 0.900
   * - Histogram GPU
     - 92.40
     - 3.56
     - **1.78**
     - 2.97
     - **1.820**
     - **0.182**

**Analisi dei risultati**

La rete neurale ottiene un'accuratezza sul conteggio del **96.40%**, superiore di 4 punti percentuali rispetto al 92.40% raggiunto da Histogram. Anche la ricostruzione geometrica complessiva risulta migliore per la rete neurale, con un MAE totale di 2.08 px contro i 2.97 px di Histogram. In particolare, la differenza più evidente riguarda la stima dei centri, mentre Histogram ottiene un MAE leggermente inferiore sui raggi (1.78 px contro 1.84 px).

Dal punto di vista computazionale, Histogram richiede 1.820 s per elaborare l'intero test set, con un tempo medio di 0.182 ms per evento. La rete neurale richiede invece 8.998 s per l'inferenza e la formattazione dei risultati, pari a 0.900 ms per evento. Nell'intervallo effettivamente misurato, Histogram risulta quindi circa **4.95 volte più veloce**.

**Nota sui tempi di esecuzione:** le misurazioni non comprendono esattamente le stesse operazioni. Per la rete neurale il tempo riportato comprende ``model.predict()`` e la formattazione delle predizioni, escludendo il caricamento del modello, il warm-up e la preparazione degli input. Per Histogram il tempo comprende l'estrazione degli hit sulla CPU, l'allocazione dei buffer GPU, i trasferimenti tra CPU e GPU, l'esecuzione dei kernel e il riordinamento delle predizioni. Sono invece esclusi il caricamento del dataset, la costruzione della griglia dei centri e la compilazione dei kernel CUDA. Il rapporto tra i tempi va pertanto interpretato come indicativo e non come un confronto completamente equivalente.

Le metriche geometriche sono calcolate mediante abbinamento ottimo invariante alle permutazioni, confrontando i parametri predetti con quelli reali. L'accuratezza del conteggio viene valutata separatamente.

**Nota sui parametri di histogram:** I parametri per questa esecuzione sono gli stessi scelti per la seconda configurazione del paragrafo che segue.

Confronto visivo delle ricostruzioni
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Per completare il confronto quantitativo, vengono riportate le ricostruzioni
dei primi 30 eventi del test set effettuate dai due algoritmi.
Le immagini sono presentate nello stesso ordine, in modo da consentire
un confronto diretto evento per evento.

Gli anelli reali sono rappresentati in verde tratteggiato, mentre quelli
ricostruiti dai due metodi sono rappresentati in rosso.

.. list-table:: Confronto visivo delle predizioni sui primi 30 eventi
   :header-rows: 1
   :widths: 50 50

   * - Rete neurale
     - Histogram GPU
   * - .. image:: _static/comparison/nn_predictions.png
          :width: 100%
     - .. image:: _static/comparison/histogram_predictions.png
          :width: 100%






Possibili configurazioni dei parametri Histogram
------------------------------------------------

I parametri dell'algoritmo Histogram possono essere adattati alle caratteristiche
del dataset, in particolare al numero di punti di rumore e alla possibilità
che gli anelli o i loro centri si trovino fuori dalla matrice.
Di seguito vengono riportati alcuni esempi di configurazione, da considerare
come possibili scelte e non come valori ottimali in senso assoluto.

**1. Tre anelli con due punti rumore, completamente interni alla matrice**

Una possibile configurazione per immagini con tre anelli, 2 punti rumore e
con circonferenze interamente contenute nell'immagine è:

.. code-block:: python

   MAX_RINGS = 3
   NOISE_DOTS = 2
   OUT_RING = 0
   OUT_CENTER = 0

   HIST_BIN_SIZE = 1
   HIST_THRESHOLD = 2
   HIST_GRID_STEP = 0.75
   BLOCK_SIZE = 512
   HIST_PEEL_TOL = 1.6
   HIST_MIN_HITS = 6
   HIST_BATCH_SIZE = 32

**2. Tre anelli con un punto di rumore e geometria aperta**

Per immagini con un punto di rumore per evento e possibilità di anelli
parzialmente tagliati dai bordi, con centri anche esterni alla matrice,
è stata utilizzata la seguente configurazione:

.. code-block:: python

   MAX_RINGS = 3
   NOISE_DOTS = 1
   OUT_RING = 1
   OUT_CENTER = 1

   HIST_BIN_SIZE = 1
   HIST_THRESHOLD = 2
   HIST_GRID_STEP = 0.5
   BLOCK_SIZE = 512
   HIST_PEEL_TOL = 1.6
   HIST_MIN_HITS = 4
   HIST_BATCH_SIZE = 32

**Risultati delle configurazioni sperimentate**

Le seguenti prestazioni si riferiscono alle esecuzioni effettivamente
effettuate su 10.000 eventi. La prima configurazione misurata utilizzava
due punti di rumore (``NOISE_DOTS = 2``), pur mantenendo gli anelli
completamente interni alla matrice.

.. list-table:: Risultati Histogram su diverse configurazioni del dataset
   :header-rows: 1
   :widths: 28 14 14 14 15 15

   * - Dataset
     - Accuratezza (%)
     - MAE centri (px)
     - MAE raggi (px)
     - MAE totale (px)
     - Tempo (s)
   * - 3 anelli, 2 rumori, interni
     - **97.16**
     - **0.93**
     - **0.64**
     - **0.83**
     - 1.000
   * - 3 anelli, 1 rumore, bordi aperti
     - 94.09
     - 3.17
     - 1.72
     - 2.69
     - 3.437

**Confronto visivo delle ricostruzioni**

Le immagini seguenti mostrano alcuni esempi delle predizioni Histogram
nelle due configurazioni sperimentate. Gli anelli reali sono rappresentati
in verde tratteggiato, quelli ricostruiti in rosso.

.. list-table:: Predizioni Histogram sui due dataset
   :header-rows: 1
   :widths: 50 50

   * - Anelli interni, 2 punti di rumore
     - Bordi aperti, 1 punto di rumore
   * - .. image:: _static/parametri_hist/histogram_3c_2noise_inside.png
          :width: 100%
     - .. image:: _static/parametri_hist/histogram_3c_1noise_outside.png
          :width: 100%
