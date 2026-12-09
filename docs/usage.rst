Guida all'uso
=============

Installazione
-------------

Clona il repository e installa il pacchetto ``cmepda`` insieme alle dipendenze:

.. code-block:: bash

   git clone https://github.com/CMEPDA-BenUli/CMEPDA-Project.git
   cd CMEPDA-Project
   pip install -e ".[dev,docs]"
   # Oppure, su macchine con GPU NVIDIA e toolkit CUDA per eseguire l'algoritmo Histogram:
   pip install -e ".[dev,docs,gpu]"

Esecuzione della pipeline
-------------------------

Il flusso di lavoro è suddiviso in diversi mdouli:

1. **Generazione del dataset sinteticamente simulato**:

   .. code-block:: bash

      python -m cmepda.genera_dati

   Genera gli archivi ``train.npz``, ``val.npz`` e ``test.npz`` dentro la cartella ``dataset/``.

2. **Addestramento della rete neurale multi-testa**:

   .. code-block:: bash

      python -m cmepda.train

   Avvia il training del modello ``RingModel_PermMultiHead`` e salva i pesi migliori
   (``ring_model_M_best.keras``) e lo storico delle metriche (``history_M.json``)
   nella cartella ``risultati_M/``.

3. **Fine-tuning del modello**:

   .. code-block:: bash

      python -m cmepda.fine_tuning

   Carica un modello ``.keras`` pre-addestrato, permette di congelare o riattivare selettivamente i layer, 
   compila con learning rate e pesi configurabili e riaddestra su dataset ``.npz`` 
   salvando il checkpoint migliore e il modello finale.

4. **Valutazione sul test set e visualizzazione grafica**:

   .. code-block:: bash

      python -m cmepda.evaluate

   Calcola MSE, accuratezza sul conteggio e MAE in pixel (invariante alle permutazioni) sul test set e salva i grafici delle curve di
   apprendimento e dei risultati ricostruiti in ``risultati_M/immagini_M/``.

5. **Inferenza su nuove immagini**:

   .. code-block:: bash

      python -m cmepda.predict --images path/to/images.npy

   Esegue la predizione del conteggio e delle coordinate degli anelli su nuovi array ``.npy`` o ``.npz``. Salva le predizioni in formato ``.npz`` e permette facoltativamente 
   l'esportazione in JSON e la generazione di grafici riepilogativi. Ad esempio, per eseguire l'inferenza direttamente sul test set generato:

   .. code-block:: bash
      
      python -m cmepda.predict --images dataset/test.npz --array-key x_test

6. **Confronto con l'algoritmo Histogram su GPU**:

   .. code-block:: bash

      python -m cmepda.histogram_parallel_gpu

   Esegue l'algoritmo Histogram sul test set ``dataset/test.npz``, utilizzando i parametri definiti in ``config.py``. Calcola l'accuratezza del conteggio, il MAE    dei parametri geometrici e i tempi di esecuzione, consentendo il confronto diretto con la rete neurale.

   A seconda del dataset da analizzare, numero cerchi e rumore i parametri ideal per l'algoritmo cambiano (da cambiare in `config.py`). Se per esempio si è sicuri che i cerchi non sono fuori dall'immagine conviene aumentare la soglia dell'istogramma e del numero minimo di hit, se invece i cerchi sono anche fuori e numero minimo di hit in un cerchio è 5, conviene tenere soglie almeno sotto 4.

   Per salvare le predizioni e il grafico riepilogativo degli eventi ricostruiti:

   .. code-block:: bash

      python -m cmepda.histogram_parallel_gpu --save-predictions --save-plot

   I file ``histogram_predictions.npz`` e ``histogram_predictions.png`` vengono salvati nella cartella ``output_predizioni/``.

Esecuzione dei test
-------------------

Per verificare il corretto funzionamento dei moduli tramite la suite di unit test con ``pytest``:

.. code-block:: bash

   pytest






Possibili configurazioni dei parametri Histogram
------------------------------------------------

I parametri dell'algoritmo Histogram possono essere adattati alle caratteristiche
del dataset, in particolare al numero di punti di rumore e alla possibilità
che gli anelli o i loro centri si trovino fuori dalla matrice.
Di seguito vengono riportati alcuni esempi di configurazione, da considerare
come possibili scelte e non come valori ottimali in senso assoluto.

**1. Tre anelli senza rumore, completamente interni alla matrice**

Una possibile configurazione per immagini con tre anelli, senza rumore e
con circonferenze interamente contenute nell'immagine è:

.. code-block:: python

   MAX_RINGS = 3
   NOISE_DOTS = 0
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
