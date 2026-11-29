Guida all'uso
=============

Installazione
-------------

Clona il repository e installa il pacchetto ``cmepda`` insieme alle dipendenze:

.. code-block:: bash

   git clone https://github.com/CMEPDA-BenUli/CMEPDA-Project.git
   cd CMEPDA-Project
   pip install -e ".[dev,docs]"

Esecuzione della pipeline
-------------------------

Il flusso di lavoro è suddiviso in tre moduli principali da eseguire in sequenza:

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

   Esegue la predizione di conteggio e coordinate degli anelli su nuovi array ``.npy`` o ``.npz`` e salva facoltativamente risultati in JSON e grafici riepilogativi.


Esecuzione dei test
-------------------

Per verificare il corretto funzionamento dei moduli tramite la suite di unit test con ``pytest``:

.. code-block:: bash

   pytest
