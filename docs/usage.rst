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

3. **Valutazione sul test set e visualizzazione grafica**:

   .. code-block:: bash

      python -m cmepda.evaluate

   Calcola MSE, accuratezza sul conteggio e MAE in pixel (invariante alle permutazioni) sul test set e salva i grafici delle curve di
   apprendimento e dei risultati ricostruiti in ``risultati_M/immagini_M/``.

Esecuzione dei test
-------------------

Per verificare il corretto funzionamento dei moduli tramite la suite di unit test con ``pytest``:

.. code-block:: bash

   pytest
