Risultati Sperimentali e Verifiche
==================================

Questa sezione raccoglie i test di verifica effettuati sui modelli pre-addestrati tramite il modulo di inferenza ``cmepda.predict``
e gli esperimenti di *domain adaptation* condotti con il modulo ``cmepda.fine_tuning``.

Inferenza sui modelli pre-addestrati (``predict.py``)
-----------------------------------------------------

Tre modelli pre-addestrati sono stati valutati su campioni indipendenti generati con ``genera_dati`` (``OUT_RING = 1``, ``OUT_CENTER = 1``,
seed dedicati non visti in fase di addestramento). Per ciascun modello sono state misurate:

- **Accuratezza sul conteggio**: percentuale di eventi in cui il numero predetto di anelli coincide con quello reale.
- **MAE centro e raggio**: errore assoluto medio in pixel tra anelli predetti e reali (calcolato sugli eventi con conteggio esatto tramite abbinamento ottimo).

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
