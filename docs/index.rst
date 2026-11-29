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

Per affrontare il problema *end-to-end* su dati simulati, il package ``cmepda`` implementa una pipeline completa di **Deep Learning** (in Keras 3 / TensorFlow) articolata in tre fasi:

1. **Simulazione delle immagini**: generazione di immagini binarie :math:`64 \times 64` contenenti da :math:`1` a :math:`N_{\max}` anelli con parametri geometrici controllati.
2. **Addestramento della rete neurale**: utilizzo del layer custom ``AddCoords2D`` (CoordConv) per fornire a una rete convoluzionale multi-testa le coordinate normalizzate dei pixel, addestrata tramite funzione di costo mascherata e metriche invarianti alle permutazioni dei possibili ordini degli anelli all'interno dell'immagine.
3. **Valutazione delle predizioni**: stima simultanea del numero di anelli (classificazione) e dei parametri geometrici :math:`(x_c, y_c, r)` (regressione) sul test set, con calcolo dell'errore quadratico medio (MSE), dell'errore assoluto medio (MAE) e dell'accuratezza, oltre alla visualizzazione grafica delle curve di apprendimento e dei risultati ricostruiti.
4. **Fine-tuning selettivo**: adattamento di un modello ``.keras`` già addestrato tramite controllo dello stato allenabile dei layer, compilazione con learning rate e pesi dedicati e salvataggio del miglior checkpoint e del modello aggiornato.
5. **Inferenza su nuovi dati**: esecuzione diretta delle predizioni di conteggio e geometria :math:`(x_c, y_c, r)` su nuovi array di immagini con esportazione facoltativa in formato JSON e grafici.

.. toctree::
   :maxdepth: 2
   :caption: Indice dei contenuti:

   usage
   api
