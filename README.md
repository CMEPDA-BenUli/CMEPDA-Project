# CMEPDA-Project

![CI](https://github.com/CMEPDA-BenUli/CMEPDA-Project/actions/workflows/ci.yml/badge.svg)

Repository per il progetto d'esame del corso di **Computing Methods for Experimental Physics and Data Analysis** (Università di Pisa).

Il package `cmepda` implementa una pipeline *end-to-end* di Deep Learning (Keras 3 / TensorFlow) per la simulazione, il riconoscimento del numero di anelli e la ricostruzione geometrica $(x_c, y_c, r)$ di anelli circolari sovrapposti su immagini $64 \times 64$ con rumore. Accanto a questo approccio, il progetto include un algoritmo alternativo Histogram, implementato su GPU tramite PyCUDA, che individua le circonferenze attraverso istogrammi radiali e una procedura iterativa di peeling, rimuovendo progressivamente gli hit associati agli anelli già ricostruiti.

Nella cartella `models/` sono messi a disposizione modelli neurali già allenati (`.keras`) insieme ai relativi script di configurazione (con leggere differenze tra loro); per tutti i dettagli e i risultati si rimanda alla documentazione.


## Avvio rapido 

```bash
git clone https://github.com/CMEPDA-BenUli/CMEPDA-Project.git
cd CMEPDA-Project
pip install -e ".[dev,docs]"
# Oppure, su macchine con GPU NVIDIA e toolkit CUDA per eseguire l'algoritmo Histogram:
pip install -e ".[dev,docs,gpu]"
```

Esecuzione della pipeline per la NN dopo aver configurato le variabili di config.py:
```bash

python -m cmepda.genera_dati   # Generazione dataset (train, val, test)
python -m cmepda.train         # Addestramento del modello
python -m cmepda.evaluate      # Valutazione sul test set e grafici
python -m cmepda.fine_tuning   # Fine-tuning del modello su dataset esistente
python -m cmepda.predict --images path/to/images.npy --output-json pred.json --output-plot pred.png   # Inferenza su nuove immagini
```

## Confronto tra algoritmi

Il progetto implementa due approcci per la ricostruzione degli anelli Cherenkov: una rete neurale multi-testa basata su Keras e un algoritmo alternativo Histogram implementato su GPU tramite PyCUDA.

I due metodi vengono confrontati sullo stesso test set utilizzando le medesime metriche di valutazione:
- Accuratezza sul conteggio degli anelli.
- MAE delle coordinate dei centri e dei raggi.
- MAE geometrico complessivo.
- Tempi di elaborazione.

Esecuzione dell'algoritmo Histogram:

```bash
python -m cmepda.histogram_parallel_gpu
```

Per salvare le predizioni generate:

```bash
python -m cmepda.histogram_parallel_gpu --save-predictions --save-plot
```


Test e documentazione:
```bash
pytest                                       # Esecuzione unit test
sphinx-build -b html docs docs/_build/html   # Compilazione documentazione
```
I risultati sperimentali delle verifiche di inferenza (`predict.py`) e degli esperimenti di domain adaptation (`fine_tuning.py`) sono raccolti nella documentazione Sphinx in `docs/results.rst`.

## Autori
* Alessia Benesperi
* Ettore Ulivieri
