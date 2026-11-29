# CMEPDA-Project

![CI](https://github.com/CMEPDA-BenUli/CMEPDA-Project/actions/workflows/ci.yml/badge.svg)

Repository per il progetto d'esame del corso di **Computing Methods for Experimental Physics and Data Analysis** (Università di Pisa).

Il package `cmepda` implementa una pipeline *end-to-end* di Deep Learning (Keras 3 / TensorFlow) per la simulazione, il riconoscimento del numero di anelli e la ricostruzione geometrica $(x_c, y_c, r)$ di anelli circolari sovrapposti su immagini $64 \times 64$ con rumore.

## Avvio rapido

```bash
git clone [https://github.com/CMEPDA-BenUli/CMEPDA-Project.git](https://github.com/CMEPDA-BenUli/CMEPDA-Project.git)
cd CMEPDA-Project
pip install -e ".[dev,docs]"
```

Esecuzione della pipeline:
```bash
python -m cmepda.genera_dati   # Generazione dataset (train, val, test)
python -m cmepda.train         # Addestramento del modello
python -m cmepda.evaluate      # Valutazione sul test set e grafici
python -m cmepda.predict --images path/to/images.npy   # Inferenza su nuove immagini
```
```bash
python -m cmepda.predict --images path/to/images.npy --output-json pred.json --output-plot pred.png  # Alcuni flag opzionali
```


Test e documentazione:
```bash
pytest                                       # Esecuzione unit test
sphinx-build -b html docs docs/_build/html   # Compilazione documentazione
```

## Autori
* Alessia Benesperi
* Ettore Ulivieri
