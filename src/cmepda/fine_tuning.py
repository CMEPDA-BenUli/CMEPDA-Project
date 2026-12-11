"""Modulo di fine-tuning per il modello RingModel_PermMultiHead.

Consente di caricare un modello ``.keras`` già addestrato, selezionare quali
layer congelare o sbloccare per il fine-tuning e configurare compilazione,
dataset, callback ed esecuzione dell'addestramento preservando ``AddCoords2D``
e le funzioni custom di loss e metrica invarianti alle permutazioni.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Iterable

import keras
import numpy as np
import tensorflow as tf

from cmepda import config, custom_layers, custom_loss_metric


def load_model_for_fine_tuning(
    model_path: str = config.MODEL_TUNING_PATH,
) -> keras.Model:
    """Carica un modello ``.keras`` esistente includendo gli oggetti custom.

    Args:
        model_path (str): Percorso del file ``.keras`` del modello di partenza.

    Returns:
        model (keras.Model): Modello Keras caricato e pronto per la configurazione
            del fine-tuning.

    Raises:
        FileNotFoundError: Se ``model_path`` non esiste su disco.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Modello di partenza per fine-tuning non trovato in '{model_path}'."
        )

    custom_objects = {
        "AddCoords2D": custom_layers.AddCoords2D,
        "masked_perm_coord_loss": custom_loss_metric.masked_perm_coord_loss,
        "masked_perm_coord_mae": custom_loss_metric.masked_perm_coord_mae,
    }
    return keras.models.load_model(model_path, custom_objects=custom_objects)


def set_trainable_layers(
    target_model: keras.Model,
    trainable_prefixes: Iterable[str] | None = None,
    freeze_all_first: bool = False,
) -> keras.Model:
    """Configura lo stato di addestrabilità (``layer.trainable``) dei layer di un modello.

    Itera su tutti i layer appartenenti a ``target_model`` e aggiorna il flag
    booleano ``trainable`` secondo due modalità operative:

    * Quando ``freeze_all_first=True``, tutti i layer vengono inizialmente
      congelati (``trainable = False``); vengono quindi riattivati
      (``trainable = True``) esclusivamente i layer il cui ``name`` inizia con
      almeno uno dei prefissi specificati in ``trainable_prefixes``. Se
      ``trainable_prefixes`` è ``None``, tutti i layer restano congelati.
    * Quando ``freeze_all_first=False``, se ``trainable_prefixes`` è ``None``
      tutti i layer vengono impostati come addestrabili (``trainable = True``);
      se ``trainable_prefixes`` è fornito, risultano addestrabili unicamente i
      layer il cui ``name`` inizia con uno dei prefissi indicati, mentre gli
      altri vengono impostati a ``False``.

    Nota:
        In Keras, la modifica di ``layer.trainable`` ha effetto in fase di
        compilazione o ri-compilazione del modello; è pertanto consigliabile
        invocare questa funzione prima di :func:`compile_for_fine_tuning`
        qualora si intenda aggiornare i parametri allenabili.

    Args:
        target_model (keras.Model): Istanza di ``keras.Model`` (tipicamente
            funzionale, come ``RingModel_PermMultiHead``) i cui layer devono
            essere configurati.
        trainable_prefixes (Iterable[str] | None): Collezione iterabile di
            stringhe che definiscono i prefissi dei nomi dei layer da abilitare
            all'aggiornamento dei pesi. Se ``None``, non viene applicato alcun
            filtro basato sul prefisso.
        freeze_all_first (bool): Flag che determina se congelare preventivamente
            tutti i layer prima di applicare l'eventuale selezione tramite
            ``trainable_prefixes``.

    Returns:
        target_model (keras.Model): La medesima istanza di ``keras.Model``
            ricevuta in ingresso, con gli attributi ``layer.trainable``
            aggiornati in-place.
    """
    prefixes = tuple(trainable_prefixes) if trainable_prefixes is not None else None

    for layer in target_model.layers:
        if freeze_all_first:
            is_trainable = prefixes is not None and layer.name.startswith(prefixes)
        else:
            is_trainable = True if prefixes is None else layer.name.startswith(prefixes)
        layer.trainable = bool(is_trainable)

    return target_model


def compile_for_fine_tuning(
    target_model: keras.Model,
    learning_rate: float = config.FINE_TUNING_LR,
    coord_loss_weight: float = config.FINE_TUNING_COORD_LOSS_WEIGHT,
    count_loss_weight: float = config.FINE_TUNING_COUNT_LOSS_WEIGHT,
) -> keras.Model:
    """Compila il modello per il fine-tuning con learning rate e pesi sulle teste.

    Configura l'ottimizzatore ``Adam`` con ``learning_rate`` ridotto per non
    distruggere i pesi pre-addestrati, associa ``CategoricalCrossentropy`` a
    ``count`` e ``masked_perm_coord_loss`` a ``coords``, e registra ``accuracy``
    e ``masked_perm_coord_mae`` come metriche.

    Args:
        target_model (keras.Model): Modello ``RingModel_PermMultiHead`` (o compatibile)
            con uscite ``count`` e ``coords``.
        learning_rate (float): Learning rate per l'ottimizzatore ``Adam``.
        coord_loss_weight (float): Peso moltiplicativo per la loss sulle coordinate.
        count_loss_weight (float): Peso moltiplicativo per la loss sul conteggio.

    Returns:
        compiled_model (keras.Model): Lo stesso modello compilato in-place e
            restituito per comodità di concatenazione.

    Raises:
        ValueError: Se ``learning_rate <= 0`` oppure uno dei pesi delle loss è
            negativo.
    """
    if learning_rate <= 0:
        raise ValueError(f"learning_rate deve essere positivo, ricevuto {learning_rate}.")
    if coord_loss_weight < 0 or count_loss_weight < 0:
        raise ValueError(
            "coord_loss_weight e count_loss_weight devono essere non negativi."
        )

    target_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss={
            "count": keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
            "coords": custom_loss_metric.masked_perm_coord_loss,
        },
        loss_weights={
            "count": count_loss_weight,
            "coords": coord_loss_weight,
        },
        metrics={
            "count": ["accuracy"],
            "coords": [custom_loss_metric.masked_perm_coord_mae],
        },
        jit_compile=False,
    )
    return target_model


def build_fine_tuning_datasets(
    x_train: np.ndarray,
    y_count_train: np.ndarray,
    y_coords_train: np.ndarray,
    x_val: np.ndarray,
    y_count_val: np.ndarray,
    y_coords_val: np.ndarray,
    batch_size: int = config.FINE_TUNING_BATCH_SIZE,
    shuffle_buffer: int = config.FINE_TUNING_SHUFFLE_BUFFER,
) -> tuple[tf.data.Dataset, tf.data.Dataset]:
    """Costruisce i ``tf.data.Dataset`` di training e validazione per il fine-tuning.

    Converte ingressi e target in ``tf.float32``, applica ``shuffle`` e
    ``batch`` sul training set, applica ``batch`` sul validation set e abilita
    ``prefetch(tf.data.AUTOTUNE)`` su entrambi.

    Args:
        x_train (np.ndarray): Immagini di training di forma ``(N, H, W, 1)``.
        y_count_train (np.ndarray): Target one-hot sul conteggio per il training.
        y_coords_train (np.ndarray): Coordinate normalizzate target per il training.
        x_val (np.ndarray): Immagini di validazione di forma ``(M, H, W, 1)``.
        y_count_val (np.ndarray): Target one-hot sul conteggio per la validazione.
        y_coords_val (np.ndarray): Coordinate normalizzate target per la validazione.
        batch_size (int): Dimensione del batch per training e validazione.
        shuffle_buffer (int): Dimensione massima del buffer per mescolare il
            training set.

    Returns:
        datasets (tuple[tf.data.Dataset, tf.data.Dataset]): Coppia
            ``(train_ds, val_ds)`` pronta per essere passata a ``model.fit()``.

    Raises:
        ValueError: Se ``batch_size <= 0`` oppure i tensori di training o di
            validazione non hanno lo stesso numero di campioni.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size deve essere positivo, ricevuto {batch_size}.")
    if not (len(x_train) == len(y_count_train) == len(y_coords_train)):
        raise ValueError("I tensori di training hanno un numero di campioni diverso.")
    if not (len(x_val) == len(y_count_val) == len(y_coords_val)):
        raise ValueError("I tensori di validazione hanno un numero di campioni diverso.")

    train_ds = (
        tf.data.Dataset.from_tensor_slices(
            (
                tf.cast(x_train, tf.float32),
                {
                    "count": tf.cast(y_count_train, tf.float32),
                    "coords": tf.cast(y_coords_train, tf.float32),
                },
            )
        )
        .shuffle(buffer_size=min(max(len(x_train), 1), shuffle_buffer))
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )

    val_ds = (
        tf.data.Dataset.from_tensor_slices(
            (
                tf.cast(x_val, tf.float32),
                {
                    "count": tf.cast(y_count_val, tf.float32),
                    "coords": tf.cast(y_coords_val, tf.float32),
                },
            )
        )
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )

    return train_ds, val_ds


def build_fine_tuning_callbacks(
    checkpoint_path: str = config.FINE_TUNING_CHECKPOINT_PATH,
    monitor: str = config.FINE_TUNING_MONITOR,
    mode: str = config.FINE_TUNING_MODE,
    patience: int = config.FINE_TUNING_PATIENCE,
    min_lr: float = config.FINE_TUNING_MIN_LR,
) -> list[keras.callbacks.Callback]:
    """Configura le callback standard per il fine-tuning del modello.

    Crea la directory genitore di ``checkpoint_path`` se non esiste e restituisce
    ``ModelCheckpoint`` (``save_best_only=True``), ``EarlyStopping``
    (``restore_best_weights=True``) e ``ReduceLROnPlateau``.

    Args:
        checkpoint_path (str): Percorso del file ``.keras`` in cui salvare il
            checkpoint migliore secondo ``monitor``.
        monitor (str): Nome della metrica di validazione da monitorare, ad esempio
            ``"val_coords_masked_perm_coord_mae"`` oppure ``"val_loss"``.
        mode (str): Direzione di miglioramento per ``monitor`` (``"min"`` o ``"max"``).
        patience (int): Numero di epoche senza miglioramenti prima di arrestare
            l'addestramento con ``EarlyStopping``.
        min_lr (float): Limite inferiore del learning rate per ``ReduceLROnPlateau``.

    Returns:
        callbacks (list[keras.callbacks.Callback]): Lista ordinata delle callback
            pronte per ``model.fit()``.

    Raises:
        ValueError: Se ``patience < 1`` oppure ``min_lr <= 0``.
    """
    if patience < 1:
        raise ValueError(f"patience deve essere >= 1, ricevuto {patience}.")
    if min_lr <= 0:
        raise ValueError(f"min_lr deve essere positivo, ricevuto {min_lr}.")

    parent = os.path.dirname(checkpoint_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    return [
        keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            monitor=monitor,
            mode=mode,
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor=monitor,
            mode=mode,
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor=monitor,
            mode=mode,
            factor=0.5,
            patience=max(1, patience // 2),
            min_lr=min_lr,
            verbose=1,
        ),
    ]


def _load_fine_tuning_arrays(
    train_data_path: str = config.FINE_TUNING_TRAIN_DATA_PATH,
    val_data_path: str = config.FINE_TUNING_VAL_DATA_PATH,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Carica e valida i tensori di training e validazione da file ``.npz``.

    I nomi delle chiavi da leggere sono definiti in
    ``config.FINE_TUNING_NPZ_KEYS``, consentendo di utilizzare dataset
    con convenzioni di denominazione differenti.

    Args:
        train_data_path (str): Percorso dell'archivio ``.npz`` di training.
        val_data_path (str): Percorso dell'archivio ``.npz`` di validazione.

    Returns:
        arrays (tuple[np.ndarray, ...]): Tupla contenente
            ``(x_train, y_count_train, y_coords_train, x_val, y_count_val, y_coords_val)``.

    Raises:
        FileNotFoundError: Se uno dei due file ``.npz`` non esiste su disco.
        KeyError: Se mancano chiavi attese nell'archivio ``.npz``.
    """
    if not os.path.exists(train_data_path):
        raise FileNotFoundError(
            f"Dataset di training per fine-tuning non trovato in '{train_data_path}'."
        )
    if not os.path.exists(val_data_path):
        raise FileNotFoundError(
            f"Dataset di validazione per fine-tuning non trovato in '{val_data_path}'."
        )

    train_keys = config.FINE_TUNING_NPZ_KEYS["train"]
    val_keys = config.FINE_TUNING_NPZ_KEYS["val"]
    required_fields = ("images", "count", "coords")

    with np.load(train_data_path, allow_pickle=False) as tr_arch:
        for field in required_fields:
            key = train_keys[field]
            if key not in tr_arch:
                raise KeyError(
                    f"Chiave '{key}' mancante in '{train_data_path}'. "
                    f"Chiavi disponibili: {list(tr_arch.keys())}."
                )

        x_train = tr_arch[train_keys["images"]]
        y_count_train = tr_arch[train_keys["count"]]
        y_coords_train = tr_arch[train_keys["coords"]]

    with np.load(val_data_path, allow_pickle=False) as va_arch:
        for field in required_fields:
            key = val_keys[field]
            if key not in va_arch:
                raise KeyError(
                    f"Chiave '{key}' mancante in '{val_data_path}'. "
                    f"Chiavi disponibili: {list(va_arch.keys())}."
                )

        x_val = va_arch[val_keys["images"]]
        y_count_val = va_arch[val_keys["count"]]
        y_coords_val = va_arch[val_keys["coords"]]

    return x_train, y_count_train, y_coords_train, x_val, y_count_val, y_coords_val

def run_fine_tuning(
    x_train: np.ndarray,
    y_count_train: np.ndarray,
    y_coords_train: np.ndarray,
    x_val: np.ndarray,
    y_count_val: np.ndarray,
    y_coords_val: np.ndarray,
    model_path: str = config.MODEL_TUNING_PATH,
    checkpoint_path: str = config.FINE_TUNING_CHECKPOINT_PATH,
    output_model_path: str | None = config.FINE_TUNING_OUTPUT_MODEL_PATH,
    trainable_prefixes: Iterable[str] | None = None,
    freeze_all_first: bool = False,
    learning_rate: float = config.FINE_TUNING_LR,
    coord_loss_weight: float = config.FINE_TUNING_COORD_LOSS_WEIGHT,
    count_loss_weight: float = config.FINE_TUNING_COUNT_LOSS_WEIGHT,
    batch_size: int = config.FINE_TUNING_BATCH_SIZE,
    epochs: int = config.FINE_TUNING_EPOCHS,
    patience: int = config.FINE_TUNING_PATIENCE,
    min_lr: float = config.FINE_TUNING_MIN_LR,
    monitor: str = config.FINE_TUNING_MONITOR,
    mode: str = config.FINE_TUNING_MODE,
    shuffle_buffer: int = config.FINE_TUNING_SHUFFLE_BUFFER,
    verbose: int = 1,
) -> tuple[keras.Model, keras.callbacks.History]:
    """Esegue l'intero flusso di fine-tuning su un modello esistente e salva il risultato.

    Carica il modello da ``model_path``, aggiorna i layer allenabili tramite
    :func:`set_trainable_layers`, compila con :func:`compile_for_fine_tuning`,
    costruisce i dataset con :func:`build_fine_tuning_datasets`, avvia
    ``model.fit()`` con le callback di :func:`build_fine_tuning_callbacks` e
    salva il modello finale se richiesto.

    Args:
        x_train (np.ndarray): Immagini di training.
        y_count_train (np.ndarray): Target one-hot sul conteggio per il training.
        y_coords_train (np.ndarray): Coordinate target per il training.
        x_val (np.ndarray): Immagini di validazione.
        y_count_val (np.ndarray): Target one-hot sul conteggio per la validazione.
        y_coords_val (np.ndarray): Coordinate target per la validazione.
        model_path (str): Percorso del file ``.keras`` del modello pre-addestrato.
        checkpoint_path (str): Percorso del file ``.keras`` per il miglior checkpoint.
        output_model_path (str | None): Percorso opzionale in cui salvare il modello
            finale al termine di ``fit()``.
        trainable_prefixes (Iterable[str] | None): Prefissi dei layer da abilitare.
        freeze_all_first (bool): Se ``True``, congela tutti i layer prima di
            riattivare quelli corrispondenti a ``trainable_prefixes``.
        learning_rate (float): Learning rate per l'ottimizzatore ``Adam``.
        coord_loss_weight (float): Peso della loss sulle coordinate.
        count_loss_weight (float): Peso della loss sul conteggio.
        batch_size (int): Dimensione del batch per training e validazione.
        epochs (int): Numero massimo di epoche di fine-tuning.
        patience (int): Pazienza per ``EarlyStopping``.
        min_lr (float): Learning rate minimo per ``ReduceLROnPlateau``.
        monitor (str): Metrica di validazione monitorata dalle callback.
        mode (str): Direzione di miglioramento per ``monitor`` (``"min"`` o ``"max"``).
        shuffle_buffer (int): Dimensione del buffer per lo shuffle del training set.
        verbose (int): Livello di verbosità di ``model.fit()``.

    Returns:
        result (tuple[keras.Model, keras.callbacks.History]): Coppia contenente il
            modello addestrato e l'oggetto ``History`` restituito da ``fit()``.

    Raises:
        ValueError: Se ``epochs < 1``.
    """
    if epochs < 1:
        raise ValueError(f"epochs deve essere >= 1, ricevuto {epochs}.")

    model = load_model_for_fine_tuning(model_path=model_path)
    set_trainable_layers(
        target_model=model,
        trainable_prefixes=trainable_prefixes,
        freeze_all_first=freeze_all_first,
    )
    compile_for_fine_tuning(
        target_model=model,
        learning_rate=learning_rate,
        coord_loss_weight=coord_loss_weight,
        count_loss_weight=count_loss_weight,
    )

    train_ds, val_ds = build_fine_tuning_datasets(
        x_train=x_train,
        y_count_train=y_count_train,
        y_coords_train=y_coords_train,
        x_val=x_val,
        y_count_val=y_count_val,
        y_coords_val=y_coords_val,
        batch_size=batch_size,
        shuffle_buffer=shuffle_buffer,
    )
    callbacks = build_fine_tuning_callbacks(
        checkpoint_path=checkpoint_path,
        monitor=monitor,
        mode=mode,
        patience=patience,
        min_lr=min_lr,
    )

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=verbose,
        shuffle=False,
    )

    if output_model_path:
        out_parent = os.path.dirname(output_model_path)
        if out_parent:
            os.makedirs(out_parent, exist_ok=True)
        model.save(output_model_path)

    return model, history


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Analizza gli argomenti da riga di comando per l'esecuzione di ``fine_tuning.py``.

    Args:
        argv (list[str] | None): Lista opzionale di argomenti CLI; se ``None`` usa
            ``sys.argv[1:]``.

    Returns:
        args (argparse.Namespace): Namespace contenente i parametri configurati.
    """
    parser = argparse.ArgumentParser(
        description="Fine-tuning di un modello RingModel_PermMultiHead su dataset .npz."
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=config.MODEL_TUNING_PATH,
        help="Percorso del file .keras del modello di partenza.",
    )
    parser.add_argument(
        "--train-data",
        type=str,
        default=config.FINE_TUNING_TRAIN_DATA_PATH,
        help="Percorso del file .npz di training (chiavi definite in FINE_TUNING_NPZ_KEYS).",
    )
    parser.add_argument(
        "--val-data",
        type=str,
        default=config.FINE_TUNING_VAL_DATA_PATH,
        help="Percorso del file .npz di validazione (chiavi definite in FINE_TUNING_NPZ_KEYS).",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=str,
        default=config.FINE_TUNING_CHECKPOINT_PATH,
        help="Percorso del file .keras in cui salvare il miglior checkpoint.",
    )
    parser.add_argument(
        "--output-model-path",
        type=str,
        default=config.FINE_TUNING_OUTPUT_MODEL_PATH,
        help="Percorso opzionale del file .keras finale salvato a fine addestramento.",
    )
    parser.add_argument(
        "--trainable-prefixes",
        type=str,
        nargs="*",
        default=None,
        help="Lista opzionale di prefissi dei layer da abilitare al training.",
    )
    parser.add_argument(
        "--freeze-all-first",
        action="store_true",
        help="Congela tutti i layer prima di riabilitare quelli in --trainable-prefixes.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=config.FINE_TUNING_LR,
        help="Learning rate per l'ottimizzatore Adam.",
    )
    parser.add_argument(
        "--coord-loss-weight",
        type=float,
        default=config.FINE_TUNING_COORD_LOSS_WEIGHT,
        help="Peso della loss sulle coordinate.",
    )
    parser.add_argument(
        "--count-loss-weight",
        type=float,
        default=config.FINE_TUNING_COUNT_LOSS_WEIGHT,
        help="Peso della loss sul conteggio.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=config.FINE_TUNING_BATCH_SIZE,
        help="Dimensione del batch.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=config.FINE_TUNING_EPOCHS,
        help="Numero di epoche di fine-tuning.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=config.FINE_TUNING_PATIENCE,
        help="Numero di epoche senza miglioramenti prima dell'EarlyStopping.",
    )
    parser.add_argument(
        "--min-lr",
        type=float,
        default=config.FINE_TUNING_MIN_LR,
        help="Learning rate minimo per ReduceLROnPlateau.",
    )
    parser.add_argument(
        "--monitor",
        type=str,
        default=config.FINE_TUNING_MONITOR,
        help="Metrica di validazione monitorata dalle callback.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default=config.FINE_TUNING_MODE,
        choices=("min", "max"),
        help="Direzione di miglioramento della metrica monitorata ('min' o 'max').",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> tuple[keras.Model, keras.callbacks.History]:
    """Esegue la pipeline di fine-tuning da riga di comando.

    Args:
        argv (list[str] | None): Argomenti CLI opzionali passati ai test o a
            :func:`main`; se ``None``, usa ``sys.argv[1:]``.

    Returns:
        result (tuple[keras.Model, keras.callbacks.History]): Modello ottimizzato e
            cronologia delle metriche (``History``).
    """
    args = parse_args(argv)
    x_train, y_count_train, y_coords_train, x_val, y_count_val, y_coords_val = (
        _load_fine_tuning_arrays(
            train_data_path=args.train_data,
            val_data_path=args.val_data,
        )
    )
    return run_fine_tuning(
        model_path=args.model_path,
        x_train=x_train,
        y_count_train=y_count_train,
        y_coords_train=y_coords_train,
        x_val=x_val,
        y_count_val=y_count_val,
        y_coords_val=y_coords_val,
        checkpoint_path=args.checkpoint_path,
        output_model_path=args.output_model_path,
        trainable_prefixes=args.trainable_prefixes,
        freeze_all_first=args.freeze_all_first,
        learning_rate=args.learning_rate,
        coord_loss_weight=args.coord_loss_weight,
        count_loss_weight=args.count_loss_weight,
        batch_size=args.batch_size,
        epochs=args.epochs,
        patience=args.patience,
        min_lr=args.min_lr,
        monitor=args.monitor,
        mode=args.mode,
        verbose=0,
    )


if __name__ == "__main__":
    main(sys.argv[1:])