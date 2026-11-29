"""Script di addestramento per il modello RingModel_PermMultiHead.

Carica gli split pre-generati ``train.npz`` e ``val.npz`` da ``config.DATASET_DIR``,
costruisce le pipeline ``tf.data.Dataset``, addestra la rete con callback di
early stopping, learning rate scheduling e checkpointing, e salva su disco il
modello finale e lo storico delle metriche.
"""

import json
import os
import contextlib
import time
import keras
from keras.callbacks import EarlyStopping, LambdaCallback, ModelCheckpoint, ReduceLROnPlateau
import numpy as np
import tensorflow as tf

from cmepda import config, model


def load_train_val_datasets(
    dataset_dir: str = config.DATASET_DIR,
    batch_size: int = config.BATCH_SIZE,
) -> tuple[tf.data.Dataset, tf.data.Dataset]:
    """Carica ``train.npz`` e ``val.npz`` da disco e costruisce i ``tf.data.Dataset``.

    Gli array vengono letti da disco in memoria di sistema (RAM) tramite ``np.load``
    e la pipeline ``tf.data`` viene definita su ``/CPU:0`` con ``batch`` e
    ``prefetch(tf.data.AUTOTUNE)``, così i mini-batch vengono preparati su CPU e
    trasferiti alla GPU man mano durante l'addestramento.

    Args:
        dataset_dir (str): Cartella contenente gli archivi ``train.npz`` e ``val.npz``.
        batch_size (int): Dimensione del mini-batch per training e validation.

    Returns:
        train_ds (tf.data.Dataset): Dataset di training mescolato, raggruppato in batch
            e con prefetch asincrono.
        val_ds (tf.data.Dataset): Dataset di validation raggruppato in batch e con
            prefetch asincrono.

    Raises:
        FileNotFoundError: Se ``train.npz`` o ``val.npz`` non esistono in ``dataset_dir``.
    """
    train_path = os.path.join(dataset_dir, "train.npz")
    val_path = os.path.join(dataset_dir, "val.npz")

    if not os.path.exists(train_path) or not os.path.exists(val_path):
        raise FileNotFoundError(
            f"File dataset mancanti in '{dataset_dir}/'. Esegui prima genera_dati.py."
        )

    with np.load(train_path) as data_train:
        x_train = data_train["x_train"]
        y_count_train = data_train["y_count_train"]
        y_coords_train_norm = data_train["y_coords_train_norm"]

    with np.load(val_path) as data_val:
        x_val = data_val["x_val"]
        y_count_val = data_val["y_count_val"]
        y_coords_val_norm = data_val["y_coords_val_norm"]

    with tf.device("/CPU:0"):
        val_ds = (
            tf.data.Dataset.from_tensor_slices(
                (x_val, {"count": y_count_val, "coords": y_coords_val_norm})
            )
            .batch(batch_size)
            .prefetch(tf.data.AUTOTUNE)
        )

        train_ds = (
            tf.data.Dataset.from_tensor_slices(
                (x_train, {"count": y_count_train, "coords": y_coords_train_norm})
            )
            .shuffle(50_000, seed=config.SEED)
            .batch(batch_size)
            .prefetch(tf.data.AUTOTUNE)
        )

    return train_ds, val_ds


def build_callbacks(best_model_path: str) -> list[keras.callbacks.Callback]:
    """Configura i callback Keras per il monitoraggio dell'addestramento.
       Il monitor è impostato sulla parte di regressione, visto che count 
       ha, in media, una buona accuratezza e per avere una massima precisione spaziale. 

    Args:
        best_model_path (str): Percorso file ``.keras`` in cui salvare il checkpoint
            con la migliore ``val_coords_loss``.

    Returns:
        callbacks (list[keras.callbacks.Callback]): Lista dei callback configurati.
    """
    early_stop = EarlyStopping(
        monitor=config.MONITOR,
        mode="min",
        patience=config.EARLYSTOPP_PATIENCE,
        restore_best_weights=True,
        verbose=1,
    )

    reduce_lr = ReduceLROnPlateau(
        monitor=config.MONITOR,
        mode="min",
        factor=0.5,
        patience=config.REDUCE_LR_PATIENCE,
        min_lr=1e-6,
        verbose=1,
    )

    checkpoint = ModelCheckpoint(
        filepath=best_model_path,
        monitor=config.MONITOR,
        mode="min",
        save_best_only=True,
        verbose=1,
    )

    cooldown = LambdaCallback(on_epoch_end=lambda epoch, logs: time.sleep(3))

    return [early_stop, reduce_lr, checkpoint, cooldown]


def save_training_artifacts(
    trained_model: keras.Model,
    history: keras.callbacks.History,
    output_dir: str = config.OUTPUT_DIR,
    ) -> None:
    """Salva su disco il modello addestrato, la history delle metriche in formato JSON 
       e model summary .

    Args:
        trained_model (keras.Model): Modello Keras al termine del training (con i
            migliori pesi ripristinati da ``EarlyStopping``).
        history (keras.callbacks.History): Oggetto restituito da ``model.fit()``.
        output_dir (str): Directory di destinazione per modello e file JSON.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    summary_path = os.path.join(output_dir, "model_summary_M.txt")
    try:
        with open(summary_path, "w", encoding="utf-8") as f, contextlib.redirect_stdout(f):
            trained_model.summary()
        print(f"Summary salvato in: {summary_path}")
    except OSError as exc:
        print(f"Avviso: impossibile salvare il summary in {summary_path}: {exc}")

    model_path = os.path.join(output_dir, "ring_model_M.keras")
    trained_model.save(model_path)
    print(f"Modello salvato: {model_path} ({os.path.getsize(model_path) / 1e6:.2f} MB)")

    clean_history = {
        k: [float(v) for v in vals] for k, vals in history.history.items()
    }
    history_path = os.path.join(output_dir, "history_M.json")
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(clean_history, f, indent=4)

    print(f"Salvata history con {len(clean_history['loss'])} epoche in {history_path}")


def train(output_dir: str = config.OUTPUT_DIR) -> None:
    """Esegue l'intera pipeline di addestramento e salvataggio degli artefatti.

    Args:
        output_dir (str): Cartella in cui salvare checkpoint, modello finale e history.
    """
    keras.utils.set_random_seed(config.SEED)
    os.makedirs(output_dir, exist_ok=True)

    train_ds, val_ds = load_train_val_datasets(
        dataset_dir=config.DATASET_DIR,
        batch_size=config.BATCH_SIZE,
    )

    ring_model = model.build_ring_model()
    best_model_path = os.path.join(output_dir, "ring_model_M_best.keras")
    callbacks = build_callbacks(best_model_path)

    history = ring_model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=config.EPOCHS,
        callbacks=callbacks,
    )

    save_training_artifacts(ring_model, history, output_dir)


if __name__ == "__main__":
    train()
