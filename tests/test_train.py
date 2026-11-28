"""Unit test per la pipeline di addestramento in cmepda.train."""

import json
import keras
import numpy as np
import pytest
import tensorflow as tf

from cmepda import config, model, train


@pytest.fixture
def mini_dataset_dir(tmp_path):
    """Crea una directory temporanea con mini-archivi train.npz e val.npz."""
    ds_dir = tmp_path / "mini_dataset"
    ds_dir.mkdir()

    rng = np.random.default_rng(config.SEED)
    for split, n_samples in [("train", 12), ("val", 6)]:
        x = rng.integers(
            0, 2, size=(n_samples, config.IMG_SIZE, config.IMG_SIZE, 1)
        ).astype(np.float32)
        y_count = np.eye(config.MAX_RINGS, dtype=np.float32)[
            rng.integers(0, config.MAX_RINGS, size=n_samples)
        ]
        y_coords_norm = np.zeros((n_samples, config.MAX_RINGS * 3), dtype=np.float32)
        y_coords_norm[:, 0:3] = [0.3, 0.4, 0.15]

        np.savez(
            ds_dir / f"{split}.npz",
            **{
                f"x_{split}": x,
                f"y_count_{split}": y_count,
                f"y_coords_{split}_norm": y_coords_norm,
            },
        )

    return str(ds_dir)


def test_load_train_val_datasets_shapes_and_structure(mini_dataset_dir):
    """Verifica il caricamento dei .npz e la struttura dei batch tf.data.Dataset."""
    batch_size = 4
    train_ds, val_ds = train.load_train_val_datasets(
        dataset_dir=mini_dataset_dir,
        batch_size=batch_size,
    )

    assert isinstance(train_ds, tf.data.Dataset)
    assert isinstance(val_ds, tf.data.Dataset)

    for x_batch, y_batch in train_ds.take(1):
        assert x_batch.shape == (batch_size, config.IMG_SIZE, config.IMG_SIZE, 1)
        assert x_batch.dtype == tf.float32
        assert set(y_batch.keys()) == {"count", "coords"}
        assert y_batch["count"].shape == (batch_size, config.MAX_RINGS)
        assert y_batch["coords"].shape == (batch_size, config.MAX_RINGS * 3)

    for x_val_batch, y_val_batch in val_ds.take(1):
        assert x_val_batch.shape == (batch_size, config.IMG_SIZE, config.IMG_SIZE, 1)
        assert set(y_val_batch.keys()) == {"count", "coords"}


def test_load_train_val_datasets_missing_files_raises(tmp_path):
    """Verifica che venga sollevato FileNotFoundError se mancano train.npz o val.npz."""
    with pytest.raises(FileNotFoundError, match="File dataset mancanti"):
        train.load_train_val_datasets(dataset_dir=str(tmp_path / "inesistente"))


def test_build_callbacks_types_and_config(tmp_path):
    """Verifica che build_callbacks restituisca i 4 callback attesi con i parametri corretti."""
    best_path = str(tmp_path / "best_model.keras")
    callbacks = train.build_callbacks(best_path)

    assert len(callbacks) == 4
    assert isinstance(callbacks[0], keras.callbacks.EarlyStopping)
    assert isinstance(callbacks[1], keras.callbacks.ReduceLROnPlateau)
    assert isinstance(callbacks[2], keras.callbacks.ModelCheckpoint)
    assert isinstance(callbacks[3], keras.callbacks.LambdaCallback)

    assert callbacks[0].monitor == "val_coords_loss"
    assert callbacks[0].restore_best_weights is True
    assert callbacks[2].filepath == best_path
    assert callbacks[2].save_best_only is True


def test_save_training_artifacts_creates_model_and_json(tmp_path):
    """Verifica il salvataggio del modello .keras e la serializzazione pulita del JSON."""
    out_dir = str(tmp_path / "risultati_test")
    ring_model = model.build_ring_model()

    dummy_history = keras.callbacks.History()
    dummy_history.history = {
        "loss": [np.float32(1.5), np.float32(1.2)],
        "val_loss": [np.float32(1.6), np.float32(1.3)],
        "coords_loss": [np.float32(0.8), np.float32(0.6)],
        "val_coords_loss": [np.float32(0.9), np.float32(0.7)],
    }

    train.save_training_artifacts(ring_model, dummy_history, out_dir)

    model_file = tmp_path / "risultati_test" / "ring_model_M.keras"
    history_file = tmp_path / "risultati_test" / "history_M.json"

    assert model_file.exists()
    assert model_file.stat().st_size > 0
    assert history_file.exists()

    with open(history_file, encoding="utf-8") as f:
        loaded_hist = json.load(f)

    assert set(loaded_hist.keys()) == {"loss", "val_loss", "coords_loss", "val_coords_loss"}
    assert all(isinstance(val, float) for val in loaded_hist["loss"])
    assert np.allclose(loaded_hist["loss"], [1.5, 1.2])


def test_train_end_to_end_pipeline(tmp_path, mini_dataset_dir, monkeypatch):
    """Test di integrazione rapido dell'intera funzione train() su 2 epoche."""
    out_dir = str(tmp_path / "risultati_e2e")
    monkeypatch.setattr(config, "DATASET_DIR", mini_dataset_dir)
    monkeypatch.setattr(config, "EPOCHS", 2)
    monkeypatch.setattr(config, "BATCH_SIZE", 4)
    # Rimuove la pausa di 3s tra le epoche per velocizzare la suite di test
    monkeypatch.setattr(train.time, "sleep", lambda _: None)

    train.train(output_dir=out_dir)

    assert (tmp_path / "risultati_e2e" / "ring_model_M_best.keras").exists()
    assert (tmp_path / "risultati_e2e" / "ring_model_M.keras").exists()
    assert (tmp_path / "risultati_e2e" / "history_M.json").exists()
