from pathlib import Path

import keras
import numpy as np
import pytest
from keras import layers

from cmepda import custom_layers, custom_loss_metric, fine_tuning


def _make_ft_test_model(img_size: int = 16, max_rings: int = 3) -> keras.Model:
    """Crea un modello compatto di test con layer custom e loss mascherata."""
    inputs = keras.Input(shape=(img_size, img_size, 1), name="immagine_input")
    x = custom_layers.AddCoords2D(name="add_coords_2d")(inputs)
    h = layers.Conv2D(
        4, (3, 3), padding="same", activation="relu", name="conv_ft"
    )(x)
    h = layers.Flatten(name="flatten_ft")(h)
    shared = layers.Dense(8, activation="relu", name="shared_ft")(h)

    out_count = layers.Dense(
        max_rings, activation="softmax", name="count"
    )(shared)
    out_coords = layers.Dense(
        max_rings * 3, activation=None, name="coords"
    )(shared)

    model = keras.Model(
        inputs=inputs,
        outputs={"count": out_count, "coords": out_coords},
        name="FTTestModel",
    )

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss={
            "count": keras.losses.CategoricalCrossentropy(),
            "coords": custom_loss_metric.masked_perm_coord_loss,
        },
        metrics={
            "count": "accuracy",
            "coords": custom_loss_metric.masked_perm_coord_mae,
        },
    )

    return model


def test_load_model_for_fine_tuning_missing_raises(tmp_path: Path) -> None:
    """Verifica che venga sollevato FileNotFoundError se il modello non esiste."""
    with pytest.raises(FileNotFoundError):
        fine_tuning.load_model_for_fine_tuning(str(tmp_path / "manca.keras"))


def test_load_model_for_fine_tuning_success(tmp_path: Path) -> None:
    """Verifica che il modello salvato venga caricato correttamente."""
    model_path = tmp_path / "base.keras"
    _make_ft_test_model().save(model_path)

    loaded = fine_tuning.load_model_for_fine_tuning(str(model_path))

    assert isinstance(loaded, keras.Model)
    assert set(loaded.output_names) == {"count", "coords"}


def test_set_trainable_layers() -> None:
    """Verifica il congelamento selettivo e la riattivazione dei layer."""
    model = _make_ft_test_model()

    fine_tuning.set_trainable_layers(
        model,
        trainable_prefixes=["shared_ft", "coords"],
        freeze_all_first=True,
    )

    for layer in model.layers:
        if layer.name.startswith(("shared_ft", "coords")):
            assert layer.trainable is True
        elif layer.name != "immagine_input":
            assert layer.trainable is False

    fine_tuning.set_trainable_layers(
        model,
        trainable_prefixes=None,
        freeze_all_first=False,
    )

    for layer in model.layers:
        assert layer.trainable is True


def test_compile_for_fine_tuning_and_validation() -> None:
    """Verifica la compilazione e il controllo dei parametri non validi."""
    model = _make_ft_test_model(img_size=16, max_rings=3)

    compiled = fine_tuning.compile_for_fine_tuning(
        model,
        learning_rate=5e-5,
        coord_loss_weight=2.0,
        count_loss_weight=1.0,
    )

    assert compiled is model
    assert isinstance(compiled.optimizer, keras.optimizers.Adam)

    learning_rate = float(
        keras.ops.convert_to_numpy(compiled.optimizer.learning_rate)
    )
    assert learning_rate == pytest.approx(5e-5)

    with pytest.raises(ValueError):
        fine_tuning.compile_for_fine_tuning(model, learning_rate=0.0)

    with pytest.raises(ValueError):
        fine_tuning.compile_for_fine_tuning(model, coord_loss_weight=-1.0)

    with pytest.raises(ValueError):
        fine_tuning.compile_for_fine_tuning(model, count_loss_weight=-1.0)


def test_build_fine_tuning_datasets_and_callbacks(tmp_path: Path) -> None:
    """Verifica la creazione dei dataset e delle callback di fine-tuning."""
    x_tr = np.zeros((4, 16, 16, 1), dtype=np.float32)
    yc_tr = np.eye(3, dtype=np.float32)[[0, 1, 2, 0]]
    yp_tr = np.zeros((4, 9), dtype=np.float32)

    x_va = np.ones((2, 16, 16, 1), dtype=np.float32)
    yc_va = np.eye(3, dtype=np.float32)[[0, 1]]
    yp_va = np.zeros((2, 9), dtype=np.float32)

    train_ds, val_ds = fine_tuning.build_fine_tuning_datasets(
        x_tr,
        yc_tr,
        yp_tr,
        x_va,
        yc_va,
        yp_va,
        batch_size=2,
        shuffle_buffer=4,
    )

    tr_batch_x, tr_batch_y = next(iter(train_ds))

    assert tr_batch_x.shape == (2, 16, 16, 1)
    assert set(tr_batch_y.keys()) == {"count", "coords"}

    val_batch_x, val_batch_y = next(iter(val_ds))

    assert val_batch_x.shape == (2, 16, 16, 1)
    assert set(val_batch_y.keys()) == {"count", "coords"}

    ckpt_path = tmp_path / "ckpt" / "best.keras"

    cbs = fine_tuning.build_fine_tuning_callbacks(
        checkpoint_path=str(ckpt_path),
        monitor="val_coords_masked_perm_coord_mae",
        patience=3,
    )

    assert len(cbs) == 3
    assert isinstance(cbs[0], keras.callbacks.ModelCheckpoint)
    assert isinstance(cbs[1], keras.callbacks.EarlyStopping)
    assert isinstance(cbs[2], keras.callbacks.ReduceLROnPlateau)
    assert ckpt_path.parent.exists()


def test_run_fine_tuning_and_cli_main(tmp_path: Path) -> None:
    """Verifica il flusso end-to-end della CLI e il salvataggio dei modelli."""
    base_model_path = tmp_path / "base_model.keras"
    _make_ft_test_model(img_size=16, max_rings=3).save(base_model_path)

    train_npz = tmp_path / "train.npz"
    val_npz = tmp_path / "val.npz"

    x_tr = np.zeros((4, 16, 16, 1), dtype=np.float32)
    yc_tr = np.eye(3, dtype=np.float32)[[0, 1, 2, 0]]
    yp_tr = np.zeros((4, 9), dtype=np.float32)

    train_keys = fine_tuning.config.FINE_TUNING_NPZ_KEYS["train"]

    np.savez(
        train_npz,
        **{
            train_keys["images"]: x_tr,
            train_keys["count"]: yc_tr,
            train_keys["coords"]: yp_tr,
        },
    )

    x_va = np.ones((2, 16, 16, 1), dtype=np.float32)
    yc_va = np.eye(3, dtype=np.float32)[[0, 1]]
    yp_va = np.zeros((2, 9), dtype=np.float32)

    val_keys = fine_tuning.config.FINE_TUNING_NPZ_KEYS["val"]
    
    np.savez(
        val_npz,
        **{
            val_keys["images"]: x_va,
            val_keys["count"]: yc_va,
            val_keys["coords"]: yp_va,
        },
    )

    ckpt_path = tmp_path / "best_ft.keras"
    out_path = tmp_path / "final_ft.keras"

    model, history = fine_tuning.main(
        [
            "--model-path",
            str(base_model_path),
            "--train-data",
            str(train_npz),
            "--val-data",
            str(val_npz),
            "--checkpoint-path",
            str(ckpt_path),
            "--output-model-path",
            str(out_path),
            "--trainable-prefixes",
            "shared_ft",
            "coords",
            "--freeze-all-first",
            "--batch-size",
            "2",
            "--epochs",
            "1",
        ]
    )

    assert isinstance(model, keras.Model)
    assert len(history.history["loss"]) == 1
    assert ckpt_path.exists()
    assert out_path.exists()