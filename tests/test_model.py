"""Unit test per l'architettura multi-testa in cmepda.model."""

import keras
import numpy as np
import pytest

from cmepda import config, custom_layers, custom_loss_metric
from cmepda.model import build_ring_model


def test_build_ring_model_default_shapes():
    """Verifica le forme di input e output con i valori predefiniti da config."""
    model = build_ring_model()
    batch_size = 4
    x = np.random.rand(batch_size, config.IMG_SIZE, config.IMG_SIZE, 1).astype(np.float32)

    assert isinstance(model.get_layer("add_coords_2d"), custom_layers.AddCoords2D)

    preds = model(x, training=False)

    assert set(preds.keys()) == {"count", "coords"}
    assert preds["count"].shape == (batch_size, config.MAX_RINGS)
    assert preds["coords"].shape == (batch_size, config.MAX_RINGS * 3)


def test_build_ring_model_custom_max_rings():
    """Verifica che il numero di neuroni delle due teste segua max_rings."""
    max_rings = 4
    img_size = 64
    model = build_ring_model(img_size=img_size, max_rings=max_rings)
    x = np.zeros((2, img_size, img_size, 1), dtype=np.float32)

    preds = model(x, training=False)

    assert preds["count"].shape == (2, max_rings)
    assert preds["coords"].shape == (2, max_rings * 3)


@pytest.mark.parametrize("invalid_max_rings", [0, -1, config.MAX_SUPPORTED_RINGS + 1])
def test_build_ring_model_invalid_max_rings_raises(invalid_max_rings):
    """Verifica che valori di max_rings fuori dall'intervallo valido sollevino ValueError."""
    with pytest.raises(ValueError, match="max_rings"):
        build_ring_model(max_rings=invalid_max_rings)


def test_coords_head_has_linear_activation_and_unbounded_range():
    """Verifica che la testa 'coords' abbia attivazione lineare e possa emettere valori fuori [0, 1]."""
    model = build_ring_model(img_size=64, max_rings=3)
    coords_layer = model.get_layer("coords")

    assert coords_layer.activation is keras.activations.linear

    # Forza pesi nulli e bias=5.0 per verificare l'assenza di saturazione in [0, 1]
    units = coords_layer.units
    in_features = coords_layer.input.shape[-1]
    weights = np.zeros((in_features, units), dtype=np.float32)
    bias = np.full((units,), 5.0, dtype=np.float32)
    coords_layer.set_weights([weights, bias])

    x = np.zeros((2, 64, 64, 1), dtype=np.float32)
    preds = model(x, training=False)
    coords_np = keras.ops.convert_to_numpy(preds["coords"])

    assert np.allclose(coords_np, 5.0)


def test_count_head_outputs_valid_probability_distribution():
    """Verifica che l'uscita 'count' sia una distribuzione valida (valori >= 0, somma ~ 1)."""
    model = build_ring_model(img_size=64, max_rings=3)
    x = np.random.rand(5, 64, 64, 1).astype(np.float32)

    preds = model(x, training=False)
    count_np = keras.ops.convert_to_numpy(preds["count"])

    assert np.all(count_np >= 0.0)
    assert np.allclose(np.sum(count_np, axis=-1), np.ones(5), atol=1e-5)


def test_model_train_on_batch_updates_weights_with_custom_losses(monkeypatch):
    """Verifica che train_on_batch calcoli loss finite e aggiorni effettivamente i pesi."""
    max_rings = 3
    img_size = 64
    batch_size = 4
    monkeypatch.setattr(config, "MAX_RINGS", max_rings)
    monkeypatch.setattr(config, "IMG_SIZE", img_size)

    model = build_ring_model(img_size=img_size, max_rings=max_rings)

    x = np.random.rand(batch_size, img_size, img_size, 1).astype(np.float32)
    y_count = np.eye(max_rings, dtype=np.float32)[[0, 1, 2, 0]]
    y_coords = np.zeros((batch_size, max_rings * 3), dtype=np.float32)
    y_coords[:, 0:3] = [0.25, 0.5, 0.15]

    weights_before = [w.copy() for w in model.get_layer("coords").get_weights()]
    metrics = model.train_on_batch(x, {"count": y_count, "coords": y_coords})
    weights_after = model.get_layer("coords").get_weights()

    assert len(metrics) >= 1
    assert all(np.isfinite(float(val)) for val in metrics)
    assert not np.allclose(weights_before[0], weights_after[0])


def test_save_and_load_model_with_custom_objects(tmp_path):
    """Verifica il salvataggio e ricaricamento del modello con i componenti custom."""
    model = build_ring_model(img_size=64, max_rings=3)
    x = np.random.rand(2, 64, 64, 1).astype(np.float32)
    before_preds = model(x, training=False)
    before_coords = keras.ops.convert_to_numpy(before_preds["coords"])
    before_count = keras.ops.convert_to_numpy(before_preds["count"])

    model_path = tmp_path / "ring_model_test.keras"
    model.save(model_path)

    loaded = keras.models.load_model(
        model_path,
        custom_objects={
            "AddCoords2D": custom_layers.AddCoords2D,
            "masked_perm_coord_loss": custom_loss_metric.masked_perm_coord_loss,
            "masked_perm_coord_mae": custom_loss_metric.masked_perm_coord_mae,
        },
    )
    after_preds = loaded(x, training=False)
    after_coords = keras.ops.convert_to_numpy(after_preds["coords"])
    after_count = keras.ops.convert_to_numpy(after_preds["count"])

    assert np.allclose(before_coords, after_coords, atol=1e-5)
    assert np.allclose(before_count, after_count, atol=1e-5)
