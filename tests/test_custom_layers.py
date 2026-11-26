"""Unit test per il layer custom AddCoords2D."""

import keras
import numpy as np
import pytest
import tensorflow as tf

from cmepda.custom_layers import AddCoords2D


def test_add_coords_2d_shape_and_dtypes():
    """Verifica shape di output e conservazione del dtype."""
    layer = AddCoords2D()
    x = tf.zeros((4, 16, 20, 1), dtype=tf.float32)

    out = layer(x)

    assert out.shape == (4, 16, 20, 3)
    assert out.dtype == tf.float32


def test_add_coords_2d_coordinate_values():
    """Verifica che i canali aggiunti contengano griglie X e Y in [0.0, 1.0]."""
    layer = AddCoords2D()
    height, width = 5, 4
    x = np.ones((2, height, width, 1), dtype=np.float32) * 42.0

    out = layer(x).numpy()

    # Il primo canale deve restare invariato
    np.testing.assert_allclose(out[..., 0], 42.0)

    # Canale X (p enultimo): varia lungo la larghezza (asse 2) da 0.0 a 1.0
    expected_x_row = np.linspace(0.0, 1.0, width, dtype=np.float32)
    expected_x = np.broadcast_to(expected_x_row, (2, height, width))
    np.testing.assert_allclose(out[..., -2], expected_x, atol=1e-6)

    # Canale Y (ultimo): varia lungo l'altezza (asse 1) da 0.0 a 1.0
    expected_y_col = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    expected_y = np.broadcast_to(expected_y_col, (2, height, width))
    np.testing.assert_allclose(out[..., -1], expected_y, atol=1e-6)


@pytest.mark.parametrize("dtype", [tf.float32, tf.float16])
def test_add_coords_2d_output_is_float32(dtype):
    """Verifica che l'output del layer sia sempre in tf.float32."""
    layer = AddCoords2D()
    x = tf.ones((2, 8, 8, 2), dtype=dtype)

    out = layer(x)

    assert out.dtype == tf.float32
    assert out.shape == (2, 8, 8, 4)


def test_add_coords_2d_compute_output_shape():
    """Verifica compute_output_shape sia con shape nota che con dimensioni None."""
    layer = AddCoords2D()

    assert layer.compute_output_shape((None, 32, 32, 1)) == (None, 32, 32, 3)
    assert layer.compute_output_shape((8, 12, 16, 3)) == (8, 12, 16, 5)
    assert layer.compute_output_shape((None, 10, 10, None)) == (None, 10, 10, None)


def test_add_coords_2d_get_config_and_save_load(tmp_path):
    """Verifica get_config e il salvataggio/ricaricamento con custom_objects."""
    config = AddCoords2D().get_config()
    assert isinstance(config, dict)

    inputs = keras.Input(shape=(8, 8, 1))
    outputs = AddCoords2D()(inputs)
    model = keras.Model(inputs, outputs)

    sample_input = np.random.rand(2, 8, 8, 1).astype(np.float32)
    expected_output = model(sample_input, training=False).numpy()

    model_path = tmp_path / "test_coord_model.keras"
    model.save(model_path)

    loaded_model = keras.models.load_model(
        model_path,
        custom_objects={"AddCoords2D": AddCoords2D},
    )
    loaded_output = loaded_model(sample_input, training=False).numpy()

    np.testing.assert_allclose(loaded_output, expected_output, atol=1e-6)