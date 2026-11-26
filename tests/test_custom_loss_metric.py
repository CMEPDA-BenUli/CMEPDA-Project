"""Unit test per masked_perm_coord_loss e masked_perm_coord_mae."""

import numpy as np
from keras import ops

from cmepda import config
from cmepda import custom_loss_metric as customloss


def test_masked_perm_coord_loss_respects_min_active_single_ring():
    """Con 1 solo cerchio attivo, non deve scambiarlo con slot inattivi."""
    y_t_list = [0.0] * (config.MAX_RINGS * 3)
    y_t_list[0:3] = [0.2, 0.4, 0.1]

    y_p_list = [0.0] * (config.MAX_RINGS * 3)
    y_p_list[0:3] = [0.9, 0.9, 0.9]
    if config.MAX_RINGS >= 2:
        y_p_list[3:6] = [0.2, 0.4, 0.1]

    y_true = ops.convert_to_tensor([y_t_list], dtype="float32")
    y_pred = ops.convert_to_tensor([y_p_list], dtype="float32")

    loss_val = float(ops.convert_to_numpy(customloss.masked_perm_coord_loss(y_true, y_pred)))
    expected = 1.38 / 3.0
    assert np.isclose(loss_val, expected, atol=1e-5)


def test_masked_perm_coord_loss_permutation_invariance_all_active():
    """Con tutti i config.MAX_RINGS cerchi attivi, una permutazione esatta dà loss nulla."""
    rings = [
        [0.1 + 0.1 * i, 0.2 + 0.05 * i, 0.05 + 0.01 * i]
        for i in range(config.MAX_RINGS)
    ]
    y_t_list = [val for r in rings for val in r]
    rotated = rings[1:] + rings[:1]
    y_p_list = [val for r in rotated for val in r]

    y_true = ops.convert_to_tensor([y_t_list], dtype="float32")
    y_pred = ops.convert_to_tensor([y_p_list], dtype="float32")

    loss_val = float(ops.convert_to_numpy(customloss.masked_perm_coord_loss(y_true, y_pred)))
    assert np.isclose(loss_val, 0.0, atol=1e-6)


def test_masked_perm_coord_mae_respects_min_active_single_ring():
    """Con 1 solo cerchio attivo, ignora lo slot inattivo anche se combacia."""
    y_t_list = [0.0] * (config.MAX_RINGS * 3)
    y_t_list[0:3] = [0.2, 0.4, 0.1]

    y_p_list = [0.0] * (config.MAX_RINGS * 3)
    y_p_list[0:3] = [0.5, 0.7, 0.4]
    if config.MAX_RINGS >= 2:
        y_p_list[3:6] = [0.2, 0.4, 0.1]

    y_true = ops.convert_to_tensor([y_t_list], dtype="float32")
    y_pred = ops.convert_to_tensor([y_p_list], dtype="float32")

    mae_val = float(ops.convert_to_numpy(customloss.masked_perm_coord_mae(y_true, y_pred)))
    expected = (0.9 / 3.0) * float(config.IMG_SIZE)
    assert np.isclose(mae_val, expected, atol=1e-4)


def test_masked_perm_coord_mae_permutation_invariance_all_active():
    """Con tutti i config.MAX_RINGS cerchi attivi, una permutazione esatta dà MAE 0."""
    rings = [
        [0.1 + 0.1 * i, 0.2 + 0.05 * i, 0.05 + 0.01 * i]
        for i in range(config.MAX_RINGS)
    ]
    y_t_list = [val for r in rings for val in r]
    rotated = rings[1:] + rings[:1]
    y_p_list = [val for r in rotated for val in r]

    y_true = ops.convert_to_tensor([y_t_list], dtype="float32")
    y_pred = ops.convert_to_tensor([y_p_list], dtype="float32")

    mae_val = float(ops.convert_to_numpy(customloss.masked_perm_coord_mae(y_true, y_pred)))
    assert np.isclose(mae_val, 0.0, atol=1e-5)


def test_masked_perm_coord_mae_pixel_scaling():
    """Verifica che il fattore di scala converta correttamente l'errore normalizzato in pixel."""
    y_t_list = [0.0] * (config.MAX_RINGS * 3)
    y_t_list[0:3] = [0.5, 0.5, 0.25]

    y_p_list = [0.0] * (config.MAX_RINGS * 3)
    y_p_list[0:3] = [0.5, 0.5, 0.5]

    y_true = ops.convert_to_tensor([y_t_list], dtype="float32")
    y_pred = ops.convert_to_tensor([y_p_list], dtype="float32")

    mae_val = float(ops.convert_to_numpy(customloss.masked_perm_coord_mae(y_true, y_pred)))
    expected = (0.25 / 3.0) * float(config.IMG_SIZE)
    assert np.isclose(mae_val, expected, atol=1e-4)


def test_losses_with_monkeypatched_max_rings(monkeypatch):
    """Verifica loss e MAE cambiando dinamicamente config.MAX_RINGS."""
    for n_rings in (2, 4):
        monkeypatch.setattr(config, "MAX_RINGS", n_rings)

        rings = [
            [0.1 * (i + 1), 0.2, 0.05 * (i + 1)]
            for i in range(n_rings)
        ]
        y_true = ops.convert_to_tensor([[v for r in rings for v in r]], dtype="float32")
        rotated = rings[1:] + rings[:1]
        y_pred = ops.convert_to_tensor([[v for r in rotated for v in r]], dtype="float32")

        loss_val = float(ops.convert_to_numpy(customloss.masked_perm_coord_loss(y_true, y_pred)))
        mae_val = float(ops.convert_to_numpy(customloss.masked_perm_coord_mae(y_true, y_pred)))

        assert np.isclose(loss_val, 0.0, atol=1e-6)
        assert np.isclose(mae_val, 0.0, atol=1e-5)