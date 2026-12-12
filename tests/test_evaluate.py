"""Unit test per la pipeline di valutazione e visualizzazione in cmepda.evaluate."""

import json
import os
import matplotlib

# Usa backend non interattivo per evitare apertura finestre durante pytest
matplotlib.use("Agg")
from pathlib import Path
import numpy as np
import pytest

from cmepda import config, evaluate, model


@pytest.fixture
def evaluation_workspace(tmp_path):
    """Prepara una workspace temporanea con test.npz, history_M.json e modello salvato."""
    ds_dir = tmp_path / "dataset"
    ds_dir.mkdir()
    out_dir = tmp_path / "risultati_M"
    out_dir.mkdir()

    # 1. Crea test.npz con 30 eventi (necessari per la griglia 6x5 di plot_test_predictions)
    n_test = 30
    rng = np.random.default_rng(config.SEED)
    x_test = rng.integers(
        0, 2, size=(n_test, config.IMG_SIZE, config.IMG_SIZE, 1)
    ).astype(np.float32)
    y_count_test = np.eye(config.MAX_RINGS, dtype=np.float32)[
        rng.integers(0, config.MAX_RINGS, size=n_test)
    ]
    y_coords_test_norm = np.zeros((n_test, config.MAX_RINGS * 3), dtype=np.float32)
    y_coords_test_norm[:, 0:3] = [0.5, 0.5, 0.2]

    np.savez(
        ds_dir / "test.npz",
        x_test=x_test,
        y_count_test=y_count_test,
        y_coords_test_norm=y_coords_test_norm,
    )

    # 2. Crea history_M.json fittizia
    history_data = {
        "loss": [1.0, 0.5],
        "val_loss": [1.1, 0.6],
        "coords_loss": [0.4, 0.2],
        "val_coords_loss": [0.45, 0.25],
        "coords_masked_perm_coord_mae": [5.0, 2.5],
        "val_coords_masked_perm_coord_mae": [5.2, 2.7],
        "count_accuracy": [0.6, 0.85],
        "val_count_accuracy": [0.58, 0.82],
    }
    history_path = out_dir / "history_M.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history_data, f)

    # 3. Salva un modello compilato con i componenti custom
    ring_model = model.build_ring_model()
    model_path = out_dir / "ring_model_M_best.keras"
    ring_model.save(model_path)

    return {
        "ds_dir": str(ds_dir),
        "out_dir": str(out_dir),
        "history_path": str(history_path),
        "model_path": str(model_path),
    }


def test_evaluate_end_to_end_pipeline(
    evaluation_workspace,
    monkeypatch,
    tmp_path: Path,
):
    """Verifica la pipeline completa e la separazione delle directory di output."""
    monkeypatch.setattr(config, "BATCH_SIZE", 8)

    evaluation_dir = tmp_path / "evaluation_dir"

    evaluate.evaluate(
        training_output_dir=evaluation_workspace["out_dir"],
        evaluation_output_dir=str(evaluation_dir),
        model_dir=evaluation_workspace["out_dir"],
        model_filename="ring_model_M_best.keras",
        dataset_dir=evaluation_workspace["ds_dir"],
    )

    images_dir = evaluation_dir / "immagini_M"

    # Verifica che entrambe le immagini siano state generate.
    assert (images_dir / "training_history_M.png").exists()
    assert (images_dir / "test_predictions_M.png").exists()

    # Verifica che lo storico originale sia rimasto nella directory training.
    assert Path(evaluation_workspace["history_path"]).exists()

    # Verifica che le immagini non siano state salvate nella directory training.
    assert not (
        Path(evaluation_workspace["out_dir"]) / "immagini_M"
    ).exists()


def test_load_test_data_missing_file_raises(tmp_path):
    """Verifica che manchi test.npz sollevi FileNotFoundError."""
    with pytest.raises(FileNotFoundError, match="non trovato"):
        evaluate.load_test_data(dataset_dir=str(tmp_path))


def test_load_trained_model_with_custom_objects(evaluation_workspace):
    """Verifica il caricamento del modello salvato con AddCoords2D e loss custom."""
    loaded = evaluate.load_trained_model(evaluation_workspace["model_path"])
    x_dummy = np.zeros((2, config.IMG_SIZE, config.IMG_SIZE, 1), dtype=np.float32)

    preds = loaded(x_dummy, training=False)
    assert set(preds.keys()) == {"count", "coords"}
    assert preds["count"].shape == (2, config.MAX_RINGS)
    assert preds["coords"].shape == (2, config.MAX_RINGS * 3)


def test_load_trained_model_missing_file_raises(tmp_path):
    """Verifica che un percorso modello inesistente sollevi FileNotFoundError."""
    with pytest.raises(FileNotFoundError, match="Modello non trovato"):
        evaluate.load_trained_model(str(tmp_path / "non_esiste.keras"))


def test_compute_test_metrics_exact_and_permuted_match():
    """Verifica calcolo accuratezza e MAE invariante alle permutazioni sugli anelli attivi."""
    true_counts = np.array([2, 1])
    pred_counts = np.array([2, 2])

    y_test_rings = np.zeros((2, config.MAX_RINGS, 3), dtype=np.float32)
    y_test_rings[0, 0] = [10.0, 15.0, 8.0]
    y_test_rings[0, 1] = [40.0, 45.0, 12.0]
    y_test_rings[1, 0] = [20.0, 25.0, 10.0]

    preds_rings = np.zeros((2, config.MAX_RINGS, 3), dtype=np.float32)
    preds_rings[0, 0] = [40.0, 45.0, 12.0]  # scambiato con slot 1
    preds_rings[0, 1] = [10.0, 15.0, 8.0]   # scambiato con slot 0
    preds_rings[1, 0] = [22.0, 29.0, 11.0]  # diff = [2.0, 4.0, 1.0]
    preds_rings[1, 1] = [50.0, 50.0, 20.0]  # slot extra ignorato perché true_counts[1] == 1

    metrics = evaluate.compute_test_metrics(
        true_counts=true_counts,
        pred_counts=pred_counts,
        y_test_rings=y_test_rings,
        preds_rings=preds_rings,
    )

    assert np.isclose(metrics["acc_conteggio"], 50.0)
    assert np.isclose(metrics["mae_centri"], 1.0)
    assert np.isclose(metrics["mae_raggi"], 1.0 / 3.0)
    assert np.isclose(metrics["mae_totale"], 7.0 / 9.0)


def test_plot_functions_generate_png_files(tmp_path, evaluation_workspace):
    """Verifica che i grafici della history e delle predizioni vengano salvati su disco."""
    img_dir = tmp_path / "immagini_test"
    img_dir.mkdir()

    evaluate.plot_training_history(evaluation_workspace["history_path"], str(img_dir))
    assert (img_dir / "training_history_M.png").exists()

    x_test, y_count_test, y_coords_test = evaluate.load_test_data(
        dataset_dir=evaluation_workspace["ds_dir"],
        img_size=config.IMG_SIZE,
    )
    true_counts = np.argmax(y_count_test, axis=1) + 1
    y_test_rings = y_coords_test.reshape(-1, config.MAX_RINGS, 3)

    evaluate.plot_test_predictions(
        x_test=x_test,
        true_counts=true_counts,
        pred_counts=true_counts,
        y_test_rings=y_test_rings,
        preds_rings=y_test_rings,
        images_dir=str(img_dir),
    )
    assert (img_dir / "test_predictions_M.png").exists()



def test_plot_training_history_missing_file_raises(tmp_path):
    """Verifica che un history_M.json inesistente sollevi FileNotFoundError."""
    with pytest.raises(FileNotFoundError, match="File history non trovato"):
        evaluate.plot_training_history(
            str(tmp_path / "missing_history.json"),
            str(tmp_path),
        )


def test_evaluate_raises_on_max_rings_mismatch(
    evaluation_workspace,
    monkeypatch,
    tmp_path: Path,
):
    """Verifica che evaluate() sollevi ValueError se MAX_RINGS non coincide con il modello."""

    # Simula un modello con output incompatibile rispetto alla configurazione.
    monkeypatch.setattr(config, "MAX_RINGS", config.MAX_RINGS + 1)

    evaluation_dir = tmp_path / "evaluation_dir"

    with pytest.raises(ValueError, match="Modello e configurazione incompatibili"):
        evaluate.evaluate(
            training_output_dir=evaluation_workspace["out_dir"],
            evaluation_output_dir=str(evaluation_dir),
            model_dir=evaluation_workspace["out_dir"],
            model_filename="ring_model_M_best.keras",
            dataset_dir=evaluation_workspace["ds_dir"],
        )



def test_evaluate_without_history(
    evaluation_workspace,
    tmp_path: Path,
    capsys,
):
    """Verifica che evaluate() funzioni anche senza lo storico del training."""

    training_dir = tmp_path / "training_without_history"
    evaluation_dir = tmp_path / "evaluation_dir"

    evaluate.evaluate(
        training_output_dir=str(training_dir),
        evaluation_output_dir=str(evaluation_dir),
        model_dir=evaluation_workspace["out_dir"],
        model_filename="ring_model_M_best.keras",
        dataset_dir=evaluation_workspace["ds_dir"],
    )

    captured = capsys.readouterr()

    # Verifica che venga segnalata l'assenza dello storico.
    assert "Storico del training non trovato" in captured.out

    images_dir = evaluation_dir / "immagini_M"

    # Le predizioni devono essere comunque generate.
    assert (images_dir / "test_predictions_M.png").exists()

    # Il grafico dello storico non deve essere generato.
    assert not (images_dir / "training_history_M.png").exists()