from pathlib import Path

import keras
from keras import layers
import numpy as np
import pytest
import json
from typing import Any

from cmepda import custom_layers, predict, config


def _make_tiny_model(img_size: int = 16, max_rings: int = 3) -> keras.Model:
    """Crea un piccolo modello funzionale di test con AddCoords2D e teste count/coords."""
    inputs = keras.Input(shape=(img_size, img_size, 1))
    x = custom_layers.AddCoords2D()(inputs)
    h = layers.Flatten()(x)
    out_count = layers.Dense(max_rings, activation="softmax", name="count")(h)
    out_coords = layers.Dense(max_rings * 3, activation=None, name="coords")(h)
    return keras.Model(inputs=inputs, outputs={"count": out_count, "coords": out_coords})



def test_load_prediction_model_missing_raises(tmp_path: Path) -> None:
    """Verifica che load_prediction_model sollevi FileNotFoundError se il file manca."""
    with pytest.raises(FileNotFoundError):
        predict.load_prediction_model(str(tmp_path / "mancante.keras"))



def test_load_prediction_model_success(tmp_path: Path) -> None:
    """Verifica che load_prediction_model carichi correttamente il modello con le sue uscite."""
    model_path = tmp_path / "ok.keras"
    _make_tiny_model().save(model_path)
    loaded = predict.load_prediction_model(str(model_path))
    assert isinstance(loaded, keras.Model)
    assert set(loaded.output_names) == {"count", "coords"}



@pytest.mark.parametrize(
    "raw_shape,expected_shape",
    [
        ((16, 16), (1, 16, 16, 1)),
        ((16, 16, 1), (1, 16, 16, 1)),
        ((3, 16, 16), (3, 16, 16, 1)),
        ((3, 16, 16, 1), (3, 16, 16, 1)),
    ],
)
def test_prepare_input_images_valid(
    raw_shape: tuple[int, ...], expected_shape: tuple[int, ...]
    ) -> None:
    """Verifica che prepare_input_images converta i formati validi in (N, H, W, 1) float32."""
    arr = np.ones(raw_shape, dtype=np.float64)
    out = predict.prepare_input_images(arr, img_size=16)
    assert out.shape == expected_shape
    assert out.dtype == np.float32



@pytest.mark.parametrize("bad_shape", [(16,), (2, 16, 16, 3), (2, 8, 8, 1)])
def test_prepare_input_images_invalid_shape_raises(bad_shape: tuple[int, ...]) -> None:
    """Verifica che prepare_input_images sollevi ValueError per shape o canali non validi."""
    with pytest.raises(ValueError):
        predict.prepare_input_images(np.zeros(bad_shape, dtype=np.float32), img_size=16)



def test_prepare_input_images_invalid_img_size_raises() -> None:
    """Verifica che prepare_input_images sollevi ValueError se img_size non è positivo."""
    with pytest.raises(ValueError):
        predict.prepare_input_images(np.zeros((8, 8), dtype=np.float32), img_size=0)



def test_format_predictions_dict_and_tuple() -> None:
    """Verifica che format_predictions converta correttamente dict e tuple in coordinate in pixel e active_rings_px."""
    raw = {
        "count": np.array([[0.1, 0.8, 0.1], [0.9, 0.05, 0.05]], dtype=np.float32),
        "coords": np.array(
            [
                [0.5, 0.5, 0.25, 0.25, 0.25, 0.125, 0.75, 0.75, 0.2],
                [0.5, 0.5, 0.5, 0.1, 0.1, 0.1, 0.2, 0.2, 0.2],
            ],
            dtype=np.float32,
        ),
    }
    formatted = predict.format_predictions(raw, max_rings=3, img_size=16)
    assert len(formatted) == 2
    assert formatted[0]["pred_count"] == 2
    assert len(formatted[0]["active_rings_px"]) == 2
    assert formatted[0]["active_rings_px"][0] == pytest.approx([8.0, 8.0, 4.0])
    assert formatted[1]["pred_count"] == 1
    assert len(formatted[1]["active_rings_px"]) == 1
    assert predict.format_predictions((raw["count"], raw["coords"]), max_rings=3, img_size=16) == formatted



def test_format_predictions_invalid_raises() -> None:
    """Verifica che format_predictions sollevi ValueError per chiavi mancanti o shape incoerenti."""
    with pytest.raises(ValueError):
        predict.format_predictions({"wrong": np.zeros((1, 3))}, max_rings=3, img_size=16)
    with pytest.raises(ValueError):
        predict.format_predictions(
            {"count": np.zeros((2, 2), dtype=np.float32), "coords": np.zeros((2, 9), dtype=np.float32)},
            max_rings=3,
            img_size=16,
        )



def test_predict_rings_single_and_batch(tmp_path: Path) -> None:
    """Verifica predict_rings end-to-end su singola immagine e su batch."""
    model_path = tmp_path / "ring_test.keras"
    _make_tiny_model(img_size=16, max_rings=3).save(model_path)

    res_single = predict.predict_rings(
        images=np.zeros((16, 16), dtype=np.float32),
        model_path=str(model_path),
        batch_size=2,
        img_size=16,
        max_rings=3,
    )
    res_batch = predict.predict_rings(
        images=np.zeros((3, 16, 16, 1), dtype=np.float32),
        model_path=str(model_path),
        batch_size=2,
        img_size=16,
        max_rings=3,
    )
    assert len(res_single) == 1
    assert len(res_batch) == 3


def test_save_predictions_json(tmp_path: Path) -> None:
    """Verifica che save_predictions_json salvi correttamente il JSON creando le cartelle necessarie."""
    out_path = tmp_path / "out" / "preds.json"
    sample = [
        {
            "pred_count": 1,
            "count_probs": [0.9, 0.05, 0.05],
            "all_rings_px": [[10.0, 12.0, 5.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            "active_rings_px": [[10.0, 12.0, 5.0]],
        }
    ]
    saved = predict.save_predictions_json(sample, str(out_path))
    assert out_path.exists()
    assert json.loads(out_path.read_text(encoding="utf-8")) == sample
    assert saved == str(out_path)



def test_save_predictions_npz_and_empty_error(tmp_path: Path) -> None:
    """Verifica che save_predictions_npz esporti array e maschera corretti e sollevi ValueError se vuoto."""
    with pytest.raises(ValueError):
        predict.save_predictions_npz([], str(tmp_path / "empty.npz"), max_rings=3)

    out_npz = tmp_path / "out" / "preds.npz"
    sample = [
        {
            "pred_count": 2,
            "count_probs": [0.1, 0.8, 0.1],
            "all_rings_px": [[4.0, 5.0, 2.0], [8.0, 9.0, 4.0], [0.0, 0.0, 0.0]],
            "active_rings_px": [[4.0, 5.0, 2.0], [8.0, 9.0, 4.0]],
        }
    ]
    predict.save_predictions_npz(sample, str(out_npz), max_rings=3)
    with np.load(out_npz) as data:
        assert data["pred_count"].tolist() == [2]
        assert data["active_mask"].tolist() == [[True, True, False]]
        assert data["all_rings_px"][0, 1].tolist() == pytest.approx([8.0, 9.0, 4.0])



def test_plot_ring_predictions_success_and_errors(tmp_path: Path) -> None:
    """Verifica plot_ring_predictions su input validi e controlla i ValueError su lunghezze o max_plots."""
    imgs = np.zeros((2, 16, 16, 1), dtype=np.float32)
    preds = [
        {"pred_count": 1, "active_rings_px": [[8.0, 8.0, 3.0]]},
        {"pred_count": 2, "active_rings_px": [[5.0, 5.0, 2.0], [10.0, 10.0, 4.0]]},
    ]
    out_png = tmp_path / "plots" / "grid.png"
    predict.plot_ring_predictions(imgs, preds, str(out_png), img_size=16, max_plots=4)
    assert out_png.exists()

    with pytest.raises(ValueError):
        predict.plot_ring_predictions(imgs, preds[:1], str(out_png), img_size=16)
    with pytest.raises(ValueError):
        predict.plot_ring_predictions(imgs, preds, str(out_png), img_size=16, max_plots=0)


def test_load_images_from_file_npy_and_npz(tmp_path: Path) -> None:
    """Verifica il caricamento e la normalizzazione di immagini da file .npy e .npz."""
    arr = np.ones((2, 16, 16), dtype=np.float32)
    npy_path = tmp_path / "imgs.npy"
    npz_path = tmp_path / "imgs.npz"
    np.save(npy_path, arr)
    np.savez(npz_path, custom_imgs=arr)

    out_npy = predict.load_images_from_file(str(npy_path), img_size=16)
    out_npz = predict.load_images_from_file(str(npz_path), array_key="custom_imgs", img_size=16)
    assert out_npy.shape == (2, 16, 16, 1)
    assert np.array_equal(out_npy, out_npz)



def test_load_images_from_file_errors(tmp_path: Path) -> None:
    """Verifica che load_images_from_file sollevi FileNotFoundError, ValueError e KeyError nei casi invalidi."""

    with pytest.raises(FileNotFoundError):
        predict.load_images_from_file(str(tmp_path / "assente.npy"), img_size=16)

    bad_ext = tmp_path / "dati.txt"
    bad_ext.write_text("ciao", encoding="utf-8")
    with pytest.raises(ValueError):
        predict.load_images_from_file(str(bad_ext), img_size=16)

    npz_path = tmp_path / "imgs.npz"
    np.savez(npz_path, images=np.zeros((1, 16, 16), dtype=np.float32))
    with pytest.raises(KeyError):
        predict.load_images_from_file(str(npz_path), array_key="mancante", img_size=16)


def test_main_cli_end_to_end(tmp_path: Path) -> None:
    """Verifica l'esecuzione CLI completa di predict.main con salvataggio NPZ, JSON e PNG opzionale.""" 
    model_path = tmp_path / "cli_model.keras"
    _make_tiny_model(img_size=16, max_rings=3).save(model_path)

    imgs_path = tmp_path / "input_batch.npy"
    np.save(imgs_path, np.zeros((2, 16, 16, 1), dtype=np.float32))

    out_npz = tmp_path / "out" / "preds.npz"
    out_json = tmp_path / "out" / "preds.json"
    out_png = tmp_path / "out" / "preds.png"

    preds = predict.main(
        [
            "--images",
            str(imgs_path),
            "--model-path",
            str(model_path),
            "--output-npz",
            str(out_npz),
            "--output-json",
            str(out_json),
            "--output-plot",
            str(out_png),
            "--batch-size",
            "2",
            "--img-size",
            "16",
            "--max-rings",
            "3",
        ]
    )
    assert len(preds) == 2
    assert out_npz.exists()
    assert out_json.exists()
    assert out_png.exists()



def test_parse_args_defaults():
    args = predict.parse_args(["--images", "input.npy"])

    assert args.output_npz == config.OUTPUT_PREDICTION_NPZ_PATH
    assert args.output_json is None
    assert args.output_plot is None

def test_predict_rings_return_timings(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Verifica che return_timings=True restituisca i tempi e che main li stampi."""
    model_path = tmp_path / "timing_model.keras"
    _make_tiny_model(img_size=16, max_rings=3).save(model_path)

    imgs = np.zeros((2, 16, 16, 1), dtype=np.float32)
    preds, timings = predict.predict_rings(
        images=imgs,
        model_path=str(model_path),
        batch_size=2,
        img_size=16,
        max_rings=3,
        return_timings=True,
    )

    assert len(preds) == 2
    assert set(timings.keys()) == {
        "prepare_input",
        "load_model",
        "model_predict",
        "format_predictions",
        "inference_total",
    }
    assert all(val >= 0.0 for val in timings.values())

    imgs_path = tmp_path / "imgs.npy"
    np.save(imgs_path, imgs)
    predict.main(
        [
            "--images",
            str(imgs_path),
            "--model-path",
            str(model_path),
            "--output-npz",
            str(tmp_path / "out.npz"),
            "--img-size",
            "16",
            "--max-rings",
            "3",
        ]
    )
    captured = capsys.readouterr().out
    assert "TEMPI INFERENZA RETE NEURALE" in captured
