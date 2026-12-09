"""
Suite di unit test per ``cmepda.histogram_parallel_gpu``.

I test intercettano le dipendenze PyCUDA a livello di ``sys.modules`` così da
poter essere eseguiti interamente su CPU (anche in ambienti CI privi di GPU
NVIDIA o di PyCUDA installato), verificando:
- la generazione della griglia dei centri (``build_center_grid``);
- l'estrazione vettoriale degli hit e degli offset (``prepare_histogram_batch_data``);
- la compilazione e i sorgenti CUDA (``compile_histogram_gpu_kernels``, ``HistogramCudaKernels``);
- l'allocazione e la deallocazione sicura dei buffer GPU (``_allocate_device_buffer``,
  ``process_histogram_batch_gpu``), inclusi i casi limite e le eccezioni;
- l'orchestrazione multi-batch e l'ordinamento per raggio crescente (``run_histogram``);
- il caricamento del test set (``load_test_data``), il calcolo delle metriche
  invariante alle permutazioni (``compute_test_metrics``) e la pipeline ``main()``.
"""

from __future__ import annotations

import importlib
import sys
from unittest.mock import MagicMock, patch

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest


@pytest.fixture
def hist_mod():
    """Importa ``cmepda.histogram_parallel_gpu`` mockando PyCUDA per ambienti senza GPU."""
    fake_pycuda = MagicMock()
    fake_autoinit = MagicMock()
    fake_driver = MagicMock()
    fake_compiler = MagicMock()

    def _fake_mem_alloc(size: int) -> MagicMock:
        buf = MagicMock()
        buf.size = size
        return buf

    fake_driver.mem_alloc.side_effect = _fake_mem_alloc
    fake_pycuda.autoinit = fake_autoinit
    fake_pycuda.driver = fake_driver
    fake_pycuda.compiler = fake_compiler

    modules_patch = {
        "pycuda": fake_pycuda,
        "pycuda.autoinit": fake_autoinit,
        "pycuda.driver": fake_driver,
        "pycuda.compiler": fake_compiler,
    }

    with patch.dict(sys.modules, modules_patch):
        sys.modules.pop("cmepda.histogram_parallel_gpu", None)
        module = importlib.import_module("cmepda.histogram_parallel_gpu")
        yield module
        sys.modules.pop("cmepda.histogram_parallel_gpu", None)


# ==============================================================================
# 1. TEST SU build_center_grid
# ==============================================================================


def test_build_center_grid_inside_image(hist_mod):
    """Verifica forma, tipo e limiti della griglia quando out_center=False."""
    centers = hist_mod.build_center_grid(
        img_size=10,
        r_max=4.0,
        out_center=False,
        grid_step=2.0,
    )

    assert centers.dtype == np.float32
    assert centers.ndim == 2
    assert centers.shape == (25, 2)
    assert np.isclose(centers.min(), 0.0)
    assert np.isclose(centers.max(), 8.0)


def test_build_center_grid_with_external_margin(hist_mod):
    """Verifica l'estensione del margine r_max quando out_center=True."""
    centers = hist_mod.build_center_grid(
        img_size=10,
        r_max=4.0,
        out_center=True,
        grid_step=2.0,
    )

    assert centers.dtype == np.float32
    assert centers.shape == (81, 2)
    assert np.isclose(centers.min(), -4.0)
    assert np.isclose(centers.max(), 12.0)


# ==============================================================================
# 2. TEST SU prepare_histogram_batch_data
# ==============================================================================


def test_prepare_histogram_batch_data_coordinates_and_offsets(hist_mod):
    """Verifica ordine (x, y) degli hit e calcolo degli offset cumulativi su batch misto."""
    images = np.zeros((3, 8, 8), dtype=np.float32)

    images[0, 2, 1] = 1.0
    images[0, 4, 5] = 0.8  # > 0.5 -> attivo
    images[0, 0, 0] = 0.5  # == 0.5 -> non attivo
    # Immagine 1: 0 hit
    images[2, 6, 7] = 1.0

    hits, hit_offsets = hist_mod.prepare_histogram_batch_data(images)

    assert hits.dtype == np.float32
    assert hit_offsets.dtype == np.int32
    np.testing.assert_array_equal(hit_offsets, np.array([0, 2, 2, 3], dtype=np.int32))
    np.testing.assert_allclose(
        hits,
        np.array([1.0, 2.0, 5.0, 4.0, 7.0, 6.0], dtype=np.float32),
    )


def test_prepare_histogram_batch_data_all_empty_images(hist_mod):
    """Un batch senza alcun pixel attivo deve restituire hits vuoto e offset tutti zero."""
    images = np.zeros((4, 16, 16), dtype=np.float32)
    hits, hit_offsets = hist_mod.prepare_histogram_batch_data(images)

    assert hits.size == 0
    assert hits.dtype == np.float32
    np.testing.assert_array_equal(hit_offsets, np.zeros(5, dtype=np.int32))


def test_prepare_histogram_batch_data_invalid_ndim(hist_mod):
    """Solleva ValueError se l'input non è un tensore 3D (B, H, W)."""
    with pytest.raises(ValueError, match="forma"):
        hist_mod.prepare_histogram_batch_data(np.zeros((16, 16), dtype=np.float32))

    with pytest.raises(ValueError, match="forma"):
        hist_mod.prepare_histogram_batch_data(np.zeros((2, 16, 16, 1), dtype=np.float32))


# ==============================================================================
# 3. TEST SU KERNEL CUDA E ALLOCAZIONE BUFFER
# ==============================================================================


def test_cuda_kernels_source_and_compilation(hist_mod):
    """Verifica che il sorgente CUDA contenga i 4 kernel e che il dizionario sia completo."""
    source = hist_mod.HistogramCudaKernels.SOURCE
    for kernel_name in (
        "distance_histogram_batch",
        "find_peaks_and_score_batch",
        "select_best_rings_batch",
        "remove_circle_hits_batch",
    ):
        assert kernel_name in source

    kernels = hist_mod.compile_histogram_gpu_kernels()
    assert set(kernels.keys()) == {"_module", "histogram", "score", "select", "remove"}
    hist_mod.SourceModule.assert_called_once_with(hist_mod.HISTOGRAM_GPU_KERNELS)


def test_allocate_device_buffer_minimum_4_bytes(hist_mod):
    """Garantisce che allocazioni da 0 byte richiedano almeno 4 byte a PyCUDA."""
    hist_mod.cuda.mem_alloc.reset_mock()
    buf = hist_mod._allocate_device_buffer(0)
    hist_mod.cuda.mem_alloc.assert_called_once_with(4)
    assert buf.size == 4


# ==============================================================================
# 4. TEST SU process_histogram_batch_gpu
# ==============================================================================


def test_process_histogram_batch_gpu_edge_cases_and_validation(hist_mod):
    """Verifica ritorni immediati su batch/max_rings vuoti e validazione dei parametri."""
    centers = np.array([[10.0, 10.0], [20.0, 20.0]], dtype=np.float32)
    kernels = {"histogram": MagicMock(), "score": MagicMock(), "select": MagicMock(), "remove": MagicMock()}

    empty_out = hist_mod.process_histogram_batch_gpu(
        np.zeros((0, 16, 16), dtype=np.float32),
        centers,
        kernels,
        max_rings=3,
    )
    assert empty_out.shape == (0, 3, 4)
    assert empty_out.dtype == np.float32

    zero_rings_out = hist_mod.process_histogram_batch_gpu(
        np.zeros((2, 16, 16), dtype=np.float32),
        centers,
        kernels,
        max_rings=0,
    )
    assert zero_rings_out.shape == (2, 0, 4)

    imgs = np.zeros((2, 16, 16), dtype=np.float32)
    with pytest.raises(ValueError, match="centers"):
        hist_mod.process_histogram_batch_gpu(imgs, np.zeros((0, 2), dtype=np.float32), kernels, max_rings=2)

    with pytest.raises(ValueError, match="centers"):
        hist_mod.process_histogram_batch_gpu(imgs, np.zeros((4, 3), dtype=np.float32), kernels, max_rings=2)


def test_process_histogram_batch_gpu_invalid_config_values(hist_mod, monkeypatch):
    """Verifica che BLOCK_SIZE non potenza di 2 o parametri fisici errati sollevino ValueError."""
    imgs = np.zeros((2, 16, 16), dtype=np.float32)
    centers = np.array([[5.0, 5.0]], dtype=np.float32)
    kernels = {"histogram": MagicMock(), "score": MagicMock(), "select": MagicMock(), "remove": MagicMock()}

    monkeypatch.setattr(hist_mod.config, "BLOCK_SIZE", 100)
    with pytest.raises(ValueError, match="BLOCK_SIZE"):
        hist_mod.process_histogram_batch_gpu(imgs, centers, kernels, max_rings=2)

    monkeypatch.setattr(hist_mod.config, "BLOCK_SIZE", 2048)
    with pytest.raises(ValueError, match="BLOCK_SIZE"):
        hist_mod.process_histogram_batch_gpu(imgs, centers, kernels, max_rings=2)

    monkeypatch.setattr(hist_mod.config, "BLOCK_SIZE", 128)
    monkeypatch.setattr(hist_mod.config, "HIST_BIN_SIZE", 0.0)
    with pytest.raises(ValueError, match="HIST_BIN_SIZE"):
        hist_mod.process_histogram_batch_gpu(imgs, centers, kernels, max_rings=2)

    monkeypatch.setattr(hist_mod.config, "HIST_BIN_SIZE", 1.0)
    monkeypatch.setattr(hist_mod.config, "R_MAX", 5.0)
    monkeypatch.setattr(hist_mod.config, "R_MIN", 10.0)
    with pytest.raises(ValueError, match="R_MAX"):
        hist_mod.process_histogram_batch_gpu(imgs, centers, kernels, max_rings=2)


def test_process_histogram_batch_gpu_pipeline_and_buffer_cleanup(hist_mod, monkeypatch):
    """Verifica l'esecuzione dei 4 kernel ad ogni iterazione di peeling e il rilascio dei buffer."""
    monkeypatch.setattr(hist_mod.config, "BLOCK_SIZE", 64)
    monkeypatch.setattr(hist_mod.config, "R_MIN", 2.0)
    monkeypatch.setattr(hist_mod.config, "R_MAX", 10.0)
    monkeypatch.setattr(hist_mod.config, "HIST_BIN_SIZE", 1.0)

    for key in hist_mod.HIST_PROFILE:
        hist_mod.HIST_PROFILE[key] = 0.0

    allocated: list[MagicMock] = []

    def _track_alloc(size: int) -> MagicMock:
        buf = MagicMock()
        buf.size = size
        allocated.append(buf)
        return buf

    hist_mod.cuda.mem_alloc.side_effect = _track_alloc

    expected_preds = np.array(
        [
            [[10.0, 12.0, 6.5, 14.0], [20.0, 22.0, 3.5, 11.0]],
            [[5.0, 6.0, 4.0, 12.0], [0.0, 0.0, 0.0, 0.0]],
        ],
        dtype=np.float32,
    )

    def _fake_dtoh(dest: np.ndarray, _src) -> None:
        dest[:] = expected_preds

    hist_mod.cuda.memcpy_dtoh.side_effect = _fake_dtoh

    kernels = {
        "histogram": MagicMock(),
        "score": MagicMock(),
        "select": MagicMock(),
        "remove": MagicMock(),
    }

    images = np.zeros((2, 32, 32), dtype=np.float32)
    images[0, 10, 12] = 1.0
    images[1, 5, 6] = 1.0
    centers = np.array([[10.0, 12.0], [5.0, 6.0]], dtype=np.float32)

    result = hist_mod.process_histogram_batch_gpu(
        images=images,
        centers=centers,
        gpu_kernels=kernels,
        max_rings=2,
    )

    np.testing.assert_allclose(result, expected_preds)
    assert kernels["histogram"].call_count == 2
    assert kernels["score"].call_count == 2
    assert kernels["select"].call_count == 2
    assert kernels["remove"].call_count == 2

    assert len(allocated) == 9
    for buf in allocated:
        buf.free.assert_called_once()


def test_process_histogram_batch_gpu_frees_buffers_on_kernel_error(hist_mod, monkeypatch):
    """Verifica che i buffer già allocati vengano rilasciati anche se un kernel solleva errore."""
    monkeypatch.setattr(hist_mod.config, "BLOCK_SIZE", 64)

    allocated: list[MagicMock] = []

    def _track_alloc(size: int) -> MagicMock:
        buf = MagicMock()
        allocated.append(buf)
        return buf

    hist_mod.cuda.mem_alloc.side_effect = _track_alloc
    kernels = {
        "histogram": MagicMock(side_effect=RuntimeError("CUDA launch failure")),
        "score": MagicMock(),
        "select": MagicMock(),
        "remove": MagicMock(),
    }

    images = np.zeros((2, 16, 16), dtype=np.float32)
    centers = np.array([[8.0, 8.0]], dtype=np.float32)

    with pytest.raises(RuntimeError, match="CUDA launch failure"):
        hist_mod.process_histogram_batch_gpu(images, centers, kernels, max_rings=2)

    assert len(allocated) == 9
    for buf in allocated:
        buf.free.assert_called_once()


# ==============================================================================
# 5. TEST SU run_histogram
# ==============================================================================


def test_run_histogram_multi_batch_and_radius_sorting(hist_mod, monkeypatch):
    """Verifica suddivisione in batch e ordinamento per raggio crescente mantenendo lo zero-padding."""
    monkeypatch.setattr(hist_mod.config, "HIST_BATCH_SIZE", 2)

    images = np.zeros((3, 16, 16), dtype=np.float32)
    centers = np.array([[8.0, 8.0]], dtype=np.float32)
    kernels = {"histogram": MagicMock(), "score": MagicMock(), "select": MagicMock(), "remove": MagicMock()}

    batch_0_out = np.array(
        [
            [
                [1.0, 1.0, 9.0, 15.0],
                [2.0, 2.0, 3.0, 10.0],
                [3.0, 3.0, 6.0, 12.0],
            ],
            [
                [4.0, 5.0, 7.5, 14.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ],
        ],
        dtype=np.float32,
    )

    batch_1_out = np.array(
        [
            [
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ],
        ],
        dtype=np.float32,
    )

    with patch.object(
        hist_mod,
        "process_histogram_batch_gpu",
        side_effect=[batch_0_out, batch_1_out],
    ) as mock_batch_gpu:
        preds = hist_mod.run_histogram(images, centers, kernels, max_rings=3)

    assert mock_batch_gpu.call_count == 2
    assert preds.shape == (3, 3, 4)
    assert preds.dtype == np.float32

    np.testing.assert_allclose(
        preds[0],
        np.array(
            [
                [2.0, 2.0, 3.0, 10.0],
                [3.0, 3.0, 6.0, 12.0],
                [1.0, 1.0, 9.0, 15.0],
            ],
            dtype=np.float32,
        ),
    )

    np.testing.assert_allclose(preds[1, 0], np.array([4.0, 5.0, 7.5, 14.0], dtype=np.float32))
    np.testing.assert_allclose(preds[1, 1:], np.zeros((2, 4), dtype=np.float32))
    np.testing.assert_allclose(preds[2], np.zeros((3, 4), dtype=np.float32))


def test_run_histogram_validation_errors(hist_mod, monkeypatch):
    """Verifica le eccezioni su shape immagini o HIST_BATCH_SIZE non valido."""
    centers = np.array([[8.0, 8.0]], dtype=np.float32)
    kernels = {}

    with pytest.raises(ValueError, match="forma"):
        hist_mod.run_histogram(np.zeros((16, 16), dtype=np.float32), centers, kernels)

    monkeypatch.setattr(hist_mod.config, "HIST_BATCH_SIZE", 0)
    with pytest.raises(ValueError, match="HIST_BATCH_SIZE"):
        hist_mod.run_histogram(np.zeros((2, 16, 16), dtype=np.float32), centers, kernels)


# ==============================================================================
# 6. TEST SU load_test_data, compute_test_metrics E main
# ==============================================================================


def test_load_test_data_success_and_denormalization(hist_mod, tmp_path, monkeypatch):
    """Verifica lettura di test.npz, rimozione dimensione canale e conversione coordinate in pixel."""
    monkeypatch.setattr(hist_mod.config, "DATASET_DIR", str(tmp_path))
    monkeypatch.setattr(hist_mod.config, "IMG_SIZE", 40)
    monkeypatch.setattr(hist_mod.config, "MAX_RINGS", 2)

    x_test = np.zeros((2, 40, 40, 1), dtype=np.float32)
    x_test[0, 5, 10, 0] = 1.0
    y_count_test = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)  # [1, 2] cerchi
    y_coords_test_norm = np.array(
        [
            [0.25, 0.50, 0.10, 0.0, 0.0, 0.0],
            [0.10, 0.20, 0.15, 0.50, 0.75, 0.25],
        ],
        dtype=np.float32,
    )

    np.savez(
        tmp_path / "test.npz",
        x_test=x_test,
        y_count_test=y_count_test,
        y_coords_test_norm=y_coords_test_norm,
    )

    images, true_counts, targets = hist_mod.load_test_data()

    assert images.shape == (2, 40, 40)
    assert images.dtype == np.float32
    assert images[0, 5, 10] == 1.0
    np.testing.assert_array_equal(true_counts, np.array([1, 2]))
    assert targets.shape == (2, 2, 3)
    np.testing.assert_allclose(
        targets[1],
        np.array([[4.0, 8.0, 6.0], [20.0, 30.0, 10.0]], dtype=np.float32),
    )


def test_load_test_data_missing_file_raises(hist_mod, tmp_path, monkeypatch):
    """Solleva FileNotFoundError se test.npz non esiste nella directory configurata."""
    monkeypatch.setattr(hist_mod.config, "DATASET_DIR", str(tmp_path / "inesistente"))
    with pytest.raises(FileNotFoundError, match="test.npz"):
        hist_mod.load_test_data()


def test_compute_test_metrics_permutation_invariance(hist_mod):
    """Verifica che il MAE sceglie la permutazione ottima ed è invariante all'ordine dei cerchi."""
    true_counts = np.array([2, 1], dtype=np.int32)
    pred_counts = np.array([2, 2], dtype=np.int32)  # 1 evento su 2 corretto -> 50%

    y_test_rings = np.array(
        [
            [[10.0, 20.0, 5.0], [30.0, 40.0, 8.0]],
            [[15.0, 15.0, 6.0], [0.0, 0.0, 0.0]],
        ],
        dtype=np.float32,
    )
    # Evento 0: cerchi predetti in ordine invertito ma esatti -> diff = 0
    # Evento 1: diff = [1.0, 2.0, 0.0]
    preds_rings = np.array(
        [
            [[30.0, 40.0, 8.0], [10.0, 20.0, 5.0]],
            [[16.0, 17.0, 6.0], [5.0, 5.0, 3.0]],
        ],
        dtype=np.float32,
    )

    metrics = hist_mod.compute_test_metrics(
        true_counts=true_counts,
        pred_counts=pred_counts,
        y_test_rings=y_test_rings,
        preds_rings=preds_rings,
    )

    assert np.isclose(metrics["acc_conteggio"], 50.0)
    # Su 3 cerchi reali totali (6 coordinate centro): errori = [0, 0, 0, 0, 1.0, 2.0] -> media = 0.5
    assert np.isclose(metrics["mae_centri"], 0.5)
    assert np.isclose(metrics["mae_raggi"], 0.0)
    # Su 9 parametri reali totali: somma errori = 3.0 -> media = 1/3
    assert np.isclose(metrics["mae_totale"], 1.0 / 3.0)

def test_save_and_plot_histogram_predictions(hist_mod, tmp_path):
    """Verifica il salvataggio su disco dell'archivio NPZ e della griglia PNG."""
    imgs = np.zeros((2, 16, 16), dtype=np.float32)
    cnts = np.array([1, 1], dtype=np.int32)
    tgts = np.array(
        [
            [[8.0, 8.0, 4.0], [0.0, 0.0, 0.0]],
            [[6.0, 6.0, 3.0], [0.0, 0.0, 0.0]],
        ],
        dtype=np.float32,
    )
    preds = np.array(
        [
            [[8.0, 8.0, 4.0, 12.0], [0.0, 0.0, 0.0, 0.0]],
            [[6.0, 6.0, 3.0, 10.0], [0.0, 0.0, 0.0, 0.0]],
        ],
        dtype=np.float32,
    )
    pred_counts = np.array([1, 1], dtype=np.int32)

    npz_path = hist_mod.save_histogram_predictions(preds, pred_counts, output_dir=str(tmp_path))
    assert npz_path.endswith("histogram_predictions.npz")
    with np.load(npz_path) as data:
        np.testing.assert_allclose(data["predictions"], preds)
        np.testing.assert_array_equal(data["pred_counts"], pred_counts)

    png_path = hist_mod.plot_histogram_predictions(
        imgs, cnts, tgts, preds, output_dir=str(tmp_path)
    )
    assert png_path.endswith("histogram_predictions.png")
    assert (tmp_path / "histogram_predictions.png").exists()

def test_main_end_to_end_pipeline(hist_mod, capsys, monkeypatch):
    """Verifica l'esecuzione completa di main() con output riepilogativo e profilazione."""
    monkeypatch.setattr(sys, "argv", ["histogram_parallel_gpu.py"])
  
    imgs = np.zeros((2, 16, 16), dtype=np.float32)
    cnts = np.array([1, 1], dtype=np.int32)
    tgts = np.array(
        [
            [[8.0, 8.0, 4.0], [0.0, 0.0, 0.0]],
            [[6.0, 6.0, 3.0], [0.0, 0.0, 0.0]],
        ],
        dtype=np.float32,
    )
    fake_preds = np.array(
        [
            [[8.0, 8.0, 4.0, 12.0], [0.0, 0.0, 0.0, 0.0]],
            [[6.0, 6.0, 3.0, 10.0], [0.0, 0.0, 0.0, 0.0]],
        ],
        dtype=np.float32,
    )

    with (
        patch.object(hist_mod, "load_test_data", return_value=(imgs, cnts, tgts)),
        patch.object(hist_mod, "build_center_grid", return_value=np.zeros((4, 2), dtype=np.float32)),
        patch.object(hist_mod, "compile_histogram_gpu_kernels", return_value={}),
        patch.object(hist_mod, "run_histogram", return_value=fake_preds),
    ):
        hist_mod.main()

    captured = capsys.readouterr().out
    assert "Accuratezza conteggio anelli : 100.00%" in captured
    assert "Eventi elaborati: 2" in captured
    assert "--- PROFILAZIONE HISTOGRAM ---" in captured
