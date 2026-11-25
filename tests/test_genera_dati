import json
import pytest
import numpy as np
from cmepda import config, genera_dati

# Inizializzazione deterministica del generatore casuale
@pytest.fixture(autouse=True)
def deterministic_rng(monkeypatch):
    """Ripristina il generatore casuale prima di ogni test."""
    monkeypatch.setattr(
        genera_dati,
        "rng",
        np.random.default_rng(config.SEED)
    )

def test_background_empty():
    img = genera_dati.background(size=config.IMG_SIZE, noise_dots=0)
    assert img.shape == (config.IMG_SIZE, config.IMG_SIZE, 1)
    assert img.dtype == np.float32
    assert np.all(img == 0.0)

def test_background_with_noise():
    max_noise = 20
    img = genera_dati.background(size=config.IMG_SIZE, noise_dots=max_noise)
    assert img.shape == (config.IMG_SIZE, config.IMG_SIZE, 1)
    assert img.dtype == np.float32
    assert set(np.unique(img)).issubset({0.0, 1.0}) # controlla che immagine sia in binario solo 0 o 1
    assert 0 <= np.sum(img) <= max_noise

def test_draw_ring_shape_and_types():
    img, xc, yc, r = genera_dati.drawRing(xc=32.0, yc=32.0, r=12.0, n_dots=20, sigma_r=0.7, size=config.IMG_SIZE)
    assert img.shape == (config.IMG_SIZE, config.IMG_SIZE, 1)
    assert img.dtype == np.float32
    assert isinstance(xc, float) and isinstance(yc, float) and isinstance(r, float) # verifica type
    assert set(np.unique(img)).issubset({0.0, 1.0}) # controlla che immagine sia in binario solo 0 o 1
    assert 1 <= np.sum(img) <= 20

def test_draw_ring_geometry():
    xc, yc, r = 30.0, 30.0, 15.0
    img, _, _, _ = genera_dati.drawRing(xc=xc, yc=yc, r=r, n_dots=40, sigma_r=0.0, size=config.IMG_SIZE)
    y_idx, x_idx, _ = np.where(img == 1.0)
    distances = np.sqrt((x_idx - xc) ** 2 + (y_idx - yc) ** 2)
    # L'arrotondamento su griglia discreta introduce al massimo un errore di sqrt(2)/2 ≈ 0.71 px
    assert np.allclose(distances, r, atol=0.75)

def test_draw_ring_invalid_radius_raises():
    with pytest.raises(ValueError):
        genera_dati.drawRing(xc=32.0, yc=32.0, r=0.0)
    with pytest.raises(ValueError):
        genera_dati.drawRing(xc=32.0, yc=32.0, r=-5.0)

def test_gen_ring_inside_bounds():
    # Regime (out_ring=0, out_center=0): anello interamente contenuto con margine di 2 px
    for _ in range(25):
        img, xc, yc, r = genera_dati.genRing(
            size=config.IMG_SIZE,
            out_ring=0,
            out_center=0,
        )
        assert img.shape == (config.IMG_SIZE, config.IMG_SIZE, 1)
        assert img.dtype == np.float32
        assert isinstance(xc, float) and isinstance(yc, float) and isinstance(r, float)

        assert config.R_MIN <= r <= config.R_MAX
        assert (r + 2.0) <= xc <= (config.IMG_SIZE - r - 2.0)
        assert (r + 2.0) <= yc <= (config.IMG_SIZE - r - 2.0)
        assert 1 <= np.sum(img) < config.N_DOTS_RANGE[1]

def test_gen_ring_out_ring_center_inside():
    # Regime (out_ring=1, out_center=0): centro in [0, size), almeno MIN_DOT_OUT hit visibili
    for _ in range(25):
        img, xc, yc, r = genera_dati.genRing(
            size=config.IMG_SIZE,
            out_ring=1,
            out_center=0,
            min_visible_dots=config.MIN_DOT_OUT,
        )
        assert 0.0 <= xc < config.IMG_SIZE
        assert 0.0 <= yc < config.IMG_SIZE
        assert np.sum(img) >= config.MIN_DOT_OUT

def test_gen_ring_out_ring_and_center():
    # Regime (out_ring=1, out_center=1): centro fino a (r - 2.0) fuori dalla matrice
    for _ in range(25):
        img, xc, yc, r = genera_dati.genRing(
            size=config.IMG_SIZE,
            out_ring=1,
            out_center=1,
            min_visible_dots=config.MIN_DOT_OUT,
        )
        margin = max(0.0, r - 2.0)
        assert -margin <= xc <= config.IMG_SIZE + margin
        assert -margin <= yc <= config.IMG_SIZE + margin
        assert np.sum(img) >= config.MIN_DOT_OUT

def test_gen_ring_invalid_params_raises():
    # Immagine troppo piccola per contenere R_MAX con margine
    with pytest.raises(ValueError):
        genera_dati.genRing(size=20, out_ring=0, out_center=0)

    # Combinazione incoerente: centro fuori ma anello dentro
    with pytest.raises(ValueError):
        genera_dati.genRing(out_ring=0, out_center=1)

    # Flag fuori dal dominio {0, 1}
    with pytest.raises(ValueError):
        genera_dati.genRing(out_ring=2, out_center=0)
    with pytest.raises(ValueError):
        genera_dati.genRing(out_ring=1, out_center=-1)

def test_gen_n_rings_shape_types_and_sorting():
    n_rings = 3
    img, params = genera_dati.genNRings(
        n_rings=n_rings,
        size=config.IMG_SIZE,
        noise_dots=5,
        out_ring=0,
        out_center=0,
    )

    assert img.shape == (config.IMG_SIZE, config.IMG_SIZE, 1)
    assert img.dtype == np.float32
    assert set(np.unique(img)).issubset({0.0, 1.0})

    assert params.shape == (n_rings, 3)
    assert params.dtype == np.float32

    # Verifica che i raggi (colonna 2) siano ordinati in modo non decrescente
    radii = params[:, 2]
    assert np.all(radii[:-1] <= radii[1:])

def test_gen_n_rings_invalid_count_raises():
    with pytest.raises(ValueError):
        genera_dati.genNRings(n_rings=0)

def test_gen_random_event_shapes_types_and_padding():
    observed_counts = set()

    # Eseguiamo 30 estrazioni per verificare tutti i possibili valori di n_rings
    for _ in range(30):
        img, padded_params, n_rings = genera_dati.genRandomEvent(
            max_rings=config.MAX_RINGS,
            size=config.IMG_SIZE,
            noise_dots=0,
            out_ring=0,
            out_center=0,
        )

        observed_counts.add(n_rings)

        assert img.shape == (config.IMG_SIZE, config.IMG_SIZE, 1)
        assert img.dtype == np.float32
        assert padded_params.shape == (config.MAX_RINGS, 3)
        assert padded_params.dtype == np.float32
        assert isinstance(n_rings, int)
        assert 1 <= n_rings <= config.MAX_RINGS

        # Verifica raggi positivi e corretto zero-padding
        assert np.all(padded_params[:n_rings, 2] > 0.0)
        assert np.all(padded_params[n_rings:] == 0.0)

    # Verifica che siano stati generati tutti i possibili numeri di anelli
    assert observed_counts == set(range(1, config.MAX_RINGS + 1))

def test_gen_random_event_invalid_max_rings_raises():
    with pytest.raises(ValueError):
        genera_dati.genRandomEvent(max_rings=0)

def test_crea_e_salva_dataset(tmp_path):
    out_dir = str(tmp_path / "dataset_test")
    nsamples = 30
    max_rings = 3
    size = 64

    genera_dati.crea_e_salva_dataset(
        nsamples=nsamples,
        max_rings=max_rings,
        size=size,
        noise_dots=2,
        out_ring=0,
        out_center=0,
        seed=config.SEED,
        output_dir=out_dir,
    )

    train_path = tmp_path / "dataset_test" / "train.npz"
    val_path = tmp_path / "dataset_test" / "val.npz"
    test_path = tmp_path / "dataset_test" / "test.npz"
    meta_path = tmp_path / "dataset_test" / "metadata.json"

    assert train_path.exists()
    assert val_path.exists()
    assert test_path.exists()
    assert meta_path.exists()

    # Split 80/10/10 su 30 campioni -> 24 train, 3 val, 3 test
    with np.load(train_path) as data:
        assert data["x_train"].shape == (24, size, size, 1)
        assert data["y_coords_train"].shape == (24, max_rings * 3)
        assert data["y_coords_train_norm"].shape == (24, max_rings * 3)
        assert np.allclose(data["y_coords_train_norm"], data["y_coords_train"] / float(size))
        assert data["y_count_train"].shape == (24, max_rings)
        assert np.allclose(data["y_count_train"].sum(axis=1), 1.0)

    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    assert meta["nsamples"] == nsamples
    assert meta["splits"] == {"train": 24, "val": 3, "test": 3}

def test_crea_e_salva_dataset_too_few_samples_raises(tmp_path):
    with pytest.raises(ValueError):
        genera_dati.crea_e_salva_dataset(
            nsamples=10,
            max_rings=3,
            output_dir=str(tmp_path),
        )
