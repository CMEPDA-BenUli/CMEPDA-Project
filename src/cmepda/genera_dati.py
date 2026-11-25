import gc
import json
import os
from datetime import datetime
import numpy as np
from sklearn.model_selection import train_test_split
from cmepda import config

# Inizializzazione deterministica del generatore casuale
rng = np.random.default_rng(config.SEED)


def background(
    size: int = config.IMG_SIZE, 
    noise_dots: int = config.NOISE_DOTS
) -> np.ndarray:
    """Genera una griglia 2D vuota o con punti casuali di rumore.

    Args:
        size (int): Lato dell'immagine quadrata in pixel.
        noise_dots (int): Numero massimo di pixel di rumore uniforme da accendere.

    Returns:
        img (np.ndarray): Array di shape (size, size, 1) e dtype np.float32 con valori in {0.0, 1.0}.
    """
    img = np.zeros((size, size, 1), dtype=np.float32)
    if noise_dots > 0:
        n = rng.integers(0, noise_dots + 1)
        nx = rng.integers(0, size, size=n)
        ny = rng.integers(0, size, size=n)
        img[ny, nx, 0] = 1.0
    return img


def drawRing(
    xc: float,
    yc: float,
    r: float,
    n_dots: int = 15,
    sigma_r: float = config.SIGMA_R,
    size: int = config.IMG_SIZE,
) -> tuple[np.ndarray, float, float, float]:
    """Disegna un singolo anello campionario (hit discreti) su una griglia 2D.

    Args:
        xc (float): Coordinata x del centro dell'anello in pixel.
        yc (float): Coordinata y del centro dell'anello in pixel.
        r (float): Raggio medio dell'anello in pixel (deve essere > 0).
        n_dots (int): Numero di punti campionati lungo la circonferenza.
        sigma_r (float): Deviazione standard dello smearing radiale in pixel.
        size (int): Lato dell'immagine quadrata in pixel.

    Returns:
        img (np.ndarray): Array di shape (size, size, 1) e dtype np.float32 con valori in {0.0, 1.0}.
        xc (float): Coordinata x del centro in pixel.
        yc (float): Coordinata y del centro in pixel.
        r (float): Raggio dell'anello in pixel.

    Raises:
        ValueError: Se il raggio `r` non è strettamente positivo.
    """
    if r <= 0:
        raise ValueError(f"Il raggio deve essere positivo, ricevuto r={r}")

    img = background(size=size, noise_dots=0)

    # Calcolo vettorizzato delle coordinate polari -> cartesiane (evita cicli for in Python)
    angles = rng.uniform(0.0, 2.0 * np.pi, size=n_dots)
    radii = rng.normal(loc=r, scale=sigma_r, size=n_dots)

    x_pix = np.round(xc + radii * np.cos(angles)).astype(int)
    y_pix = np.round(yc + radii * np.sin(angles)).astype(int)

    # Maschera booleana vettorizzata per filtrare i punti dentro la griglia
    valid = (x_pix >= 0) & (x_pix < size) & (y_pix >= 0) & (y_pix < size)
    img[y_pix[valid], x_pix[valid], 0] = 1.0

    return img, float(xc), float(yc), float(r)



def genRing(
    size: int = config.IMG_SIZE,
    out_ring: int = config.OUT_RING,
    out_center: int = config.OUT_CENTER,
    min_visible_dots: int = config.MIN_DOT_OUT,
) -> tuple[np.ndarray, float, float, float]:
    """Genera un singolo anello con parametri geometrici casuali entro i vincoli fisici.

    Regimi geometrici validi:
        - 'out_ring=0' e 'out_center=0': l'intero anello rientra nella matrice con margine di 2 pixel.
        - 'out_ring=1' e 'out_center=0': l'anello può uscire dai bordi, ma il centro resta in `[0, size)`.
        - 'out_ring=1' e 'out_center=1': anche il centro può cadere fuori dalla matrice fino a `(r - 2.0)` pixel
          oltre i bordi, generando archi parziali.

    Args:
        size (int): Lato dell'immagine quadrata in pixel.
        out_ring (int): Flag (0 o 1) che consente agli hit dell'anello di uscire dalla matrice.
        out_center (int): Flag (0 o 1) che consente al centro dell'anello di cadere fuori dalla matrice.
            Richiede 'out_ring=1'.
        min_visible_dots (int): Numero minimo di hit che devono cadere dentro la griglia quando
            'out_ring=1', per evitare anelli invisibili o sottodeterminati.

    Returns:
        img (np.ndarray): Array di shape (size, size, 1) e dtype np.float32 con valori in {0.0, 1.0}.
        xc (float): Coordinata x del centro generata in pixel.
        yc (float): Coordinata y del centro generata in pixel.
        r (float): Raggio medio generato in pixel.

    Raises:
        ValueError: Se 'out_ring' o 'out_center' non sono in '{0, 1}', se 'out_ring=0' e 'out_center=1' (combinazione geometricamente incoerente), oppure se 'out_ring=0' e 'size' è troppo piccolo. per contenere un anello di raggio 'config.R_MAX' con margine di 2 pixel.
    """
    if out_ring not in (0, 1) or out_center not in (0, 1):
        raise ValueError(
            f"out_ring e out_center devono essere 0 o 1, ricevuto out_ring{out_ring} e out_center{out_center}"
            )

    if out_ring == 0 and out_center == 1:
        raise ValueError(
            "Combinazione non valida: out_center=1 richiede out_ring=1"
        )

    if out_ring == 0:
        if size <= 2 * config.R_MAX + 4:
            raise ValueError(
                f"size={size} troppo piccolo per contenere anelli fino a r={config.R_MAX} con margine."
            )
        r = float(rng.uniform(config.R_MIN, config.R_MAX))
        xc = float(rng.uniform(r + 2.0, size - r - 2.0))
        yc = float(rng.uniform(r + 2.0, size - r - 2.0))
        n_dots = int(rng.integers(*config.N_DOTS_RANGE))

        return drawRing(xc, yc, r, n_dots=n_dots, sigma_r=config.SIGMA_R, size=size)

    # Campionamento con rigetto (out_ring == 1): garantisce almeno `min_visible_dots` hit visibili
    while True:
        r = float(rng.uniform(config.R_MIN, config.R_MAX))
        if out_center == 1:
            margin = max(0.0, r - 2.0)
            xc = float(rng.uniform(-margin, float(size) + margin))
            yc = float(rng.uniform(-margin, float(size) + margin))
        else:
            xc = float(rng.uniform(0.0, float(size)))
            yc = float(rng.uniform(0.0, float(size)))

        n_dots = int(rng.integers(*config.N_DOTS_RANGE))
        img, xc, yc, r = drawRing(xc, yc, r, n_dots=n_dots, sigma_r=config.SIGMA_R, size=size)

        if int(img.sum()) >= min(min_visible_dots, n_dots):
            return img, xc, yc, r

def genNRings(
    n_rings: int,
    size: int = config.IMG_SIZE,
    noise_dots: int = config.NOISE_DOTS,
    out_ring: int = config.OUT_RING,
    out_center: int = config.OUT_CENTER,
) -> tuple[np.ndarray, np.ndarray]:
    """Genera un evento sovrapponendo 'n_rings' anelli casuali ordinati per raggio crescente.

    Args:
        n_rings (int): Numero di anelli da generare nell'evento (deve essere >= 1).
        size (int): Lato dell'immagine quadrata in pixel.
        noise_dots (int): Numero massimo di pixel di rumore uniforme sullo sfondo.
        out_ring (int): Flag (0 o 1) che consente agli anelli di uscire parzialmente dalla matrice.
        out_center (int): Flag (0 o 1) che consente ai centri degli anelli di cadere fuori dalla matrice.

    Returns:
        img (np.ndarray): Matrice binaria di shape (size, size, 1) e dtype np.float32 con valori in {0.0, 1.0}.
        ring_params (np.ndarray): Array di shape (n_rings, 3) e dtype np.float32 contenente [xc, yc, r]
            ordinati per raggio 'r' crescente.

    Raises:
        ValueError: Se 'n_rings' è minore di 1.
    """
    if n_rings < 1:
        raise ValueError(f"n_rings deve essere almeno 1, ricevuto n_rings={n_rings}")

    img = background(size=size, noise_dots=noise_dots)
    ring_params: list[list[float]] = []

    for _ in range(n_rings):
        r_img, xc, yc, r = genRing(size=size, out_ring=out_ring, out_center=out_center)
        # Sovrappone i pixel attivi saturando a 1.0 in caso di intersezione tra anelli
        img = np.maximum(img, r_img)
        ring_params.append([xc, yc, r])

    # Ordina gli anelli per raggio crescente (colonna indice 2) per rimuovere ambiguità di ordinamento
    ring_params = sorted(ring_params, key=lambda x: x[2])
    return img, np.array(ring_params, dtype=np.float32)



def genRandomEvent(
    max_rings: int = config.MAX_RINGS,
    size: int = config.IMG_SIZE,
    noise_dots: int = config.NOISE_DOTS,
    out_ring: int = config.OUT_RING,
    out_center: int = config.OUT_CENTER,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Genera un evento con un numero casuale di anelli (da 1 a 'max_rings') e applica zero-padding ai target.

    Args:
        max_rings (int): Numero massimo di anelli generabili per evento (deve essere >= 1).
        size (int): Lato dell'immagine quadrata in pixel.
        noise_dots (int): Numero massimo di pixel di rumore uniforme sullo sfondo.
        out_ring (int): Flag (0 o 1) che consente agli anelli di uscire parzialmente dalla matrice.
        out_center (int): Flag (0 o 1) che consente ai centri degli anelli di cadere fuori dalla matrice.

    Returns:
        img (np.ndarray): Matrice binaria di shape (size, size, 1) e dtype np.float32 con valori in {0.0, 1.0}.
        padded_params (np.ndarray): Array di shape (max_rings, 3) e dtype np.float32 contenente [xc, yc, r]
            ordinati per raggio crescente nelle prime 'n_rings' righe e zeri nelle righe rimanenti.
        n_rings (int): Numero effettivo di anelli generati nell'evento (compreso tra 1 e 'max_rings').

    Raises:
        ValueError: Se 'max_rings' è minore di 1.
    """
    if max_rings < 1:
        raise ValueError(f"max_rings deve essere almeno 1, ricevuto max_rings={max_rings}")

    n_rings = int(rng.integers(1, max_rings + 1))
    img, params = genNRings(
        n_rings=n_rings,
        size=size,
        noise_dots=noise_dots,
        out_ring=out_ring,
        out_center=out_center,
    )

    # Zero-padding per garantire shape fissa (max_rings, 3) compatibile con i tensori di output della rete
    padded_params = np.zeros((max_rings, 3), dtype=np.float32)
    padded_params[:n_rings] = params

    return img, padded_params, n_rings

def crea_e_salva_dataset(
    nsamples: int = config.NSAMPLES,
    max_rings: int = config.MAX_RINGS,
    size: int = config.IMG_SIZE,
    noise_dots: int = config.NOISE_DOTS,
    out_ring: int = config.OUT_RING,
    out_center: int = config.OUT_CENTER,
    seed: int = config.SEED,
    output_dir: str = config.DATASET_DIR,
) -> None:
    """Genera l'intero dataset sintetico, esegue lo split stratificato 80/10/10 e salva su disco.

    Args:
        nsamples (int): Numero totale di eventi da generare.
        max_rings (int): Numero massimo di anelli per evento (e numero di classi di conteggio).
        size (int): Lato dell'immagine quadrata in pixel.
        noise_dots (int): Numero massimo di pixel di rumore uniforme sullo sfondo.
        out_ring (int): Flag (0 o 1) che consente agli anelli di uscire parzialmente dalla matrice.
        out_center (int): Flag (0 o 1) che consente ai centri degli anelli di cadere fuori dalla matrice.
        seed (int): Seed per la riproducibilità della generazione e dello split stratificato.
        output_dir (str): Percorso della directory in cui salvare 'train.npz', 'val.npz',
            'test.npz' e 'metadata.json'.

    Returns:
        None: Salva su disco tre archivi '.npz' contenenti ciascuno:
            - 'x_<split>': array di shape (N_split, size, size, 1) e dtype np.float32.
            - 'y_coords_<split>': array di shape (N_split, max_rings * 3) e dtype np.float32 in pixel.
            - 'y_coords_<split>_norm': array di shape (N_split, max_rings * 3) e dtype np.float32 normalizzato dividendo per `size` (in `[0, 1]` se `out_center=0`, esteso oltre se `out_center=1`).
            - 'y_count_<split>': array one-hot di shape (N_split, max_rings) e dtype np.float32.

    Raises:
        ValueError: Se 'nsamples' è troppo piccolo per garantire uno split stratificato 80/10/10 su 'max_ring' classi.
    """
    if nsamples < max_rings * 10:
        raise ValueError(
            f"nsamples={nsamples} troppo piccolo per uno split stratificato 80/10/10 su {max_rings} classi."
        )

    global rng
    rng = np.random.default_rng(seed)
    os.makedirs(output_dir, exist_ok=True)

    # Pre-allocazione diretta della memoria contigua in float32 per evitare riallocazioni dinamiche
    images = np.empty((nsamples, size, size, 1), dtype=np.float32)
    targets = np.empty((nsamples, max_rings, 3), dtype=np.float32)
    counts = np.empty(nsamples, dtype=np.int32)

    for i in range(nsamples):
        images[i], targets[i], counts[i] = genRandomEvent(
            max_rings=max_rings, size=size, noise_dots=noise_dots, out_ring=out_ring, out_center=out_center,
        )

    targets_flat = targets.reshape(nsamples, max_rings * 3).astype(np.float32)
    counts_onehot = np.eye(max_rings, dtype=np.float32)[counts - 1]
    del targets
    gc.collect()

    # 1. Split Train (80%) vs Temp (20%) stratificato sul numero di anelli
    (
        x_train,
        x_temp,
        y_coords_train,
        y_coords_temp,
        y_count_train,
        y_count_temp,
        _,
        counts_temp,
    ) = train_test_split(
        images,
        targets_flat,
        counts_onehot,
        counts,
        train_size=0.8,
        random_state=seed,
        stratify=counts,
    )
    del images, targets_flat, counts_onehot, counts
    gc.collect()

    # 2. Split Temp (20%) -> Validation (10%) e Test (10%) stratificato
    x_val, x_test, y_coords_val, y_coords_test, y_count_val, y_count_test = train_test_split(
        x_temp,
        y_coords_temp,
        y_count_temp,
        test_size=0.5,
        random_state=seed,
        stratify=counts_temp,
    )
    del x_temp, y_coords_temp, y_count_temp, counts_temp
    gc.collect()

    # Salvataggio dei 3 dataset separati (normalizzazione via broadcasting NumPy)
    np.savez(
        os.path.join(output_dir, "train.npz"),
        x_train=x_train,
        y_coords_train=y_coords_train,
        y_coords_train_norm=y_coords_train / float(size),
        y_count_train=y_count_train,
    )
    np.savez(
        os.path.join(output_dir, "val.npz"),
        x_val=x_val,
        y_coords_val=y_coords_val,
        y_coords_val_norm=y_coords_val / float(size),
        y_count_val=y_count_val,
    )
    np.savez(
        os.path.join(output_dir, "test.npz"),
        x_test=x_test,
        y_coords_test=y_coords_test,
        y_coords_test_norm=y_coords_test / float(size),
        y_count_test=y_count_test,
    )

    # Dizionario (hash table) serializzato in JSON per tracciabilità dell'esperimento
    metadata: dict[str, object] = {
        "created_at": datetime.now().isoformat(),
        "seed": seed,
        "nsamples": nsamples,
        "splits": {
            "train": int(len(x_train)),
            "val": int(len(x_val)),
            "test": int(len(x_test)),
        },
        "max_rings": max_rings,
        "image_size": size,
        "noise_dots": noise_dots,
        "out_ring": out_ring,
        "out_center": out_center,
    }
    with open(os.path.join(output_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    print(f"Dataset generato in '{output_dir}/':")
    print(f" - train.npz: {x_train.shape}")
    print(f" - val.npz:   {x_val.shape}")
    print(f" - test.npz:  {x_test.shape}")


if __name__ == "__main__":
    crea_e_salva_dataset()
