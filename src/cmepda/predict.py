"""Modulo di inferenza per predire cerchi/anelli su immagini fornite dall'utente.

Formati di input supportati:
    - ``(H, W)``: singola immagine 2D in scala di grigi.
    - ``(H, W, 1)``: singola immagine 3D a singolo canale.
    - ``(N, H, W)``: batch di ``N`` immagini 2D in scala di grigi.
    - ``(N, H, W, 1)``: batch di ``N`` immagini 4D a singolo canale.

Ogni input valido viene standardizzato a un batch 4D contiguo di forma
``(N, img_size, img_size, 1)`` e ``dtype`` ``np.float32`` prima dell'inferenza
con il modello ``RingModel_PermMultiHead``.
"""

from __future__ import annotations
import argparse
import sys
import json
import os
import time
from typing import Any

import keras
import matplotlib.pyplot as plt
import numpy as np

from cmepda import config, custom_layers, custom_loss_metric


def load_prediction_model(model_path: str = config.MODEL_PREDICTION_PATH) -> keras.Model:
    """Carica un modello Keras salvato includendo layer, loss e metriche custom.

    Args:
        model_path (str): Percorso del file ``.keras`` del modello da caricare.

    Returns:
        model (keras.Model): Modello Keras caricato e pronto per l'inferenza.

    Raises:
        FileNotFoundError: Se il file del modello non esiste in ``model_path``.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Modello non trovato in '{model_path}'.")

    custom_objects = {
        "AddCoords2D": custom_layers.AddCoords2D,
        "masked_perm_coord_loss": custom_loss_metric.masked_perm_coord_loss,
        "masked_perm_coord_mae": custom_loss_metric.masked_perm_coord_mae,
    }
    return keras.models.load_model(model_path, custom_objects=custom_objects)


def prepare_input_images(
    images: np.ndarray,
    img_size: int = config.IMG_SIZE,
) -> np.ndarray:
    """Valida e normalizza l'array di input al formato ``(N, img_size, img_size, 1)``.

    Converte l'array in ``np.float32`` e aggiunge o verifica gli assi di batch
    e canale a seconda della dimensionalità dell'input, controllando che altezza
    e larghezza coincidano con ``img_size``.

    Args:
        images (np.ndarray): Array contenente una singola immagine o un batch in
            scala di grigi.
        img_size (int): Lato atteso dell'immagine quadrata in pixel.

    Returns:
        batch (np.ndarray): Array contiguo di forma ``(N, img_size, img_size, 1)``
            e ``dtype`` ``np.float32``.

    Raises:
        ValueError: Se ``img_size <= 0``, se ``images`` ha un numero di dimensioni
            diverso da 2, 3 o 4, se il canale non è unitario oppure se le
            dimensioni spaziali non corrispondono a ``img_size``.
    """
    if img_size <= 0:
        raise ValueError(f"img_size deve essere positivo, ricevuto {img_size}.")

    arr = np.asarray(images, dtype=np.float32)

    # Normalizza 2D/3D/4D verso (N, H, W, 1), verificando canale singolo su 4D
    if arr.ndim == 2:
        batch = arr[np.newaxis, ..., np.newaxis]
    elif arr.ndim == 3:
        if arr.shape[-1] == 1:
            batch = arr[np.newaxis, ...]
        else:
            batch = arr[..., np.newaxis]
    elif arr.ndim == 4:
        if arr.shape[-1] != 1:
            raise ValueError(
                f"Atteso 1 canale sull'ultimo asse, ricevuto shape {arr.shape}."
            )
        batch = arr
    else:
        raise ValueError(
            f"Array di input non supportato con ndim={arr.ndim} e shape {arr.shape}."
        )

    if batch.shape[1] != img_size or batch.shape[2] != img_size:
        raise ValueError(
            f"Dimensione immagine ({batch.shape[1]}x{batch.shape[2]}) diversa da "
            f"img_size={img_size}."
        )

    return np.ascontiguousarray(batch, dtype=np.float32)


def format_predictions(
    raw_outputs: dict[str, np.ndarray] | list[np.ndarray] | tuple[np.ndarray, ...],
    max_rings: int = config.MAX_RINGS,
    img_size: int = config.IMG_SIZE,
) -> list[dict[str, Any]]:
    """Converte le uscite grezze del modello in una lista di record per evento.

    Ricava il numero di anelli predetto tramite ``argmax + 1`` sulla testa di
    conteggio, riporta le relative probabilità, denormalizza tutti i parametri
    ``[xc, yc, r]`` in pixel e filtra i primi ``pred_count`` anelli attivi.

    Args:
        raw_outputs (dict[str, np.ndarray] | list[np.ndarray] | tuple[np.ndarray, ...]):
            Output del modello sotto forma di dizionario con chiavi ``"count"`` e
            ``"coords"`` oppure di sequenza a due elementi ``(count, coords)``.
        max_rings (int): Numero massimo di anelli gestiti dal modello.
        img_size (int): Lato dell'immagine in pixel per la conversione da coordinate
            normalizzate a coordinate in pixel.

    Returns:
        results (list[dict[str, Any]]): Lista di ``N`` dizionari, ciascuno con:
            - ``pred_count`` (int): Numero di anelli predetto in ``[1, max_rings]``.
            - ``count_probs`` (list[float]): Distribuzione di probabilità sul conteggio.
            - ``all_rings_px`` (list[list[float]]): Tutti i ``max_rings`` candidati
              ``[xc, yc, r]`` espressi in pixel.
            - ``active_rings_px`` (list[list[float]]): Sottoinsieme dei primi
              ``pred_count`` anelli in pixel.

    Raises:
        ValueError: Se il formato di ``raw_outputs`` non è valido, mancano chiavi
            richieste o le shape di ``count`` e ``coords`` sono incompatibili.
    """
    try:
        if isinstance(raw_outputs, dict):
            count_probs_arr = np.asarray(raw_outputs["count"], dtype=np.float32)
            coords_norm_arr = np.asarray(raw_outputs["coords"], dtype=np.float32)
        elif isinstance(raw_outputs, (list, tuple)) and len(raw_outputs) == 2:
            count_probs_arr = np.asarray(raw_outputs[0], dtype=np.float32)
            coords_norm_arr = np.asarray(raw_outputs[1], dtype=np.float32)
        else:
            raise ValueError("Formato di raw_outputs non riconosciuto.")
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "Impossibile estrarre gli output 'count' e 'coords' da raw_outputs."
        ) from exc

    if count_probs_arr.ndim != 2 or count_probs_arr.shape[1] != max_rings:
        raise ValueError(
            f"Shape 'count' attesa (N, {max_rings}), ricevuta {count_probs_arr.shape}."
        )

    n_samples = count_probs_arr.shape[0]
    expected_coords_shape = (n_samples, max_rings, 3)
    try:
        rings_px = coords_norm_arr.reshape(expected_coords_shape) * float(img_size)
    except ValueError as exc:
        raise ValueError(
            f"Impossibile rimodellare 'coords' di shape {coords_norm_arr.shape} "
            f"in {expected_coords_shape}."
        ) from exc

    pred_counts = np.argmax(count_probs_arr, axis=1) + 1
    results: list[dict[str, Any]] = []

    for idx in range(n_samples):
        k = int(pred_counts[idx])
        rings_list = [[float(v) for v in ring] for ring in rings_px[idx]]
        results.append(
            {
                "pred_count": k,
                "count_probs": [float(p) for p in count_probs_arr[idx]],
                "all_rings_px": rings_list,
                "active_rings_px": rings_list[:k],
            }
        )

    return results


def predict_rings(
    images: np.ndarray,
    model_path: str = config.MODEL_PREDICTION_PATH,
    batch_size: int = config.BATCH_SIZE,
    img_size: int = config.IMG_SIZE,
    max_rings: int = config.MAX_RINGS,
    return_timings: bool = False,
) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], dict[str, float]]:
    """Esegue la pipeline completa di inferenza su una singola immagine o un batch.

    Args:
        images (np.ndarray): Immagine singola o batch di immagini in scala di grigi.
        model_path (str): Percorso del file ``.keras`` del modello addestrato.
        batch_size (int): Dimensione del mini-batch per ``model.predict()``.
        img_size (int): Lato dell'immagine quadrata in pixel.
        max_rings (int): Numero massimo di anelli gestiti dal modello.
        return_timings (bool): Se ``True``, restituisce anche un dizionario con i
            tempi delle singole fasi in secondi.

    Returns:
        predictions: Predizioni strutturate in pixel per ciascun evento in input
            (oppure tupla ``(predictions, timings)`` se ``return_timings=True``).
    """
    t0 = time.perf_counter()
    prepared = prepare_input_images(images=images, img_size=img_size)
    t_prepare = time.perf_counter() - t0

    t0 = time.perf_counter()
    trained_model = load_prediction_model(model_path=model_path)
    t_load = time.perf_counter() - t0

    # Warm-up (1 evento) per escludere l'inizializzazione iniziale di TensorFlow/cuDNN
    if len(prepared) > 0:
        _ = trained_model.predict(prepared[:1], batch_size=1, verbose=0)

    # Inferenza pura + formattazione
    t0 = time.perf_counter()
    raw_outputs = trained_model.predict(prepared, batch_size=batch_size, verbose=0)
    t_predict = time.perf_counter() - t0

    t0 = time.perf_counter()
    formatted = format_predictions(
        raw_outputs=raw_outputs,
        max_rings=max_rings,
        img_size=img_size,
    )
    t_format = time.perf_counter() - t0

    if return_timings:
        timings = {
            "prepare_input": t_prepare,
            "load_model": t_load,
            "model_predict": t_predict,
            "format_predictions": t_format,
            "inference_total": t_predict + t_format,
        }
        return formatted, timings

    return formatted


def save_predictions_json(
    predictions: list[dict[str, Any]],
    output_json_path: str ,
) -> str:
    """Serializza le predizioni formattate in un file JSON su disco.

    Args:
        predictions (list[dict[str, Any]]): Lista di predizioni prodotta da
            ``format_predictions`` o ``predict_rings``.
        output_json_path (str): Percorso del file ``.json`` di destinazione.

    Returns:
        output_json_path (str): Percorso del file JSON salvato.
    """
    parent = os.path.dirname(output_json_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(predictions, f, indent=4)

    return output_json_path


def save_predictions_npz(
    predictions: list[dict[str, Any]],
    output_npz_path: str = config.OUTPUT_PREDICTION_NPZ_PATH,
    max_rings: int = config.MAX_RINGS,
) -> str:
    """Esporta le predizioni in un archivio ``.npz`` compatto per analisi numerica.

    Args:
        predictions (list[dict[str, Any]]): Lista non vuota di predizioni prodotta
            da ``format_predictions`` o ``predict_rings``.
        output_npz_path (str): Percorso del file ``.npz`` di destinazione.
        max_rings (int): Numero massimo di anelli per evento.

    Returns:
        output_npz_path (str): Percorso dell'archivio ``.npz`` salvato, contenente
            ``pred_count`` ``(N,)`` ``int32``, ``count_probs`` ``(N, max_rings)``
            ``float32``, ``all_rings_px`` ``(N, max_rings, 3)`` ``float32`` e
            ``active_mask`` ``(N, max_rings)`` ``bool``.

    Raises:
        ValueError: Se ``predictions`` è vuota.
    """
    if not predictions:
        raise ValueError("predictions non può essere vuota.")

    n_events = len(predictions)
    pred_counts = np.zeros((n_events,), dtype=np.int32)
    count_probs = np.zeros((n_events, max_rings), dtype=np.float32)
    all_rings_px = np.zeros((n_events, max_rings, 3), dtype=np.float32)
    active_mask = np.zeros((n_events, max_rings), dtype=bool)

    for idx, item in enumerate(predictions):
        k = int(item["pred_count"])
        pred_counts[idx] = k
        count_probs[idx] = np.asarray(item["count_probs"], dtype=np.float32)
        all_rings_px[idx] = np.asarray(item["all_rings_px"], dtype=np.float32)
        valid_k = min(max(k, 0), max_rings)
        active_mask[idx, :valid_k] = True

    parent = os.path.dirname(output_npz_path)
    if parent:
        os.makedirs(parent, exist_ok=True)

    np.savez(
        output_npz_path,
        pred_count=pred_counts,
        count_probs=count_probs,
        all_rings_px=all_rings_px,
        active_mask=active_mask,
    )
    return output_npz_path


def plot_ring_predictions(
    images: np.ndarray,
    predictions: list[dict[str, Any]],
    output_png_path: str ,
    img_size: int = config.IMG_SIZE,
    max_plots: int = 16,
    ) -> str:
    """Genera e salva una griglia PNG con gli anelli attivi predetti sulle immagini.

    Args:
        images (np.ndarray): Immagine singola o batch di immagini in ingresso.
        predictions (list[dict[str, Any]]): Predizioni corrispondenti a ciascuna
            immagine, ciascuna contenente ``pred_count`` e ``active_rings_px``.
        output_png_path (str): Percorso del file ``.png`` da salvare.
        img_size (int): Lato dell'immagine quadrata in pixel.
        max_plots (int): Numero massimo di eventi da includere nella griglia.

    Returns:
        output_png_path (str): Percorso del file PNG salvato.

    Raises:
        ValueError: Se ``max_plots < 1`` oppure se il numero di immagini differisce
            dal numero di predizioni.
    """
    if max_plots < 1:
        raise ValueError(f"max_plots deve essere >= 1, ricevuto {max_plots}.")

    batch = prepare_input_images(images=images, img_size=img_size)
    if len(batch) != len(predictions):
        raise ValueError(
            f"Immagini ({len(batch)}) e predizioni ({len(predictions)}) hanno lunghezze diverse."
        )

    if len(batch) == 0:
        raise ValueError("Il batch di immagini non può essere vuoto.")

    n_show = min(len(batch), max_plots)
    ncols = min(4, n_show)
    nrows = int(np.ceil(n_show / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(4.0 * ncols, 4.0 * nrows))
    axes_arr = np.atleast_1d(axes).ravel()

    for idx in range(len(axes_arr)):
        ax = axes_arr[idx]
        if idx < n_show:
            ax.imshow(batch[idx, :, :, 0], cmap="gray", origin="lower")
            for xc, yc, radius in predictions[idx]["active_rings_px"]:
                ax.add_patch(
                    plt.Circle((xc, yc), radius, color="red", fill=False, linewidth=1.5)
                )
            ax.set_title(f"Evento #{idx} | Pred: {predictions[idx]['pred_count']}")
        else:
            ax.axis("off")

    plt.tight_layout()
    parent = os.path.dirname(output_png_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    fig.savefig(output_png_path, dpi=200)
    plt.close(fig)
    return output_png_path



def load_images_from_file(
    input_path: str = config.INPUT_DATA_PREDICTION_PATH,
    array_key: str = "images",
    img_size: int = config.IMG_SIZE,
    ) -> np.ndarray:
    """Carica immagini da un file ``.npy`` o ``.npz`` e ne standardizza formato e dtype.

    Legge l'array da disco senza alterare la scala di intensità dei pixel e
    delega a :func:`prepare_input_images` la validazione dimensionale e la
    conversione a batch 4D contiguo in ``np.float32``.

    Args:
        input_path (str): Percorso del file ``.npy`` o ``.npz`` contenente le immagini.
        array_key (str): Chiave dell'array all'interno dell'archivio ``.npz`` (ignorata
            per i file ``.npy``).
        img_size (int): Lato atteso dell'immagine quadrata in pixel.

    Returns:
        prepared (np.ndarray): Array contiguo di forma ``(N, img_size, img_size, 1)``
            e ``dtype`` ``np.float32``, pronto per l'inferenza.

    Raises:
        FileNotFoundError: Se ``input_path`` non esiste su disco.
        KeyError: Se ``array_key`` non è presente nell'archivio ``.npz``.
        ValueError: Se l'estensione non è ``.npy``/``.npz`` oppure l'array non supera
            i controlli di :func:`prepare_input_images`.
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"File di immagini non trovato in '{input_path}'.")

    lower_path = input_path.lower()
    if lower_path.endswith(".npy"):
        raw_arr = np.load(input_path, allow_pickle=False)
    elif lower_path.endswith(".npz"):
        with np.load(input_path, allow_pickle=False) as archive:
            if array_key not in archive:
                raise KeyError(
                    f"Chiave '{array_key}' non trovata in '{input_path}'. "
                    f"Chiavi disponibili: {list(archive.keys())}."
                )
            raw_arr = archive[array_key]
    else:
        raise ValueError(
            f"Formato file non supportato per '{input_path}': attesi '.npy' o '.npz'."
        )
    return prepare_input_images(images=raw_arr, img_size=img_size)



def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Analizza gli argomenti da riga di comando per l'esecuzione di ``predict.py``.

    Configura i parametri di input, modello, batching e destinazione per
    l'archivio numerico ``.npz`` e per gli eventuali export opzionali in
    ``.json`` o ``.png``.

    Args:
        argv (list[str] | None): Lista opzionale di argomenti CLI (utile nei
            test); se ``None``, legge ``sys.argv[1:]``.

    Returns:
        args (argparse.Namespace): Namespace contenente tutti i parametri
            analizzati con i rispettivi valori di default da :mod:`cmepda.config`.
    """
    parser = argparse.ArgumentParser(
        description="Inferenza su immagini per predire conteggio e parametri [xc, yc, r] degli anelli."
    )
    parser.add_argument(
        "--images",
        type=str,
        required=True,
        help="Percorso del file .npy o .npz con le immagini di input.",
    )
    parser.add_argument(
        "--array-key",
        type=str,
        default="images",
        help="Nome dell'array nel file .npz (default: 'images').",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=config.MODEL_PREDICTION_PATH,
        help="Percorso del file .keras del modello addestrato.",
    )
    parser.add_argument(
        "--output-npz",
        type=str,
        default= config.OUTPUT_PREDICTION_NPZ_PATH ,
        help="Percorso del file .npz di output per l'analisi numerica.",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default= None,
        help="Percorso opzionale di un file .json in cui salvare anche le predizioni.",
    )
    parser.add_argument(
        "--output-plot",
        type=str,
        default= None,
        help="Percorso opzionale di un file .png con la griglia degli anelli predetti.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=config.BATCH_SIZE,
        help="Dimensione del batch per l'inferenza.",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=config.IMG_SIZE,
        help="Lato dell'immagine quadrata in pixel.",
    )
    parser.add_argument(
        "--max-rings",
        type=int,
        default=config.MAX_RINGS,
        help="Numero massimo di anelli gestiti dal modello.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> list[dict[str, Any]]:
    """Esegue end-to-end la pipeline di inferenza da CLI e salva i risultati.

    Carica le immagini da disco, esegue :func:`predict_rings`, salva sempre
    l'archivio ``.npz`` per l'analisi numerica e genera opzionalmente il file
    ``.json`` e/o la griglia ``.png`` se richiesti tramite flag.

    Args:
        argv (list[str] | None): Argomenti CLI opzionali passati ai test o a
            :func:`main`; se ``None``, usa ``sys.argv[1:]``.

    Returns:
        predictions (list[dict[str, Any]]): Lista delle predizioni formattate
            in unita di pixel per ciascun evento elaborato.
    """
    args = parse_args(argv)
    images = load_images_from_file(
        input_path=args.images,
        array_key=args.array_key,
        img_size=args.img_size,
    )
    predictions, timings = predict_rings(
        images=images,
        model_path=args.model_path,
        batch_size=args.batch_size,
        img_size=args.img_size,
        max_rings=args.max_rings,
        return_timings=True,
    )
    save_predictions_npz(
        predictions=predictions,
        output_npz_path=args.output_npz,
        max_rings=args.max_rings,
    )

    if args.output_json:
        save_predictions_json(
            predictions=predictions,
            output_json_path=args.output_json,
        )

    if args.output_plot:
        plot_ring_predictions(
            images=images,
            predictions=predictions,
            output_png_path=args.output_plot,
            img_size=args.img_size,
        )
    n_events = len(images)
    inf_total = timings["inference_total"]
    print("\n--- TEMPI INFERENZA RETE NEURALE ---")
    print(f"Eventi elaborati:        {n_events}")
    print(f"Caricamento modello:     {timings['load_model']:.3f} s (una tantum)")
    print(f"Inferenza (predict):     {timings['model_predict']:.3f} s")
    print(f"Formattazione output:    {timings['format_predictions']:.3f} s")
    print(f"Tempo totale inferenza:  {inf_total:.3f} s")
    if n_events > 0:
        print(f"Tempo medio per evento:  {(inf_total / n_events) * 1000:.3f} ms")

    return predictions


if __name__ == "__main__":
    main(sys.argv[1:])
