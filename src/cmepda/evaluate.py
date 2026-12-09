"""Script di valutazione e visualizzazione per il modello RingModel_PermMultiHead.

Carica il modello dalla cartella configurata in ``config.DIR_MODEL_EVALUATION``
e lo storico delle metriche da ``config.OUTPUT_DIR``.
Valuta le prestazioni sul test set ``test.npz`` mediante abbinamento
invariante alle permutazioni e salva i grafici delle curve di apprendimento
e degli esempi predetti.
"""

from itertools import permutations
import json
import os
import keras
import matplotlib.pyplot as plt
import numpy as np

from cmepda import config, custom_layers, custom_loss_metric


def load_test_data(
    dataset_dir: str = config.DATASET_DIR,
    img_size: int = config.IMG_SIZE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Carica ``test.npz`` da disco e riporta le coordinate target in pixel.

    Args:
        dataset_dir (str): Cartella contenente l'archivio ``test.npz``.
        img_size (int): Lato dell'immagine quadrata in pixel per la denormalizzazione.

    Returns:
        x_test (np.ndarray): Immagini di test di shape ``(N_test, size, size, 1)``.
        y_count_test (np.ndarray): Etichette one-hot del numero di anelli ``(N_test, max_rings)``.
        y_coords_test (np.ndarray): Coordinate reali degli anelli in pixel ``(N_test, max_rings * 3)``.

    Raises:
        FileNotFoundError: Se ``test.npz`` non esiste in ``dataset_dir``.
    """
    test_path = os.path.join(dataset_dir, "test.npz")
    if not os.path.exists(test_path):
        raise FileNotFoundError(
            f"File '{test_path}' non trovato. Esegui prima genera_dati.py."
        )

    with np.load(test_path) as data_test:
        x_test = data_test["x_test"]
        y_count_test = data_test["y_count_test"]
        y_coords_test_norm = data_test["y_coords_test_norm"]

    y_coords_test = y_coords_test_norm * float(img_size)
    return x_test, y_count_test, y_coords_test


def load_trained_model(model_path: str) -> keras.Model:
    """Carica un modello Keras salvato includendo layer, loss e metriche custom.

    Args:
        model_path (str): Percorso del file ``.keras`` da caricare.

    Returns:
        model (keras.Model): Modello Keras pronto per l'inferenza.

    Raises:
        FileNotFoundError: Se ``model_path`` non esiste.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Modello non trovato in '{model_path}'. Esegui prima train.py."
        )

    custom_objects = {
        "AddCoords2D": custom_layers.AddCoords2D,
        "masked_perm_coord_loss": custom_loss_metric.masked_perm_coord_loss,
        "masked_perm_coord_mae": custom_loss_metric.masked_perm_coord_mae,
    }
    return keras.models.load_model(model_path, custom_objects=custom_objects)


def plot_training_history(history_path: str, images_dir: str) -> None:
    """Legge ``history_M.json`` e salva il grafico delle curve di training/validation.

    Args:
        history_path (str): Percorso del file JSON contenente lo storico delle metriche.
        images_dir (str): Cartella in cui salvare l'immagine PNG generata.

    Raises:
        FileNotFoundError: Se ``history_path`` non esiste.
    """
    if not os.path.exists(history_path):
        raise FileNotFoundError(
            f"File history non trovato in '{history_path}'. Esegui prima train.py."
        )

    with open(history_path, "r", encoding="utf-8") as f:
        history = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))

    # 1. Loss delle coordinate (Masked Permutation MSE)
    axes[0].plot(history["val_coords_loss"], label="validation")
    axes[0].plot(history["coords_loss"], label="train")
    axes[0].set_title("Loss Coordinate (Masked Perm MSE)")
    axes[0].set_xlabel("Epoche")
    axes[0].set_yscale("log")
    axes[0].legend()

    # 2. Errore medio in pixel sui cerchi reali (invariante alle permutazioni)
    axes[1].plot(history["val_coords_masked_perm_coord_mae"], label="validation")
    axes[1].plot(history["coords_masked_perm_coord_mae"], label="train")
    axes[1].set_title("MAE Coordinate Reali (pixel)")
    axes[1].set_xlabel("Epoche")
    axes[1].legend()

    # 3. Accuratezza del conteggio anelli (Testa 1)
    axes[2].plot(history["val_count_accuracy"], label="validation")
    axes[2].plot(history["count_accuracy"], label="train")
    axes[2].set_title("Accuratezza Conteggio Anelli")
    axes[2].set_xlabel("Epoche")
    axes[2].legend()

    plt.tight_layout()
    out_path = os.path.join(images_dir, "training_history_M.png")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Grafico history salvato in: {out_path}")


def compute_test_metrics(
    true_counts: np.ndarray,
    pred_counts: np.ndarray,
    y_test_rings: np.ndarray,
    preds_rings: np.ndarray,
) -> dict[str, float]:
    """Calcola accuratezza sul conteggio e MAE sui parametri geometrici con matching minimo.

    Per ciascun evento, trova la permutazione degli anelli predetti che minimizza
    l'errore medio rispetto ai ``k`` anelli reali presenti.

    Args:
        true_counts (np.ndarray): Numero reale di anelli per evento, shape ``(N,)``.
        pred_counts (np.ndarray): Numero predetto di anelli per evento, shape ``(N,)``.
        y_test_rings (np.ndarray): Parametri reali ``[xc, yc, r]`` in pixel, shape ``(N, max_rings, 3)``.
        preds_rings (np.ndarray): Parametri predetti ``[xc, yc, r]`` in pixel, shape ``(N, max_rings, 3)``.

    Returns:
        metrics (dict[str, float]): Dizionario con ``acc_conteggio``, ``mae_centri``,
            ``mae_raggi`` e ``mae_totale``.
    """
    all_diffs = []
    for i in range(len(true_counts)):
        k = int(true_counts[i])
        t_rings = y_test_rings[i, :k]
        p_rings = preds_rings[i, :k]

        best_diff = None
        best_err = np.inf
        for p in permutations(range(k)):
            diff = np.abs(t_rings - p_rings[list(p)])
            err = float(np.mean(diff))
            if err < best_err:
                best_err = err
                best_diff = diff
        all_diffs.append(best_diff)

    all_diffs_arr = np.concatenate(all_diffs, axis=0)

    metrics = {
        "acc_conteggio": float(np.mean(pred_counts == true_counts) * 100.0),
        "mae_centri": float(np.mean(all_diffs_arr[:, :2])),
        "mae_raggi": float(np.mean(all_diffs_arr[:, 2])),
        "mae_totale": float(np.mean(all_diffs_arr)),
    }

    print(f"1. Accuratezza conteggio anelli : {metrics['acc_conteggio']:.2f}%")
    print(f"2. MAE medio centri (xc, yc)    : {metrics['mae_centri']:.2f} px")
    print(f"3. MAE medio raggi (r)          : {metrics['mae_raggi']:.2f} px")
    print(f"   MAE complessivo anelli reali : {metrics['mae_totale']:.2f} px")

    return metrics


def plot_test_predictions(
    x_test: np.ndarray,
    true_counts: np.ndarray,
    pred_counts: np.ndarray,
    y_test_rings: np.ndarray,
    preds_rings: np.ndarray,
    images_dir: str,
) -> None:
    """Genera e salva una griglia 6x5 dei primi 30 eventi di test con anelli veri e predetti.

    Args:
        x_test (np.ndarray): Immagini di test, shape ``(N, size, size, 1)``.
        true_counts (np.ndarray): Numero reale di anelli per evento, shape ``(N,)``.
        pred_counts (np.ndarray): Numero predetto di anelli per evento, shape ``(N,)``.
        y_test_rings (np.ndarray): Parametri reali ``[xc, yc, r]`` in pixel, shape ``(N, max_rings, 3)``.
        preds_rings (np.ndarray): Parametri predetti ``[xc, yc, r]`` in pixel, shape ``(N, max_rings, 3)``.
        images_dir (str): Cartella in cui salvare l'immagine PNG generata.
    """
    fig, axes = plt.subplots(6, 5, figsize=(16, 19))

    for idx, ax in enumerate(axes.flat):
        ax.imshow(x_test[idx, :, :, 0], cmap="gray", origin="lower")

        n_true = int(true_counts[idx])
        for xc, yc, r in y_test_rings[idx][:n_true]:
            ax.add_patch(
                plt.Circle((xc, yc), r, color="lime", fill=False, linestyle="--", linewidth=1.5)
            )

        n_pred = int(pred_counts[idx])
        for xc, yc, r in preds_rings[idx][:n_pred]:
            ax.add_patch(
                plt.Circle((xc, yc), r, color="red", fill=False, linewidth=1.5)
            )

        ax.set_title(f"Test #{idx} | Veri: {n_true}, Pred: {n_pred}")

    plt.tight_layout()
    out_path = os.path.join(images_dir, "test_predictions_M.png")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Griglia predizioni salvata in: {out_path}")

def evaluate(
    output_dir: str = config.OUTPUT_DIR,
    model_dir: str = config.DIR_MODEL_EVALUATION,
    model_filename: str = config.MODEL_TO_EVALUATE,
) -> None:
    """Esegue la valutazione del modello sul test set e salva i grafici.

    Args:
        output_dir (str): Cartella contenente lo storico e destinazione
            dei grafici di valutazione.
        model_dir (str): Cartella contenente il modello da valutare.
        model_filename (str): Nome del modello Keras da caricare.
    """
    images_dir = os.path.join(output_dir, "immagini_M")
    os.makedirs(images_dir, exist_ok=True)

    # 1. Grafico delle curve di training/validation
    history_path = os.path.join(output_dir, "history_M.json")
    plot_training_history(history_path, images_dir)

    # 2. Caricamento dati di test e modello
    x_test, y_count_test, y_coords_test = load_test_data(
        dataset_dir=config.DATASET_DIR,
        img_size=config.IMG_SIZE,
    )

    model_path = os.path.join(model_dir, model_filename)
    ring_model = load_trained_model(model_path)

    # 3. Predizione sul test set e conversione in pixel
    preds = ring_model.predict(x_test, batch_size=config.BATCH_SIZE)

    if preds["coords"].shape[-1] != config.MAX_RINGS * 3:
        raise ValueError(
            f"Modello e configurazione incompatibili: "
            f"il modello prevede {preds['coords'].shape[-1] // 3} anelli, "
            f"ma MAX_RINGS = {config.MAX_RINGS}. "
            f"Modifica MAX_RINGS in config.py."
        )

    pred_counts = np.argmax(preds["count"], axis=1) + 1
    preds_rings = (
        preds["coords"].reshape(-1, config.MAX_RINGS, 3)
        * float(config.IMG_SIZE)
    )

    true_counts = np.argmax(y_count_test, axis=1) + 1
    y_test_rings = y_coords_test.reshape(-1, config.MAX_RINGS, 3)

    # 4. Calcolo metriche e salvataggio griglia eventi
    compute_test_metrics(
        true_counts, pred_counts, y_test_rings, preds_rings
    )
    plot_test_predictions(
        x_test, true_counts, pred_counts,
        y_test_rings, preds_rings, images_dir
    )


if __name__ == "__main__":
    evaluate()