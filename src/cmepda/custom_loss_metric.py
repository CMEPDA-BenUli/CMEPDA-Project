"""Loss e metriche mascherate e invarianti alle permutazioni per cerchi con numero massimo MAX_RINGS di anelli.

Maschera: la loss confronta le predizioni con i cerchi reali presenti (terzo parametro
maggiore di zero) ignorando gli slot vuoti.
Permutazioni: trova le permutazioni permesse dal numero di cerchi reali, calcola la loss con tutte
prendendo il minimo, permettendo alla NN di non essere penalizzata dall'ordine dei cerchi predetti.
"""

import itertools
from keras import ops

from cmepda import config


def _build_perm_metadata(max_rings: int = config.MAX_RINGS):
    """Genera le permutazioni degli indici e la soglia minima di cerchi attivi.

    Per ciascuna delle max_rings! permutazioni possibili degli indici
    0 .. max_rings - 1, calcola quanti cerchi reali devono essere presenti
    (min_active) affinché quella permutazione sia lecita. Se una permutazione
    sposta un elemento in una posizione idx (0-based), servono almeno
    idx + 1 cerchi attivi; per la permutazione identità il minimo è 1.0.

    Args:
        max_rings: Numero massimo di cerchi/anelli gestiti dal modello. Deve
            essere un intero positivo.

    Returns:
        Tupla (perm_indices, min_active) dove:
            - perm_indices è un tensore intero di forma (num_perms, max_rings)
              con tutte le permutazioni degli indici;
            - min_active è un tensore float32 di forma (num_perms,)
              con il numero minimo di cerchi attivi richiesto da ciascuna
              permutazione.
    """
    perms = list(itertools.permutations(range(max_rings)))
    min_active_list = []
    for perm in perms:
        moved_positions = [idx + 1 for idx, val in enumerate(perm) if val != idx]
        min_active_list.append(float(max(moved_positions)) if moved_positions else 1.0)

    perm_indices = ops.convert_to_tensor(perms, dtype="int32")
    min_active = ops.convert_to_tensor(min_active_list, dtype="float32")
    return perm_indices, min_active


_PERM_INDICES, _MIN_ACTIVE = _build_perm_metadata(config.MAX_RINGS)


def _masked_perm_error(y_true, y_pred, error_fn):
    """Calcola l'errore medio mascherato e invariante alle permutazioni.

    Helper comune che applica la funzione di errore element-wise `error_fn`
    su tutte le permutazioni compatibili con il numero di cerchi attivi del
    campione, restituendo la media sul batch dell'allineamento a costo minimo.

    Args:
        y_true: Tensore target di forma (batch, MAX_RINGS * 3).
        y_pred: Tensore predetto con la stessa forma di y_true.
        error_fn: Operazione Keras element-wise (es. `ops.square` o `ops.abs`).

    Returns:
        Tensore scalare float32 con la media sul batch del minimo errore.
    """
    y_t = ops.cast(ops.reshape(y_true, (-1, config.MAX_RINGS, 3)), "float32")
    y_p = ops.cast(ops.reshape(y_pred, (-1, config.MAX_RINGS, 3)), "float32")

    mask = ops.cast(y_t[:, :, 2:3] > 0.0, "float32")
    n_active = ops.sum(mask[:, :, 0], axis=1)
    denom = n_active * 3.0 + 1e-7

    y_p_perms = ops.take(y_p, _PERM_INDICES, axis=1)
    diff = error_fn(y_t[:, None, :, :] - y_p_perms) * mask[:, None, :, :]
    err = ops.sum(diff, axis=[2, 3]) / denom[:, None]

    valid = n_active[:, None] >= _MIN_ACTIVE[None, :]
    err = ops.where(valid, err, 1e9)
    return ops.mean(ops.min(err, axis=1))


def masked_perm_coord_loss(y_true, y_pred):
    """Calcola l'MSE mascherato e invariante alle permutazioni fino a MAX_RINGS.

    Riorganizza y_true e y_pred in (batch, MAX_RINGS, 3), costruisce la
    maschera dai cerchi reali (terzo parametro > 0.0), calcola in parallelo
    l'errore quadratico medio mascherato su tutte le MAX_RINGS! permutazioni
    delle predizioni, esclude le permutazioni non compatibili con il numero di
    cerchi reali del campione e restituisce la media sul batch del minimo errore.

    Args:
        y_true: Tensore target di forma (batch, MAX_RINGS * 3).
            Il terzo valore di ogni cerchio (indice 2)
            determina se il cerchio è attivo (> 0.0) o mascherato (<= 0.0).
        y_pred: Tensore predetto con la stessa forma di y_true.

    Returns:
        Tensore scalare float32 con la loss MSE media sul batch, calcolata
        solo sui cerchi attivi e sull'allineamento a costo minimo.
    """
    return _masked_perm_error(y_true, y_pred, ops.square)


def masked_perm_coord_mae(y_true, y_pred):
    """Calcola il MAE in pixel mascherato e invariante alle permutazioni fino a MAX_RINGS.

    Riorganizza y_true e y_pred in (batch, MAX_RINGS, 3), ricava la maschera dei
    cerchi reali (terzo parametro > 0.0), calcola in parallelo l'errore assoluto
    medio mascherato su tutte le MAX_RINGS! permutazioni delle predizioni, blocca
    con penalità 1e9 le permutazioni che usano slot oltre n_active e converte il
    risultato in pixel moltiplicando per config.IMG_SIZE.

    Args:
        y_true: Tensore target di forma (batch, MAX_RINGS * 3).
            Il terzo valore di ogni cerchio (indice 2) determina se il cerchio
            è attivo (> 0.0) o mascherato (<= 0.0).
        y_pred: Tensore predetto con la stessa forma di y_true.

    Returns:
        Tensore scalare float32 con il MAE medio sul batch espresso in pixel.
    """
    return _masked_perm_error(y_true, y_pred, ops.abs) * config.IMG_SIZE
