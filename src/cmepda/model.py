"""Architettura del modello multi-testa in Keras 3 con AddCoords2D e loss mascherata."""

import keras
from keras import layers

from cmepda import config, custom_loss_metric, custom_layers




def build_ring_model(
    img_size: int = config.IMG_SIZE,
    max_rings: int = config.MAX_RINGS,
    max_supported_rings: int = config.MAX_SUPPORTED_RINGS,
    learning_rate: float = config.LEARNING_RATE,
    weight_decay: float = config.WEIGHT_DECAY,
    grad_clip_norm: float = config.GRAD_CLIP_NORM,
    count_loss_weight: float = config.COUNT_LOSS_WEIGHT,
    coords_loss_weight: float = config.COORDS_LOSS_WEIGHT,
    label_smoothing: float = config.LABEL_SMOOTHING,
    l2_shared: float = config.L2_SHARED,
    l2_count: float = config.L2_COUNT,
    l2_coords: float = config.L2_COORDS,
    dropout_count: float = config.DROPOUT_COUNT,
) -> keras.Model:
    """Costruisce e compila la CNN multi-testa per conteggio e coordinate degli anelli.

    L'architettura inserisce ``AddCoords2D`` sull'immagine in ingresso, estrae feature
    tramite blocchi ``Conv2D`` + ``MaxPool2D`` fino a una rappresentazione condivisa, e
    biforca in due teste:

    - ``count``: ``max_rings`` neuroni con ``softmax`` per il conteggio one-hot degli anelli.
    - ``coords``: ``max_rings * 3`` neuroni con attivazione lineare (``activation=None``)
      per predire ``[xc, yc, r]`` normalizzati.

    Args:
        img_size (int): Lato dell'immagine quadrata di ingresso in pixel.
        max_rings (int): Numero massimo di anelli per evento (e numero di classi di conteggio).
        max_supported_rings (int): Limite superiore consentito per ``max_rings`` per evitare
            l'esplosione combinatoria delle permutazioni nella loss.
        learning_rate (float): Learning rate iniziale per l'ottimizzatore ``AdamW``.
        weight_decay (float): Peso del decadimento disaccoppiato dei pesi in ``AdamW``.
        grad_clip_norm (float): Valore massimo di ``clipnorm`` sui gradienti.
        count_loss_weight (float): Peso assegnato alla loss 'count' nella combinazione totale.
        coords_loss_weight (float): Peso assegnato alla loss 'coords' nella combinazione totale.
        label_smoothing (float): Valore di smoothing applicato a ``CategoricalCrossentropy``.
        l2_shared (float): Coefficiente di regolarizzazione L2 per il layer denso condiviso.
        l2_count (float): Coefficiente di regolarizzazione L2 per il ramo di conteggio.
        l2_coords (float): Coefficiente di regolarizzazione L2 per il ramo delle coordinate.
        dropout_count (float): Frazione di dropout applicata sul ramo di conteggio.

    Returns:
        keras.Model: Modello funzionale Keras 3 già compilato con uscite ``'count'`` e ``'coords'``.

    Raises:
        ValueError: Se ``max_rings`` è minore di ``1`` oppure maggiore di ``max_supported_rings``.
    """
    if max_rings < 1 or max_rings > max_supported_rings:
        raise ValueError(
            f"max_rings deve essere compreso tra 1 e {max_supported_rings}, ricevuto {max_rings}."
        )

    inputs = keras.Input(shape=(img_size, img_size, 1), name="immagine_input")
    x = custom_layers.AddCoords2D(name="add_coords_2d")(inputs)

    hidden = layers.Conv2D(32, (5, 5), padding= "same", activation="relu")(x)
    hidden = layers.MaxPool2D((2, 2))(hidden)

    hidden = layers.Conv2D(64, (3, 3), padding="same", activation="relu")(hidden)
    hidden = layers.MaxPool2D((2, 2))(hidden)

    hidden = layers.Conv2D(128, (3, 3), padding="same", activation="relu")(hidden)
    hidden = layers.MaxPool2D((2, 2))(hidden)

    hidden = layers.Conv2D(128, (3, 3), padding="same", activation="relu")(hidden)
    hidden = layers.Conv2D(64, (1, 1), padding="same", activation="relu")(hidden)

    hidden = layers.Flatten()(hidden)
    shared = layers.Dense( 256, activation="relu", kernel_regularizer =keras.regularizers.l2(l2_shared) )(hidden)

    branch_count = layers.Dense( 64, activation ="relu", kernel_regularizer=keras.regularizers.l2(l2_count) )(shared)
    branch_count = layers.Dropout(dropout_count)(branch_count)
    out_count = layers.Dense(max_rings, activation ="softmax", name="count")(branch_count)


    branch_coords = layers.Dense( 128, activation ="relu", kernel_regularizer=keras.regularizers.l2(l2_coords) )(shared)
    out_coords = layers.Dense( max_rings * 3, activation=None, name="coords" )(branch_coords)

    model = keras.Model(
        inputs=inputs,
        outputs={"count": out_count, "coords": out_coords},
        name="RingModel_PermMultiHead",
    )

    model.compile(
        # AdamW aggiorna i pesi per ridurre gli errori e applica separatamente la weight decay, 
        # una piccola riduzione dei pesi che aiuta a evitare l'overfitting e a generalizzare meglio su immagini nuove.
        optimizer=keras.optimizers.AdamW(
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            clipnorm=grad_clip_norm,
        ),
        loss={ # Usa label_smoothing in CategoricalCrossentropy per evitare overconfidence e stabilizzare la loss sul conteggio.
            "count": keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing), 
            "coords": custom_loss_metric.masked_perm_coord_loss,
        },
        loss_weights={
            "count": count_loss_weight,
            "coords": coords_loss_weight,
        },
        metrics={
            "count": "accuracy",
            "coords": custom_loss_metric.masked_perm_coord_mae,
        },
    )
    return model


