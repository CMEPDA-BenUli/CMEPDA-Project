import keras
from keras import layers

from cmepda import custom_loss_metric, custom_layers


def build_ring_model(
    img_size: int = 64,
    max_rings: int = 5,
    max_supported_rings: int = 6,
    learning_rate: float = 4e-4,
    weight_decay: float = 1e-4,
    grad_clip_norm: float = 1.0,
    count_loss_weight: float = 0.0061,
    coords_loss_weight: float = 1.0,
    label_smoothing: float = 0.05,
    l2_shared: float = 1e-5,
    l2_count: float = 5e-4,
    l2_coords: float = 1e-6,
    dropout_count: float = 0.40,
) -> keras.Model:
    if max_rings < 1 or max_rings > max_supported_rings:
        raise ValueError(
            f"max_rings deve essere compreso tra 1 e {max_supported_rings}, ricevuto {max_rings}."
        )

    inputs = keras.Input(shape=(img_size, img_size, 1), name="immagine_input")
    x = custom_layers.AddCoords2D(name="add_coords_2d")(inputs)

    hidden = layers.Conv2D(48, (3, 3), padding="same", activation="relu")(x)
    hidden = layers.Conv2D(48, (3, 3), padding="same", activation="relu")(hidden)
    hidden = layers.MaxPool2D((2, 2))(hidden)

    hidden = layers.Conv2D(96, (3, 3), padding="same", activation="relu")(hidden)
    hidden = layers.MaxPool2D((2, 2))(hidden)

    hidden = layers.Conv2D(160, (3, 3), padding="same", activation="relu")(hidden)
    hidden = layers.Conv2D(160, (3, 3), padding="same", activation="relu")(hidden)
    hidden = layers.Conv2D(64, (1, 1), padding="same", activation="relu")(hidden)

    hidden = layers.Flatten()(hidden)
    shared = layers.Dense(384, activation="relu", kernel_regularizer=keras.regularizers.l2(l2_shared))(hidden)
    shared = layers.Dense(192, activation="relu", kernel_regularizer=keras.regularizers.l2(l2_shared))(shared)
    shared = layers.Dropout(0.1)(shared)

    branch_count = layers.Dense(64, activation="relu", kernel_regularizer=keras.regularizers.l2(l2_count))(shared)
    branch_count = layers.Dropout(dropout_count)(branch_count)
    out_count = layers.Dense(max_rings, activation="softmax", name="count")(branch_count)

    branch_coords = layers.Dense(128, activation="relu", kernel_regularizer=keras.regularizers.l2(l2_coords))(shared)
    branch_coords = layers.Dense(128, activation="relu", kernel_regularizer=keras.regularizers.l2(l2_coords))(branch_coords)
    out_coords = layers.Dense(max_rings * 3, activation=None, name="coords")(branch_coords)

    model = keras.Model(
        inputs=inputs,
        outputs={"count": out_count, "coords": out_coords},
        name="RingModel_PermMultiHead",
    )

    model.compile(
        optimizer=keras.optimizers.AdamW(
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            clipnorm=grad_clip_norm,
        ),
        loss={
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