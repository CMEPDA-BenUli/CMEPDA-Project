"""Layer custom per aggiungere a ogni immagine di un batch una doppia griglia assi x e y."""

import keras
import tensorflow as tf


class AddCoords2D(keras.layers.Layer):
    """Aggiunge dinamicamente due canali di coordinate normalizzate (X, Y) in [0, 1].

    Calcola le coordinate direttamente dentro il modello Keras 3 durante
    l'esecuzione, così non devi precalcolarle o salvarle nei dati di input e
    puoi partire da immagini a un solo canale.

    Input shape:
        Tensore 4D ``(batch_size, height, width, channels)``.

    Output shape:
        Tensore 4D ``(batch_size, height, width, channels + 2)``, dove gli ultimi
        due canali contengono rispettivamente la coordinata orizzontale ``X``
        (colonne, da 0.0 a 1.0) e verticale ``Y`` (righe, da 0.0 a 1.0).
    """
    def call(self, inputs: tf.Tensor, training=None) -> tf.Tensor:
        """Genera le griglie (X, Y) in [0, 1] a float32 e le concatena sull'ultimo asse.

        Args:
            inputs: Tensore 4D di forma ``(batch_size, height, width, channels)``
                contenente i dati di input.
            training: Flag booleano opzionale per la modalità di addestramento;
                non influisce sul calcolo delle coordinate.

        Returns:
            Tensore 4D di forma ``(batch_size, height, width, channels + 2)`` con
            ``dtype`` ``tf.float32``.
        """
        del training
        batch_size = tf.shape(inputs)[0]
        h, w = tf.shape(inputs)[1], tf.shape(inputs)[2]

        # Griglie lineari normalizzate in [0, 1] lungo larghezza (X) e altezza (Y)
        x_grid = tf.linspace(0.0, 1.0, w)
        y_grid = tf.linspace(0.0, 1.0, h)
        grid_x, grid_y = tf.meshgrid(x_grid, y_grid)

        # Espande sul batch e forza float32 per le coordinate e per l'uscita
        coords = tf.stack([grid_x, grid_y], axis=-1)
        coords = tf.expand_dims(coords, axis=0)
        coords = tf.tile(coords, [batch_size, 1, 1, 1])
        coords = tf.cast(coords, tf.float32)

        inputs_f32 = tf.cast(inputs, tf.float32)
        return tf.concat([inputs_f32, coords], axis=-1)


    def compute_output_shape(self, input_shape: tuple) -> tuple:
        """Calcola la shape di uscita aggiungendo i due canali di coordinate.

        Args:
            input_shape: Tupla o ``TensorShape`` con forma di input
                ``(batch_size, height, width, channels)``.

        Returns:
            Tupla con forma ``(batch_size, height, width, channels + 2)``,
            mantenendo ``None`` per eventuali dimensioni non note staticamente.
        """
        channels = input_shape[-1]
        out_channels = channels + 2 if channels is not None else None
        return (input_shape[0], input_shape[1], input_shape[2], out_channels)

    def get_config(self) -> dict:
        """Restituisce il dizionario di configurazione per la serializzazione Keras.

        Returns:
            Dizionario contenente la configurazione base ereditata da
            ``keras.layers.Layer``.
        """
        return super().get_config()