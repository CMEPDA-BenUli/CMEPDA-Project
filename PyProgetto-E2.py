# CMEPDA PROJECT

# 1. Import necessari

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import numpy as np
import keras
from matplotlib import pyplot as plt
from matplotlib.patches import Circle
from keras.layers import Input, Conv2D, MaxPool2D, Flatten, Dense, Dropout, BatchNormalization
from keras.models import Model
from keras.utils import plot_model
import tensorflow as tf
device_name = tf.test.gpu_device_name()
print(device_name)

# 2. Generare immagini con cerchi

np.random.seed(123) # garantisce che ogni volta che riavvio il codice ottengo esattamente gli stessi anelli casuali, il che è utile per poter confrontare reti diversi sugli stessi dati

def background(size=64, noise_dots=0):
    img = np.zeros((size, size, 1), dtype=np.float32)
    if noise_dots > 0: # serve ad aggiungere punti casuali di rumore sullo sfondo
        n = np.random.randint(0, noise_dots + 1)
        nx = np.random.randint(0, size, size=n)
        ny = np.random.randint(0, size, size=n)
        img[ny, nx, 0] = 1.0
    return img # restituisce la matrice vuota o con rumore in cui disegnarci sopra gli anelli

def drawRing(xc, yc, r, n_dots=15, sigma_r=0.7, size=64): # n_dots=numero di punti sull'anello (se non specificato, di default 15), sigma_r=spessore radiale della corona circolare
    img = background(size = size, noise_dots = 0)
    # Campionamento nella corona circolare sottile
    angles = np.random.uniform(0, 2 * np.pi, size=n_dots)
    radii = np.random.normal(loc = r, scale = sigma_r, size = n_dots) #raggi casuali distribuiti gaussianamente con media=r e dev stand=sigma_r
    
    x_pix = np.round(xc + radii * np.cos(angles)).astype(int)
    y_pix = np.round(yc + radii * np.sin(angles)).astype(int)
    
    # Filtra punti dentro la matrice 64x64
    valid = (x_pix >= 0) & (x_pix < size) & (y_pix >= 0) & (y_pix < size) #crea una mask booleana
    img[y_pix[valid], x_pix[valid], 0] = 1.0
    
    return img, xc, yc, r

def genRing(size=64):
    # Parametri casuali (almeno 9 punti come richiesto dall'abstract)
    r = np.random.uniform(8.0, 22.0)
    xc = np.random.uniform(r + 2, size - r - 2)
    yc = np.random.uniform(r + 2, size - r - 2)
    n_dots = np.random.randint(9, 25)
    return drawRing(xc, yc, r, n_dots=n_dots, sigma_r=0.7, size=size)

def genNRings(n_rings, size=64, noise_dots=0):
    img = background(size=size, noise_dots=noise_dots)
    ring_params = [] #raccoglie le triple [xc, yc, r] per ogni anello 
    for _ in range(n_rings):
        r_img, xc, yc, r = genRing(size=size)
        img = np.maximum(img, r_img) # Sovrappone i punti dell'immagine iniziale con quella nuova del ciclo for, senza superare 1.0
        ring_params.append([xc, yc, r])
    
    # Ordiniamo gli anelli per raggio crescente, per evitare ambiguità nell'ordine degli output
    ring_params = sorted(ring_params, key=lambda x: x[2])
    return img, np.array(ring_params)

def genRandomEvent(max_rings=3, size=64, noise_dots=0):
    n_rings = np.random.randint(1, max_rings + 1)
    img, params = genNRings(n_rings=n_rings, size=size, noise_dots=noise_dots)
    padded_params = np.zeros((max_rings, 3), dtype=np.float32) # crea una matrice di tutti zeri con num di righe pari al numero max di anelli possibili (qui fissato a 3) e 3 colonne (ovvero i 3 parametri: xc, yc, r)
    padded_params[:n_rings] = params #inserisce nelle prime n_rings righe i parametri reali degli anelli
    return img, padded_params, n_rings

nsamples = 40000

events = [genRandomEvent(max_rings=3, noise_dots=0) for _ in range(nsamples)]

images = np.array([e[0] for e in events])
targets = np.array([e[1] for e in events])
counts = np.array([e[2] for e in events])

# Normalizzazione dei parametri geometrici
targets_norm = targets.astype(np.float32).copy()

targets_norm[:, :, 0] /= 63.0  # x del centro
targets_norm[:, :, 1] /= 63.0  # y del centro
targets_norm[:, :, 2] /= 63.0  # raggio

print("Shape images:", images.shape)
print("Shape targets:", targets.shape)
print("Shape counts:", counts.shape)

# 3. Divisione dataset in train e validation e normalizzazione

from sklearn.model_selection import train_test_split

# Parametri geometrici normalizzati
targets_flat = targets_norm.reshape(nsamples, 9)

# Numero di cerchi: classificazione one-hot
y_count = keras.utils.to_categorical(
    counts - 1,
    num_classes=3
).astype(np.float32)

# Unione dei parametri geometrici e del numero di cerchi
y_params = np.concatenate(
    [targets_flat, y_count],
    axis=1
).astype(np.float32)


# AGGIUNTA DEI CANALI DELLE COORDINATE (CoordConv)

size = 64

xx, yy = np.meshgrid(
    np.linspace(0, 1, size),
    np.linspace(0, 1, size)
)

coord_channels = np.stack(
    [xx, yy],
    axis=-1
)

coord_channels = np.broadcast_to(
    coord_channels,
    (nsamples, size, size, 2)
)

# Immagine originale + coordinate x e y
images_coord = np.concatenate(
    [images, coord_channels],
    axis=-1
).astype(np.float32)


# Divisione training e test

x_train, x_test, y_params_train, y_params_test, y_count_train, y_count_test = train_test_split(
    images_coord,
    y_params,
    y_count,
    train_size=0.8,
    random_state=42
)


print("Train X:", x_train.shape)
print("Test X:", x_test.shape)
print("Train params:", y_params_train.shape)
print("Train count:", y_count_train.shape)

def masked_mse(y_true, y_pred):

    # Estrazione dei parametri geometrici
    true_params = y_true[:, :9]

    # Estrazione del numero di circonferenze
    count_onehot = y_true[:, 9:12]

    n_rings = (
        tf.argmax(
            count_onehot,
            axis=1,
            output_type=tf.int32
        ) + 1
    )

    # Riporta i parametri alla forma (batch, 3, 3)
    true_params = tf.reshape(true_params, (-1, 3, 3))
    pred_params = tf.reshape(y_pred, (-1, 3, 3))

    # Maschera: considera solo le circonferenze presenti
    mask = tf.sequence_mask(
        n_rings,
        maxlen=3,
        dtype=tf.float32
    )

    mask = tf.expand_dims(mask, axis=-1)

    # Errore quadratico
    squared_error = tf.square(true_params - pred_params)

    masked_error = squared_error * mask

    numerator = tf.reduce_sum(
        masked_error,
        axis=[1, 2]
    )

    denominator = tf.cast(n_rings * 3, tf.float32)

    return numerator / denominator

def RingModel_v4():

    keras.backend.clear_session()

    inputs = keras.Input(shape=(64, 64, 3))

    # Primo blocco convoluzionale
    hidden = Conv2D(
        32, (5, 5),
        activation='relu',
        padding='same'
    )(inputs)

    hidden = MaxPool2D((2, 2))(hidden)

    # Secondo blocco convoluzionale
    hidden = Conv2D(
        64, (3, 3),
        activation='relu',
        padding='same'
    )(hidden)

    hidden = MaxPool2D((2, 2))(hidden)

    # Terzo blocco convoluzionale
    hidden = Conv2D(
        128, (3, 3),
        activation='relu',
        padding='same'
    )(hidden)

    hidden = MaxPool2D((2, 2))(hidden)

    # Quarto blocco convoluzionale
    hidden = Conv2D(
        128, (3, 3),
        activation='relu',
        padding='same'
    )(hidden)

    # Nessun ulteriore MaxPooling

    hidden = Flatten()(hidden)

    hidden = Dense(256, activation='relu')(hidden)

    hidden = Dropout(0.2)(hidden)

    hidden = Dense(128, activation='relu')(hidden)

    # Uscita 1: parametri geometrici
    out_coords = Dense(
        9,
        activation='sigmoid',
        name='params'
    )(hidden)

    # Uscita 2: numero di circonferenze
    out_count = Dense(
        3,
        activation='softmax',
        name='count'
    )(hidden)

    model = Model(
        inputs=inputs,
        outputs={
            'params': out_coords,
            'count': out_count
        },
        name='RingModel_v4'
    )

    model.compile(
        optimizer=keras.optimizers.Adam(
            learning_rate=0.001
        ),

        loss={
            'params': masked_mse,
            'count': 'categorical_crossentropy'
        },

        loss_weights={
            'params': 100.0,
            'count': 1.0
        },

        metrics={
            'count': ['accuracy']
        }
    )

    return model

ring_model = RingModel_v4()

ring_model.summary()

from keras.callbacks import EarlyStopping, ReduceLROnPlateau

early_stop = EarlyStopping(
    monitor='val_loss',
    patience=15,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=5,
    min_lr=1e-6,
    verbose=1
)

print("Forma immagini training:", x_train.shape)
print("Forma target geometrici:", y_params_train.shape)
print("Forma target conteggio:", y_count_train.shape)

print("Input atteso dalla rete:", ring_model.input_shape)

history = ring_model.fit(

    x_train,

    {
        'params': y_params_train,
        'count': y_count_train
    },

    validation_split=0.2,

    epochs=150,

    batch_size=64,

    callbacks=[
        early_stop,
        reduce_lr
    ],

    verbose=1
)

plt.figure(figsize=(12, 5))

plt.plot(
    history.history['loss'],
    label='Training loss'
)

plt.plot(
    history.history['val_loss'],
    label='Validation loss'
)

plt.xlabel('Epoca')
plt.ylabel('Loss')
plt.title('Andamento della loss')

plt.legend()
plt.grid()

plt.show()

predictions = ring_model.predict(x_test)

# Parametri geometrici previsti
pred_params_norm = predictions['params']

# Numero di circonferenze previsto
pred_count = predictions['count']

# Forma (N, 3, 3)
pred_params = pred_params_norm.reshape(-1, 3, 3)

# Denormalizzazione: ritorno ai pixel
pred_params = pred_params * 63.0


# Parametri geometrici reali
true_params = y_params_test[:, :9].reshape(-1, 3, 3)

true_params = true_params * 63.0


# Numero reale di circonferenze
true_count = np.argmax(y_count_test, axis=1) + 1

# Numero previsto di circonferenze
pred_n_rings = np.argmax(pred_count, axis=1) + 1

count_accuracy = np.mean(pred_n_rings == true_count)

print("Accuratezza sul numero di circonferenze:", count_accuracy)

errors = []

for i in range(len(x_test)):

    n = true_count[i]

    error = np.abs(
        true_params[i, :n] - pred_params[i, :n]
    )

    errors.append(error)


errors = np.concatenate(errors, axis=0)

print("Errore medio coordinata x:", np.mean(errors[:, 0]))
print("Errore medio coordinata y:", np.mean(errors[:, 1]))
print("Errore medio raggio:", np.mean(errors[:, 2]))

def show_prediction(index):

    img = x_test[index, :, :, 0]

    real = true_params[index]

    predicted = pred_params[index]

    n_real = true_count[index]

    n_pred = pred_n_rings[index]

    fig, ax = plt.subplots(figsize=(7, 7))

    ax.imshow(img, cmap='gray', origin='upper')

    # Circonferenze reali in verde
    for j in range(n_real):

        xc, yc, r = real[j]

        circle = Circle(
            (xc, yc),
            r,
            fill=False,
            color='lime',
            linewidth=2,
            label='Reale' if j == 0 else None
        )

        ax.add_patch(circle)

        ax.plot(xc, yc, '+', color='lime', markersize=10)


    # Circonferenze previste in rosso
    for j in range(n_pred):

        xc, yc, r = predicted[j]

        circle = Circle(
            (xc, yc),
            r,
            fill=False,
            color='red',
            linestyle='--',
            linewidth=2,
            label='Predetta' if j == 0 else None
        )

        ax.add_patch(circle)

        ax.plot(xc, yc, 'x', color='red', markersize=10)


    ax.set_title(
        f"Reali: {n_real} | Previste: {n_pred}"
    )

    ax.legend()
    ax.set_xlim(0, 63)
    ax.set_ylim(63, 0)
    ax.set_aspect('equal')

    plt.show()

for i in range(5):

    show_prediction(i)

# =====================================================================
# CODICE AGGIUNTO E ADATTATO (senza modificare il codice precedente)
# =====================================================================

fig, axes = plt.subplots(1, 3, figsize=(16, 4))

# 1. Loss delle coordinate (Masked MSE) -> nel tuo modello l'uscita si chiama 'params'
axes[0].plot(history.history["val_params_loss"], label='validation')
axes[0].plot(history.history["params_loss"], label='train')
axes[0].set_title("Loss Coordinate (Masked MSE)")
axes[0].set_xlabel("Epoche")
axes[0].set_ylabel("Loss")
axes[0].set_yscale('log')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# 2. Loss del conteggio anelli (al posto della MAE non definita nel compile originale)
axes[1].plot(history.history["val_count_loss"], label='validation')
axes[1].plot(history.history["count_loss"], label='train')
axes[1].set_title("Loss Conteggio Anelli (CrossEntropy)")
axes[1].set_xlabel("Epoche")
axes[1].set_ylabel("Loss")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

# 3. Accuratezza del conteggio anelli
axes[2].plot(history.history["val_count_accuracy"], label='validation')
axes[2].plot(history.history["count_accuracy"], label='train')
axes[2].set_title("Accuratezza Conteggio Anelli")
axes[2].set_xlabel("Epoche")
axes[2].set_ylabel("Accuracy")
axes[2].legend()
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.tight_layout()
plt.savefig("metriche_training.png", dpi=150)
plt.close()

# 1. Predizione sul test set (riutilizza le variabili e la normalizzazione * 63.0 del codice sopra)
preds = ring_model.predict(x_test)

pred_counts = np.argmax(preds['count'], axis=1) + 1          # Numero anelli predetto: 1, 2 o 3
preds_rings = preds['params'].reshape(-1, 3, 3) * 63.0       # Coordinate predette in pixel (N_test, 3, 3)

true_counts = np.argmax(y_count_test, axis=1) + 1            # Numero anelli vero: 1, 2 o 3
y_test_rings = y_params_test[:, :9].reshape(-1, 3, 3) * 63.0 # Coordinate vere in pixel (N_test, 3, 3)

# 2. Metriche riassuntive su tutto il Test Set
acc_conteggio = np.mean(pred_counts == true_counts) * 100
mask_test = (y_test_rings[:, :, 2:3] > 0)
mae_reali = np.sum(np.abs(y_test_rings - preds_rings) * mask_test) / (np.sum(mask_test) * 3)

print(f"Accuratezza conteggio anelli (Test Set): {acc_conteggio:.2f}%")
print(f"MAE medio solo sugli anelli reali (Test Set): {mae_reali:.2f} px")

# 3. Grafico dei primi 3 eventi di test (0, 1, 2)
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for idx, ax in enumerate(axes):
    ax.imshow(x_test[idx, :, :, 0], cmap='gray', origin='upper')

    # Cerchi VERI in verde tratteggiato
    n_true = true_counts[idx]
    for xc, yc, r in y_test_rings[idx][:n_true]:
        c_true = plt.Circle((xc, yc), r, color='lime', fill=False, linestyle='--', linewidth=1.5)
        ax.add_patch(c_true)

    # Cerchi PREDETTI in rosso continuo
    n_pred = pred_counts[idx]
    for xc, yc, r in preds_rings[idx][:n_pred]:
        c_pred = plt.Circle((xc, yc), r, color='red', fill=False, linewidth=1.5)
        ax.add_patch(c_pred)

    ax.set_title(f"Test #{idx} | Veri: {n_true}, Pred: {n_pred}")
    ax.set_xlim(0, 63)
    ax.set_ylim(63, 0)
    ax.set_aspect('equal')

plt.tight_layout()
plt.tight_layout()
plt.savefig("predizioni_test.png", dpi=150)
plt.close()