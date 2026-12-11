"""Parametri globali di configurazione per dataset, training, valutazione e ricostruzione GPU."""
# Parametri fisici e immagine
IMG_SIZE = 64
MAX_RINGS = 3
R_MIN = 9.0
R_MAX = 22.0
SIGMA_R = 0.7
N_DOTS_RANGE = (9, 25)
NOISE_DOTS = 5

# Vincoli geometrici dei cerchi:
# OUT_RING = 0, OUT_CENTER = 0  -> Tutto l'anello dentro la matrice
# OUT_RING = 1, OUT_CENTER = 0 -> Anello può uscire dai bordi, ma il centro resta dentro [0, IMG_SIZE)
# OUT_RING = 1, OUT_CENTER = 1 -> Anche il centro può stare fuori dalla matrice (archi parziali)
OUT_RING = 0
OUT_CENTER = 0
MIN_DOT_OUT = 5

# Parametri dataset
NSAMPLES = 100_000
SEED = 123
DATASET_DIR = "dataset"

# cartella output training 
OUTPUT_DIR = "risultati_M"


#cartella modello evaluation dati test da valutare presi da DATASET_DIR mettere la stessa cartella output del training
# se si vuole valutare modello appena addestrato

# DIR_MODEL_EVALUATION = OUTPUT_DIR
# MODEL_TO_EVALUATE = "ring_model_M_best.keras"

DIR_MODEL_EVALUATION = "models"
MODEL_TO_EVALUATE = "ring_model_3c_0.keras"
EVALUATE_OUTPUT_DIR = "evaluation_dir"


# Parametri training
BATCH_SIZE = 128
EPOCHS = 150
MAX_SUPPORTED_RINGS = 6
REDUCE_LR_PATIENCE = 6
EARLYSTOPP_PATIENCE = 20

MONITOR = "val_coords_loss"

LEARNING_RATE = 4e-4
WEIGHT_DECAY = 1e-4
GRAD_CLIP_NORM = 1.0

COUNT_LOSS_WEIGHT = 0.0061
COORDS_LOSS_WEIGHT = 1.0
LABEL_SMOOTHING = 0.05

L2_SHARED = 1e-5
L2_COUNT = 5e-4
L2_COORDS = 1e-6
DROPOUT_COUNT = 0.40
DROPOUT_SHARED = 0.1

# Parametri predizioni
INPUT_DATA_PREDICTION_PATH = "dati_da_predirre"
MODEL_PREDICTION_PATH = "models/ring_model_3c_3.keras"
OUTPUT_PREDICTION_NPZ_PATH = "predizioni_npz"

# parametri Fine tuning 
MODEL_TUNING_PATH = "models/ring_model_3c_0.keras"
FINE_TUNING_CHECKPOINT_PATH = "fine_tuned/fine_tuned_best.keras"
FINE_TUNING_OUTPUT_MODEL_PATH = "fine_tuned/fine_tuned_model.keras"
FINE_TUNING_TRAIN_DATA_PATH = "dataset/train.npz"
FINE_TUNING_VAL_DATA_PATH = "dataset/val.npz"

FINE_TUNING_LR = 1e-5
FINE_TUNING_MIN_LR = 1e-7
FINE_TUNING_COORD_LOSS_WEIGHT = 1.0
FINE_TUNING_COUNT_LOSS_WEIGHT = 0.0061
FINE_TUNING_BATCH_SIZE = 32
FINE_TUNING_EPOCHS = 40
FINE_TUNING_PATIENCE = 8
FINE_TUNING_MONITOR = "val_coords_loss"
FINE_TUNING_MODE = "min"
FINE_TUNING_SHUFFLE_BUFFER = 10_000
# Chiavi degli archivi NPZ per il fine-tuning
# I nomi devono corrispondere a quelli utilizzati in np.savez().
FINE_TUNING_NPZ_KEYS = {
    "train": {
        "images": "x_train",
        "count": "y_count_train",
        "coords": "y_coords_train_norm",
    },
    "val": {
        "images": "x_val",
        "count": "y_count_val",
        "coords": "y_coords_val_norm",
    },
}



# parametri per metodo histogram 
OUTPUT_DIR_HISTOGRAM = "out_put_di_histogram"
HIST_BIN_SIZE = 1
HIST_THRESHOLD = 3
HIST_GRID_STEP = 0.75
BLOCK_SIZE = 512          # numero di thread CUDA per blocco (deve essere multiplo di 32)
HIST_PEEL_TOL = 1.5
HIST_MIN_HITS = 4
HIST_BATCH_SIZE = 32

