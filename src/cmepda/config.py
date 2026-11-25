# Parametri fisici e immagine
IMG_SIZE = 64
MAX_RINGS = 3
R_MIN = 8.0
R_MAX = 22.0
SIGMA_R = 0.7
N_DOTS_RANGE = (9, 25)
NOISE_DOTS = 0

# Vincoli geometrici dei cerchi:
# OUT_RING = 0, OUT_CENTER = 0  -> Tutto l'anello dentro la matrice
# OUT_RING = 1, OUT_CENTER = 0 -> Anello può uscire dai bordi, ma il centro resta dentro [0, IMG_SIZE)
# OUT_RING = 1, OUT_CENTER = 1 -> Anche il centro può stare fuori dalla matrice (archi parziali)
OUT_RING = 0
OUT_CENTER = 0
MIN_DOT_OUT = 4

# Parametri dataset
NSAMPLES = 625000
SEED = 123
DATASET_DIR = "dataset"

# Parametri training
BATCH_SIZE = 256
EPOCHS = 50
LEARNING_RATE = 1e-3