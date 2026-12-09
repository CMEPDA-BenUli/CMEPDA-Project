"""
Implementazione GPU del metodo Histogram per l'individuazione di circonferenze in batch di immagini mediante peeling iterativo.
L'algoritmo elabora parallelamente le immagini sulla GPU, individuando progressivamente i cerchi e rimuovendo gli hit associati.
I contatori ``HIST_PROFILE`` registrano i tempi delle singole fasi di elaborazione, consentendo di analizzare le prestazioni e confrontare implementazioni diverse.

Pipeline per ogni batch:
    1. Estrazione e concatenazione degli hit (CPU).
    2. Calcolo degli istogrammi per tutte le coppie immagine-centro (GPU).
    3. Individuazione dei massimi locali/plateau e calcolo dei punteggi (GPU).
    4. Riduzione parallela al miglior cerchio per ogni immagine (GPU).
    5. Rimozione degli hit associati al cerchio scelto (GPU).
    6. Copia alla CPU delle sole predizioni finali.

Per selezionare il miglior cerchio candidato si utilizza uno score che combina::

    score = weighted_hits + 1.5 * votes + 0.5 * n_octants

Dove:
    - ``weighted_hits``: peso maggiore quanto più gli hit sono vicini al raggio;
    - ``votes``: numero di voti nel bin dell'istogramma;
    - ``n_octants``: numero di ottanti distinti occupati dagli hit (si dà maggiore peso ai cerchi con maggiore distribuzione angolare).

Vengono scartati i candidati con meno di ``min_hits`` o con hit concentrati in un solo ottante.

Il cerchio con score maggiore viene selezionato e i suoi hit rimossi per il peeling iterativo.

Osservazioni:
    - ``BLOCK_SIZE`` deve essere una potenza di due, al massimo 1024.
"""

from __future__ import annotations

import time
from typing import Dict

import numpy as np
import pycuda.autoinit  # Crea il contesto CUDA una sola volta.
import pycuda.driver as cuda
from pycuda.compiler import SourceModule
from cmepda import config


HIST_PROFILE = {  # Contatore per misurare i tempi delle singole fasi della pipeline
    "prepare_hits": 0.0,
    "transfer_data": 0.0,
    "allocate_buffers": 0.0,
    "cuda_histogram": 0.0,
    "find_peaks_and_score": 0.0,
    "select_candidate": 0.0,
    "remove_hits": 0.0,
    "retrieve_predictions": 0.0,
}

def build_center_grid(
        img_size: int = config.IMG_SIZE,
        r_max: float = config.R_MAX,
        out_center: bool = config.OUT_CENTER,
        grid_step: float = config.HIST_GRID_STEP
    ) -> np.ndarray:
    """
    Genera la griglia dei centri candidati utilizzata
    per la ricerca delle circonferenze.

    La griglia contiene tutte le possibili coordinate (x, y)
    dei centri da analizzare.

    Args:
        img_size (int):
            Dimensione dell'immagine quadrata.

        r_max (float):
            Raggio massimo delle circonferenze ricercate.

        out_center (bool):
            Se True, estende la griglia oltre i bordi
            dell'immagine di un margine pari a r_max.

            Questo permette di individuare circonferenze
            il cui centro si trova fuori dall'immagine.

        grid_step (float):
            Distanza tra due coordinate consecutive
            della griglia.

    Returns:
        np.ndarray:
            Array float32 di forma (N, 2), contenente
            le coordinate dei centri candidati nel formato:

                (x, y)
    """

    # Margine aggiuntivo per consentire centri esterni.
    margin = r_max if out_center else 0

    # Genera le coordinate possibili.
    coords = np.arange(
        -margin,
        img_size + margin,
        grid_step
    )

    # Costruisce tutte le combinazioni (x, y).
    xx, yy = np.meshgrid(coords, coords)

    # Restituisce una matrice di forma (N, 2).
    centers = np.column_stack(
        (xx.ravel(), yy.ravel())
    ).astype(np.float32)

    return centers


class HistogramCudaKernels:
    """
    Contenitore dei kernel CUDA C compilati tramite PyCUDA (``SourceModule``)
    per la ricostruzione iterativa delle circonferenze su GPU.

    I quattro kernel vengono eseguiti in cascata ad ogni iterazione
    del ciclo di *peeling* sull'intero batch di immagini:

    1. ``distance_histogram_batch`` — **Costruzione degli istogrammi radiali**:
       Ogni thread elabora una coppia ``(immagine, centro_candidato)``,
       calcola la distanza euclidea dagli hit ancora attivi e accumula
       i voti nei corrispondenti bin radiali.

       - *Input*: ``hits``, ``hit_offsets``, ``active_hits``, ``centers``, ``alive``,
         ``batch_size``, ``n_centers``, ``n_bins``, ``bin_size``, ``r_min``, ``r_max``.
       - *Output*: ``hist`` (tensore ``[batch_size, n_centers, n_bins]``).

    2. ``find_peaks_and_score_batch`` — **Riconoscimento picchi e scoring**:
       Ogni thread valuta un candidato ``(immagine, centro, bin)``:

       - filtra i massimi locali stretti sopra ``threshold`` (selezionando
         il bin centrale in caso di plateau);
       - calcola il supporto geometrico continuo (``weighted_hits``) pesando
         ogni hit entro ``tolerance`` in modo quadratico inverso rispetto
         all'errore radiale;
       - verifica la distribuzione angolare sugli 8 ottanti tramite bitmask
         e istruzione hardware ``__popc()``, scartando candidati con meno di
         ``min_hits`` o confinati in un solo ottante (``n_octants < 2``).

       - *Input*: ``hits``, ``hit_offsets``, ``active_hits``, ``centers``, ``hist``,
         ``alive``, ``batch_size``, ``n_centers``, ``n_bins``, ``threshold``,
         ``min_hits``, ``bin_size``, ``r_min``, ``tolerance``.
       - *Output*: ``candidate_scores`` (array ``[batch_size, n_centers, n_bins]``).

    3. ``select_best_rings_batch`` — **Riduzione parallela del miglior candidato**:
       Un blocco CUDA per immagine esegue una riduzione ad albero in
       *shared memory* (``shared_scores``, ``shared_indices``) per selezionare
       il cerchio con punteggio massimo (a parità di score vince l'indice minore).
       Se non esistono candidati validi, azzera ``alive[image_idx]`` terminando
       il peeling per quell'immagine.

       - *Input*: ``candidate_scores``, ``hist``, ``centers``, ``n_centers``,
         ``n_bins``, ``max_rings``, ``iteration``, ``bin_size``, ``r_min``.
       - *Input/Output*: ``alive``, ``selected_valid``, ``predictions``.

    4. ``remove_circle_hits_batch`` — **Rimozione degli hit (peeling)**:
       Griglia CUDA 2D ``(hit, immagine)`` che disattiva (``active_hits[p] = 0``)
       tutti i punti entro ``tolerance`` dal cerchio appena estratto.

       - *Input*: ``hits``, ``hit_offsets``, ``selected_valid``, ``predictions``,
         ``max_rings``, ``iteration``, ``tolerance``.
       - *Input/Output*: ``active_hits``.

    Attributes:
        SOURCE (str):
            Codice sorgente CUDA C passato a ``pycuda.compiler.SourceModule``.
    """

    SOURCE = r"""
#include <math.h>
#include <float.h>
#include <limits.h>

// 1. CALCOLO DEGLI ISTOGRAMMI PER TUTTE LE IMMAGINI DEL BATCH

/**
 * @brief Calcola in parallelo gli istogrammi delle distanze radiali per un batch di immagini.
 *
 * @param[in]  hits        Coordinate 2D concatenate degli hit: [x0, y0, x1, y1, ...].
 * @param[in]  hit_offsets Indici di inizio/fine degli hit per ciascuna immagine.
 * @param[in]  active_hits Maschera binaria degli hit (1 = attivo, 0 = rimosso).
 * @param[in]  centers     Coordinate 2D della griglia dei centri candidati (cx, cy).
 * @param[out] hist        Istogrammi radiali appiattiti [batch_size, n_centers, n_bins].
 * @param[in]  alive       Maschera binaria delle immagini ancora attive nel peeling.
 * @param[in]  batch_size  Numero di immagini nel batch corrente.
 * @param[in]  n_centers   Numero totale di centri candidati nella griglia.
 * @param[in]  n_bins      Numero di bin radiali per istogramma.
 * @param[in]  bin_size    Larghezza in pixel di un singolo bin radiale.
 * @param[in]  r_min       Raggio minimo considerato (in pixel).
 * @param[in]  r_max       Raggio massimo considerato (in pixel).
 */
__global__ void distance_histogram_batch(
    const float *hits,           // Coordinate concatenate: x0,y0,x1,y1,...
    const int *hit_offsets,      // Inizio/fine degli hit di ogni immagine
    const int *active_hits,      // 1 = hit ancora attivo, 0 = hit rimosso
    const float *centers,        // Griglia dei centri candidati (x,y)
    int *hist,                   // Istogrammi: [batch, centro, bin]
    const int *alive,            // 1 = immagine ancora da elaborare
    int batch_size,
    int n_centers,
    int n_bins,
    float bin_size,
    float r_min,
    float r_max
) {
    // Un thread elabora una coppia (immagine, centro candidato).
    int index = blockIdx.x * blockDim.x + threadIdx.x;          // Indice globale del thread
    int total = batch_size * n_centers;                         

    if (index >= total) return;                                 

    int image_idx = index / n_centers;
    int center_idx = index % n_centers;

    // Le immagini che hanno già terminato il peeling non vengono elaborate.
    if (alive[image_idx] == 0) return;

    float cx = centers[2 * center_idx];
    float cy = centers[2 * center_idx + 1];

    // Gli offset sono espressi in numero di hit, non in numero di float.
    int hit_start = hit_offsets[image_idx];
    int hit_end = hit_offsets[image_idx + 1];

    // Ogni thread scrive in una riga di istogramma indipendente.
    int hist_start = index * n_bins;

    for (int p = hit_start; p < hit_end; ++p) {
        if (active_hits[p] == 0) continue;

        float x = hits[2 * p];
        float y = hits[2 * p + 1];

        float dx = x - cx;
        float dy = y - cy;
        float radius = sqrtf(dx * dx + dy * dy);

        if (radius >= r_min && radius <= r_max) {
            int bin = (int)((radius - r_min) / bin_size);

            if (bin >= 0 && bin < n_bins) {
                hist[hist_start + bin]++;
            }
        }
    }
}

// 2. RICONOSCIMENTO PICCHI/PLATEAU E PUNTEGGIO DEI CANDIDATI

/**
 * @brief Individua i picchi locali negli istogrammi e assegna uno score ai cerchi candidati.
 *
 * @param[in]  hits             Coordinate 2D concatenate degli hit: [x0, y0, x1, y1, ...].
 * @param[in]  hit_offsets      Indici di inizio/fine degli hit per ciascuna immagine.
 * @param[in]  active_hits      Maschera binaria degli hit ancora attivi (1 = attivo).
 * @param[in]  centers          Coordinate 2D della griglia dei centri candidati.
 * @param[in]  hist             Istogrammi radiali [batch_size, n_centers, n_bins].
 * @param[out] candidate_scores Score dei candidati [batch_size, n_centers, n_bins] (-INFINITY se scartati).
 * @param[in]  alive            Maschera binaria delle immagini ancora attive nel peeling.
 * @param[in]  batch_size       Numero di immagini nel batch.
 * @param[in]  n_centers        Numero di centri candidati nella griglia.
 * @param[in]  n_bins           Numero di bin radiali per istogramma.
 * @param[in]  threshold        Soglia minima di voti nel bin centrale del picco.
 * @param[in]  min_hits         Numero minimo di hit geometricamente compatibili richiesti.
 * @param[in]  bin_size         Larghezza in pixel di un bin radiale.
 * @param[in]  r_min            Raggio minimo considerato (in pixel).
 * @param[in]  tolerance        Tolleranza radiale massima (in pixel) per associare un hit.
 */
__global__ void find_peaks_and_score_batch(
    const float *hits,
    const int *hit_offsets,
    const int *active_hits,
    const float *centers,
    const int *hist,
    float *candidate_scores,
    const int *alive,
    int batch_size,
    int n_centers,
    int n_bins,
    int threshold,
    int min_hits,
    float bin_size,
    float r_min,
    float tolerance
) {
    // Un thread esamina una possibile posizione (centro, bin) di una immagine.
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    int candidates_per_image = n_centers * n_bins;
    int total_candidates = batch_size * candidates_per_image;

    if (index >= total_candidates) return;

    // Inizialmente il candidato è considerato non valido.
    // Ogni thread scrive sempre il proprio elemento dell'array.
    candidate_scores[index] = -INFINITY;

    int image_idx = index / candidates_per_image;
    if (alive[image_idx] == 0) return;

    int local_index = index % candidates_per_image;
    int center_idx = local_index / n_bins;
    int bin_idx = local_index % n_bins;

    int hist_start = (image_idx * n_centers + center_idx) * n_bins;   // Inizio dell'istogramma per questa immagine e centro
    int value = hist[hist_start + bin_idx];                           // valore istogramma di bin di certo centro e certa immagine                   

    // La soglia viene applicata al numero di voti del bin.
    if (value < threshold) return;

    // --------------------------------------------------------------------------
    // Gestione dei plateau.
    // Si ricostruiscono gli estremi del plateau che contiene bin_idx.
    // restituisce il bin centrale, usando la divisione intera (start + end) / 2
    // (per plateau pari sceglie il centro a sinistra.)
    // --------------------------------------------------------------------------
    int plateau_start = bin_idx;
    int plateau_end = bin_idx;

    while (plateau_start > 0 &&
           hist[hist_start + plateau_start - 1] == value) {
        --plateau_start;
    }

    while (plateau_end < n_bins - 1 &&
           hist[hist_start + plateau_end + 1] == value) {
        ++plateau_end;
    }

    int plateau_center = (plateau_start + plateau_end) / 2;

    // Viene valutato un solo bin per plateau: quello centrale.
    if (bin_idx != plateau_center) return;

    // Ai bordi dell'istogramma il valore esterno è -1. I conteggi dell'istogramma sono sempre >= 0.
    int left_value = -1;
    int right_value = -1;

    if (plateau_start > 0) {
        left_value = hist[hist_start + plateau_start - 1];
    }

    if (plateau_end < n_bins - 1) {
        right_value = hist[hist_start + plateau_end + 1];
    }

    // Massimo locale stretto: deve superare entrambi i plateau adiacenti.
    if (!(value > left_value && value > right_value)) return;


    // ---------------------------------------------------------------------
    // Calcolo del supporto geometrico del candidato.
    // Si considerano solo gli hit ancora attivi e con errore radiale <= tol.
    // - peso quadratico liscio in funzione dell'errore radiale;
    // - bitmask sugli 8 ottanti per penalizzare gli archi troppo stretti.
    // ---------------------------------------------------------------------
    int hit_start = hit_offsets[image_idx];
    int hit_end = hit_offsets[image_idx + 1];

    float radius = (float)(r_min + ((float)bin_idx + 0.5f) * bin_size);
    float cx = centers[2 * center_idx];
    float cy = centers[2 * center_idx + 1];


    int n_matching_hits = 0;
    float max_dist = radius + tolerance;

    float weighted_hits = 0.0f;
    unsigned int octant_mask = 0u;


    for (int p = hit_start; p < hit_end; ++p) {
        if (active_hits[p] == 0) continue;          // L'hit è già stato rimosso da un anello precedente.

        float dx = (float)hits[2 * p] - cx;
        float dy = (float)hits[2 * p + 1] - cy;


        // Filtro rapido: evita sqrtf() per punti chiaramente fuori fascia.
        if (fabsf(dx) > max_dist || fabsf(dy) > max_dist) continue;

        float distance = sqrtf(dx * dx + dy * dy);
        float radial_error = fabsf(distance - radius);

        if (radial_error <= tolerance) {            // esclude i punti fuori dalla corona
            ++n_matching_hits; 

            // Peso continuo tra 1.0 (errore 0) e 0.0 (errore == tolerance).
            float ratio = radial_error / tolerance;
            weighted_hits += (1.0f - ratio * ratio);

            // Identifica l'ottante (0..7) senza funzioni trigonometriche.
            int octant = ((dy < 0.0f) << 2)
                       | ((dx < 0.0f) << 1)
                       | (fabsf(dy) > fabsf(dx));
            octant_mask |= (1u << octant);
        }

    }

    // Conta il numero di ottanti distinti occupati dagli hit.
    int n_octants = __popc(octant_mask);

    // Scarta candidati con pochi hit o concentrati in un unico ottante. (n_matching_hits < min_hits || n_octants < 2)
    if (n_matching_hits < min_hits || n_octants < 2) return;

    // Punteggio :
    // Punteggio combinato: supporto pesato + voti istogramma + copertura angolare.
    float score = weighted_hits
                + 1.5f * (float)value
                + 0.5f * (float)n_octants;

    candidate_scores[index] = score;
}

// 3. RIDUZIONE PARALLELA: MIGLIOR CERCHIO PER OGNI IMMAGINE

/**
 * @brief Seleziona il cerchio candidato con punteggio massimo per ciascuna immagine del batch.
 *
 * @param[in]     candidate_scores Score di tutti i candidati [batch_size, n_centers, n_bins].
 * @param[in]     hist             Istogrammi radiali [batch_size, n_centers, n_bins].
 * @param[in]     centers          Coordinate 2D della griglia dei centri candidati.
 * @param[in,out] alive            Maschera binaria delle immagini attive (azzerata se non
 *                                 vengono trovati candidati validi).
 * @param[out]    selected_valid   Flag per immagine: 1 se un cerchio è stato selezionato, 0 altrimenti.
 * @param[out]    predictions      Tensore [batch_size, max_rings, 4] con (cx, cy, radius, votes).
 * @param[in]     n_centers        Numero di centri candidati nella griglia.
 * @param[in]     n_bins           Numero di bin radiali per istogramma.
 * @param[in]     max_rings        Numero massimo di anelli estraibili per immagine.
 * @param[in]     iteration        Indice dell'iterazione corrente di peeling (0 .. max_rings-1).
 * @param[in]     bin_size         Larghezza in pixel di un bin radiale.
 * @param[in]     r_min            Raggio minimo considerato (in pixel).
 */
__global__ void select_best_rings_batch(
    const float *candidate_scores,
    const int *hist,
    const float *centers,
    int *alive,
    int *selected_valid,
    float *predictions,
    int n_centers,
    int n_bins,
    int max_rings,
    int iteration,
    float bin_size,
    float r_min
) {
    // Un blocco CUDA è assegnato a ciascuna immagine.
    // cosi i threads possono comunicare attraverso la shared memory per ridurre i candidati a un solo cerchio selezionato.

    int image_idx = blockIdx.x;
    int tid = threadIdx.x;

    if (alive[image_idx] == 0) {
        if (tid == 0) selected_valid[image_idx] = 0;
        return;
    }

    int candidates_per_image = n_centers * n_bins;              // numero score candidati per immagine

    // BLOCK_SIZE deve essere una potenza di due e <= 1024.
    __shared__ float shared_scores[1024];                      // miglior score trovato da ciascun thread del blocco
    __shared__ int shared_indices[1024];                        // indice del miglior candidato trovato da ciascun thread del blocco

    float local_best_score = -INFINITY;
    int local_best_index = INT_MAX;

    // Ogni thread controlla una porzione degli score dell'immagine.
    for (int i = tid; i < candidates_per_image; i += blockDim.x) {      // al primo thread do in pasto 0, 0 + BLOCK_SIZE, 0 + 2*BLOCK_SIZE ... al secondo thread do in pasto 1, 1+BLOCK_SIZE, 1+2*BLOCK_SIZE ... e cosi via
        float score = candidate_scores[
            image_idx * candidates_per_image + i
        ];

        if (score > local_best_score ||                         // si selezione il mioglior score del thread
            (score == local_best_score &&                       // in caso di parità viene scelto l'indice minore
             score != -INFINITY &&
             i < local_best_index)) {
            local_best_score = score;
            local_best_index = i;
        }
    }

    shared_scores[tid] = local_best_score;                      // ogni thread scrive il proprio miglior score nella shared memory
    shared_indices[tid] = local_best_index;

    __syncthreads();                                            // si attende che tutti i thread abbiano scritto il proprio miglior score nella shared memory

    // Riduzione ad albero. In caso di parità viene scelto l'indice minore,
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {   // si seleziona il miglior score tra tutti i threads alla fine risultato sta in shared_scores[0] e shared_indices[0]
        if (tid < stride) {
            float other_score = shared_scores[tid + stride];
            int other_index = shared_indices[tid + stride];

            if (other_score > shared_scores[tid] ||
                (other_score == shared_scores[tid] &&
                 other_score != -INFINITY &&
                 other_index < shared_indices[tid])) {
                shared_scores[tid] = other_score;
                shared_indices[tid] = other_index;
            }
        }
        __syncthreads();
    }

    // Il thread 0 scrive il cerchio selezionato nell'array delle predizioni.
    if (tid == 0) {
        int best_index = shared_indices[0];

        if (best_index == INT_MAX) {                                            // quando non si trovano cerchi validi l'immagine viene uccisa e non processata ulteriormente dagli altri kernel
            // Nessun candidato valido: l'immagine termina il peeling.
            selected_valid[image_idx] = 0;                                      // dice ti togliere gli hit nell'iterazione corrente al kernel 4
            alive[image_idx] = 0;                                               // alive indica se il peeling è terminato
            return;
        }

        selected_valid[image_idx] = 1;

        int best_center_idx = best_index / n_bins;
        int best_bin_idx = best_index % n_bins;

        int hist_index = (
            image_idx * n_centers + best_center_idx
        ) * n_bins + best_bin_idx;

        float cx = centers[2 * best_center_idx];
        float cy = centers[2 * best_center_idx + 1];
        float radius = (float)(r_min + ((float)best_bin_idx + 0.5f) * bin_size);
        float votes = (float)hist[hist_index];

        int output_index = (image_idx * max_rings + iteration) * 4;

        predictions[output_index]     = cx;
        predictions[output_index + 1] = cy;
        predictions[output_index + 2] = radius;
        predictions[output_index + 3] = votes;
    }
}

// 4. RIMOZIONE DEGLI HIT DEL CERCHIO SELEZIONATO

/**
 * @brief Disattiva gli hit appartenenti all'anello appena estratto (passo di peeling).
 *
 * @param[in]     hits           Coordinate 2D concatenate degli hit: [x0, y0, x1, y1, ...].
 * @param[in]     hit_offsets    Indici di inizio/fine degli hit per ciascuna immagine.
 * @param[in,out] active_hits    Maschera binaria degli hit (1 -> 0 per gli hit rimossi).
 * @param[in]     selected_valid Flag per immagine: 1 se va eseguito il peeling, 0 altrimenti.
 * @param[in]     predictions    Tensore [batch_size, max_rings, 4] con i cerchi estratti.
 * @param[in]     max_rings      Numero massimo di anelli estraibili per immagine.
 * @param[in]     iteration      Indice dell'iterazione corrente di peeling.
 * @param[in]     tolerance      Tolleranza radiale massima (in pixel) per rimuovere un hit.
 */
__global__ void remove_circle_hits_batch(
    const float *hits,
    const int *hit_offsets,
    int *active_hits,
    const int *selected_valid,
    const float *predictions,
    int max_rings,
    int iteration,
    float tolerance
) {
    // La coordinata y della grid di block identifica l'immagine.
    int image_idx = blockIdx.y;

    if (selected_valid[image_idx] == 0) return;

    // Ogni blocco x elabora una porzione degli hit dell'immagine.
    int hit_start = hit_offsets[image_idx];
    int hit_end = hit_offsets[image_idx + 1];

    int p = hit_start + blockIdx.x * blockDim.x + threadIdx.x;              // si asssocia un thead di un blocco x a un hit 

    if (p >= hit_end) return;
    if (active_hits[p] == 0) return;

    int output_index = (image_idx * max_rings + iteration) * 4;     

    float cx = (float)predictions[output_index];
    float cy = (float)predictions[output_index + 1];
    float radius = (float)predictions[output_index + 2];

    float x = (float)hits[2 * p];
    float y = (float)hits[2 * p + 1];

    float dx = x - cx;
    float dy = y - cy;
    float distance = sqrtf(dx * dx + dy * dy);
    float radial_error = fabsf(distance - radius);

    // Disattiva l'hit se appartiene all'anello selezionato.
    if (radial_error <= tolerance) {
        active_hits[p] = 0;                                                  // disattivazione dell'hit
    }
}
"""
# Alias di retrocompatibilità per la compilazione tramite PyCUDA SourceModule.
HISTOGRAM_GPU_KERNELS = HistogramCudaKernels.SOURCE

def compile_histogram_gpu_kernels() -> Dict[str, object]:
    """Compila e restituisce tutti i kernel CUDA della pipeline batch.

    Returns:
        dict: dizionario contenente i kernel compilati con le chiavi:

        - ``_module``: modulo ``SourceModule`` mantenuto in memoria;
        - ``histogram``: costruzione degli istogrammi;
        - ``score``: ricerca picchi/plateau e punteggio candidati;
        - ``select``: selezione del miglior cerchio per immagine;
        - ``remove``: rimozione degli hit dal residuo.
    """
    module = SourceModule(HISTOGRAM_GPU_KERNELS)

    return {
        # Mantiene vivo il modulo compilato finché i kernel vengono utilizzati.
        "_module": module,
        "histogram": module.get_function("distance_histogram_batch"),
        "score": module.get_function("find_peaks_and_score_batch"),
        "select": module.get_function("select_best_rings_batch"),
        "remove": module.get_function("remove_circle_hits_batch"),
    }


def prepare_histogram_batch_data(
        images: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
    """Estrae e concatena gli hit attivi delle immagini di un batch.

    Args:
        images: batch con forma ``(B, H, W)``. I pixel attivi sono quelli
            con valore maggiore di 0.5.

    Returns:
        tuple:
            hits:
                Array ``float32`` monodimensionale nel formato
                ``x0, y0, x1, y1, ...``.
            hit_offsets:
                Array ``int32`` di forma ``(B + 1,)``. Gli hit dell'immagine
                ``i`` occupano l'intervallo
                ``[hit_offsets[i], hit_offsets[i + 1])``.

    Esempio:
        Se tre immagini contengono rispettivamente 4, 3 e 5 hit,
        ``hit_offsets`` vale ``[0, 4, 7, 12]``.

    Note:
        L'estrazione è vettoriale e non utilizza un ciclo Python sulle immagini.
    """
    if images.ndim != 3:
        raise ValueError("images deve avere forma (batch, altezza, larghezza).")

    batch_size = len(images)

    # np.nonzero restituisce gli indici immagine, riga (y) e colonna (x).
    image_indices, y, x = np.nonzero(images > 0.5)

    # Numero di hit per immagine, inclusi gli eventi senza hit.
    counts = np.bincount(
        image_indices,
        minlength=batch_size
    ).astype(np.int32)

    # Offset cumulativi nell'array concatenato degli hit.
    hit_offsets = np.empty(batch_size + 1, dtype=np.int32)
    hit_offsets[0] = 0
    np.cumsum(counts, out=hit_offsets[1:])

    # Organizzazione delle coordinate nel formato (x, y).
    hits_2d = np.empty((len(x), 2), dtype=np.float32)
    hits_2d[:, 0] = x
    hits_2d[:, 1] = y

    hits = np.ascontiguousarray(hits_2d.reshape(-1), dtype=np.float32)

    return hits, hit_offsets


def _allocate_device_buffer(nbytes: int) -> cuda.DeviceAllocation:
    """Alloca un buffer CUDA, garantendo almeno 4 byte.

    Alcuni batch possono non contenere hit; PyCUDA non deve ricevere
    una richiesta di allocazione di dimensione zero.
    """
    return cuda.mem_alloc(max(int(nbytes), 4))


def process_histogram_batch_gpu(
        images: np.ndarray,
        centers: np.ndarray,
        gpu_kernels: Dict[str, object],
        max_rings: int = config.MAX_RINGS
    ) -> np.ndarray:

    """
    Applica il metodo Histogram su GPU a un batch di immagini mediante
    una procedura iterativa di peeling.

    Per ogni iterazione vengono calcolati gli istogrammi delle distanze
    radiali rispetto ai centri candidati. Successivamente vengono
    individuati i massimi locali, valutati i candidati validi e selezionato
    il cerchio con il punteggio più alto per ciascuna immagine.

    Gli hit appartenenti al cerchio selezionato vengono rimossi dall'insieme
    degli hit attivi prima dell'iterazione successiva.

    Le coordinate degli hit, gli istogrammi, i punteggi e le maschere
    degli hit attivi vengono mantenuti sulla GPU durante l'elaborazione.
    Solo le predizioni finali vengono trasferite alla CPU.

    Args:
        images (np.ndarray):
            Batch di immagini binarie con forma ``(B, H, W)``.
        centers (np.ndarray):
            Griglia dei centri candidati con forma ``(N_centers, 2)``,
            espressi in coordinate ``(x, y)``.
        gpu_kernels (Dict[str, object]):
            Dizionario contenente i kernel CUDA compilati da
            :func:`compile_histogram_gpu_kernels`.
        max_rings (int):
            Numero massimo di cerchi da individuare per ciascuna immagine.

    Returns:
        np.ndarray:
            Array ``float32`` di forma ``(B, max_rings, 4)`` contenente
            le circonferenze individuate, rappresentate nel formato
            ``(x, y, raggio, voti)``.
            Le posizioni corrispondenti a cerchi non individuati
            vengono inizializzate a zero.

    Note:
        BLOCK_SIZE deve essere una potenza di due non superiore a 1024.
    """

    batch_size = len(images)
    centers = np.ascontiguousarray(centers, dtype=np.float32)

    if batch_size == 0 or max_rings == 0:
        return np.zeros((batch_size, max_rings, 4), dtype=np.float32)

    if centers.ndim != 2 or centers.shape[1] != 2 or len(centers) == 0:
        raise ValueError("centers deve avere forma (N, 2) con N > 0.")

    block_size = int(config.BLOCK_SIZE)

    if (
        block_size <= 0
        or block_size > 1024
        or (block_size & (block_size - 1)) != 0
    ):
        raise ValueError("BLOCK_SIZE deve essere una potenza di due tra 1 e 1024.")

    if config.HIST_BIN_SIZE <= 0:
        raise ValueError("HIST_BIN_SIZE deve essere positivo.")
    if config.R_MAX <= config.R_MIN:
        raise ValueError("R_MAX deve essere maggiore di R_MIN.")

    n_centers = len(centers)
    n_bins = int(
        np.ceil((config.R_MAX - config.R_MIN) / config.HIST_BIN_SIZE)
    ) + 1

    # ------------------------------------------------------------------
    # 1. Preparazione CPU degli hit e degli offset.
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    hits, hit_offsets = prepare_histogram_batch_data(images)
    HIST_PROFILE["prepare_hits"] += time.perf_counter() - t0

    n_hits = hits.size // 2
    counts = np.diff(hit_offsets)
    max_hits_per_image = int(counts.max()) if len(counts) else 0

    # Ogni hit è inizialmente attivo. Gli hit rimossi vengono marcati a 0.
    active_hits_host = np.ones(n_hits, dtype=np.int32)
    alive_host = np.ones(batch_size, dtype=np.int32)

    # ------------------------------------------------------------------
    # 2. Allocazione dei buffer GPU persistenti per il batch.
    # ------------------------------------------------------------------
    allocated_buffers = []

    try:
        t0 = time.perf_counter()

        hits_gpu = _allocate_device_buffer(hits.nbytes)
        allocated_buffers.append(hits_gpu)

        offsets_gpu = _allocate_device_buffer(hit_offsets.nbytes)
        allocated_buffers.append(offsets_gpu)

        active_hits_gpu = _allocate_device_buffer(active_hits_host.nbytes)
        allocated_buffers.append(active_hits_gpu)

        centers_gpu = _allocate_device_buffer(centers.nbytes)
        allocated_buffers.append(centers_gpu)

        alive_gpu = _allocate_device_buffer(alive_host.nbytes)
        allocated_buffers.append(alive_gpu)

        # Un istogramma per ogni coppia immagine-centro.
        histogram_elements = batch_size * n_centers * n_bins
        histogram_nbytes = histogram_elements * np.dtype(np.int32).itemsize
        hist_gpu = _allocate_device_buffer(histogram_nbytes)
        allocated_buffers.append(hist_gpu)

        # Uno score float per ogni possibile coppia centro-bin.
        # La memoria viene riutilizzata a ogni iterazione di peeling.
        score_elements = batch_size * n_centers * n_bins
        score_nbytes = score_elements * np.dtype(np.float32).itemsize
        scores_gpu = _allocate_device_buffer(score_nbytes)
        allocated_buffers.append(scores_gpu)

        selected_valid_gpu = _allocate_device_buffer(
            batch_size * np.dtype(np.int32).itemsize
        )
        allocated_buffers.append(selected_valid_gpu)

        prediction_nbytes = (
            batch_size * max_rings * 4 * np.dtype(np.float32).itemsize
        )
        predictions_gpu = _allocate_device_buffer(prediction_nbytes)
        allocated_buffers.append(predictions_gpu)

        HIST_PROFILE["allocate_buffers"] += time.perf_counter() - t0

        # ------------------------------------------------------------------
        # 3. Trasferimento iniziale: viene eseguito una sola volta per batch.
        # ------------------------------------------------------------------
        t0 = time.perf_counter()

        if hits.nbytes > 0:
            cuda.memcpy_htod(hits_gpu, hits)
            cuda.memcpy_htod(active_hits_gpu, active_hits_host)

        cuda.memcpy_htod(offsets_gpu, hit_offsets)
        cuda.memcpy_htod(centers_gpu, centers)
        cuda.memcpy_htod(alive_gpu, alive_host)

        # L'array delle predizioni deve partire da zero.
        cuda.memset_d8(predictions_gpu, 0, prediction_nbytes)

        HIST_PROFILE["transfer_data"] += time.perf_counter() - t0

        # Parametri condivisi dai kernel.
        r_min_float = np.float32(config.R_MIN)
        r_max_float = np.float32(config.R_MAX)
        bin_size_float = np.float32(config.HIST_BIN_SIZE)
        tolerance_float = np.float32(config.HIST_PEEL_TOL)

        # Numero di thread totali per il kernel degli istogrammi.
        histogram_threads = batch_size * n_centers
        histogram_blocks = (
            histogram_threads + block_size - 1
        ) // block_size

        # Numero di thread totali per la ricerca/valutazione dei picchi.
        score_threads = batch_size * n_centers * n_bins
        score_blocks = (score_threads + block_size - 1) // block_size

        # Il kernel di rimozione usa una griglia 2D:
        # x = porzioni degli hit, y = immagini del batch.
        remove_blocks_x = (
            (max_hits_per_image + block_size - 1) // block_size
            if max_hits_per_image > 0 else 0
        )

        # ------------------------------------------------------------------
        # 4. Peeling: una iterazione per ogni possibile anello.
        # ------------------------------------------------------------------
        for iteration in range(max_rings):

            # --------------------------------------------------------------
            # 4a. Ricostruzione degli istogrammi sugli hit ancora attivi.
            # --------------------------------------------------------------
            t0 = time.perf_counter()

            # Il buffer viene riutilizzato: azzeramento prima del nuovo calcolo.
            cuda.memset_d8(hist_gpu, 0, histogram_nbytes)       # azzera istogrammi della precedente iterazione

            gpu_kernels["histogram"](                           # ignora gli hit dei cerchi precedenti !
                hits_gpu,
                offsets_gpu,
                active_hits_gpu,
                centers_gpu,
                hist_gpu,
                alive_gpu,
                np.int32(batch_size),
                np.int32(n_centers),
                np.int32(n_bins),
                bin_size_float,
                r_min_float,
                r_max_float,
                block=(block_size, 1, 1),
                grid=(histogram_blocks, 1, 1)
            )

            cuda.Context.synchronize()                                               # attende che la gpu abbai terminato kernel
            HIST_PROFILE["cuda_histogram"] += time.perf_counter() - t0

            # --------------------------------------------------------------
            # 4b. Trova massimi locali/plateau e calcola i punteggi.
            #     rimane tutto in memoria della GPU.
            # --------------------------------------------------------------
            t0 = time.perf_counter()

            gpu_kernels["score"](               # scrive score in scores_gpu
                hits_gpu,
                offsets_gpu,
                active_hits_gpu,
                centers_gpu,
                hist_gpu,
                scores_gpu,
                alive_gpu,
                np.int32(batch_size),
                np.int32(n_centers),
                np.int32(n_bins),
                np.int32(config.HIST_THRESHOLD),
                np.int32(config.HIST_MIN_HITS),
                bin_size_float,
                r_min_float,
                tolerance_float,
                block=(block_size, 1, 1),
                grid=(score_blocks, 1, 1)
            )

            cuda.Context.synchronize() 

            HIST_PROFILE["find_peaks_and_score"] += time.perf_counter() - t0

            # --------------------------------------------------------------
            # 4c. Riduzione parallela: un miglior cerchio per immagine.
            # --------------------------------------------------------------
            t0 = time.perf_counter()

            gpu_kernels["select"](
                scores_gpu,
                hist_gpu,
                centers_gpu,
                alive_gpu,
                selected_valid_gpu,
                predictions_gpu,
                np.int32(n_centers),
                np.int32(n_bins),
                np.int32(max_rings),
                np.int32(iteration),                                 # scrive predizioni dell 'iterazione
                bin_size_float,
                r_min_float,
                block=(block_size, 1, 1),
                grid=(batch_size, 1, 1)
            )

            cuda.Context.synchronize()
            HIST_PROFILE["select_candidate"] += time.perf_counter() - t0

            # --------------------------------------------------------------
            # 4d. Rimuove sulla GPU gli hit del cerchio selezionato.
            # --------------------------------------------------------------
            if remove_blocks_x > 0:                                   # controlla che ci siano hit
                t0 = time.perf_counter()

                gpu_kernels["remove"](
                    hits_gpu,
                    offsets_gpu,
                    active_hits_gpu,
                    selected_valid_gpu,
                    predictions_gpu,
                    np.int32(max_rings),
                    np.int32(iteration),
                    tolerance_float,
                    block=(block_size, 1, 1),
                    grid=(remove_blocks_x, batch_size, 1)
                )

                cuda.Context.synchronize()
                HIST_PROFILE["remove_hits"] += time.perf_counter() - t0

        # ------------------------------------------------------------------
        # 5. Trasferisce alla CPU solamente le predizioni finali.
        # ------------------------------------------------------------------
        t0 = time.perf_counter()

        batch_predictions = np.empty(
            (batch_size, max_rings, 4),
            dtype=np.float32
        )
        cuda.memcpy_dtoh(batch_predictions, predictions_gpu)

        HIST_PROFILE["retrieve_predictions"] += time.perf_counter() - t0

        return batch_predictions

    finally:
        # Libera i buffer GPU del batch anche in caso di eccezioni.
        for device_buffer in reversed(allocated_buffers):
            try:
                device_buffer.free()
            except Exception:
                # Evita che un eventuale errore di deallocazione nasconda
                # l'eccezione originale generata durante l'elaborazione.
                pass



def run_histogram(
        images: np.ndarray,
        centers: np.ndarray,
        gpu_kernels: Dict[str, object],
        max_rings: int = config.MAX_RINGS
    ) -> np.ndarray:
    """Esegue Histogram sull'intero dataset suddividendolo in batch.

    Args:
        images:
            Dataset con forma ``(N, H, W)``.
        centers:
            Griglia comune dei centri candidati ``(N_centers, 2)``.
        gpu_kernels:
            Dizionario restituito da :func:`compile_histogram_gpu_kernels`.
        max_rings:
            Numero massimo di anelli per immagine.

    Returns:
        np.ndarray:
            Predizioni ``float32`` di forma ``(N, max_rings, 4)`` nel formato
            ``(x, y, r, votes)``.

    Note:
        Il riordinamento finale per raggio crescente viene eseguito sulla CPU
        su un massimo di ``max_rings`` elementi per immagine.
        Le predizioni non utilizzate sono impostate a zero.
    """
    if images.ndim != 3:
        raise ValueError("images deve avere forma (N, H, W).")

    if config.HIST_BATCH_SIZE <= 0:
        raise ValueError("HIST_BATCH_SIZE deve essere positivo.")

    predictions = np.zeros(
        (len(images), max_rings, 4),
        dtype=np.float32
    )

    batch_size = int(config.HIST_BATCH_SIZE)

    # Ciclo sui batch: le immagini del batch sono elaborate insieme sulla GPU.
    for batch_start in range(0, len(images), batch_size):
        batch_images = images[batch_start:batch_start + batch_size]

        batch_predictions = process_histogram_batch_gpu(
            batch_images,
            centers,
            gpu_kernels,
            max_rings
        )


        # Si ordinano al massimo max_rings elementi per evento.
        for local_idx in range(len(batch_predictions)):
            valid_mask = batch_predictions[local_idx, :, 2] > 0
            valid_rings = batch_predictions[local_idx, valid_mask]

            if len(valid_rings) == 0:
                continue

            order = np.argsort(valid_rings[:, 2], kind="stable")
            global_idx = batch_start + local_idx

            predictions[global_idx, :len(valid_rings)] = valid_rings[order]

    return predictions



def evaluate_histogram_geometry(
        preds: np.ndarray,
        pred_counts: np.ndarray,
        targets: np.ndarray,
        true_counts: np.ndarray,
        images: np.ndarray | None = None,
        center_tol: float = 2.0,
        radius_tol: float = 2.0,
        plot_first: int = 15
    ) -> list[dict]:
    """Valuta le predizioni Histogram mediante matching ottimale e visualizza i primi eventi.

    Abbina i cerchi predetti a quelli reali risolvendo il problema di
    assegnamento lineare (:func:`scipy.optimize.linear_sum_assignment`)
    su una matrice di costo quadratico normalizzato, filtrando gli
    abbinamenti con:

    - errore sul centro ``<= center_tol``;
    - errore sul raggio ``<= radius_tol``.

    Stampa a schermo le metriche globali (Precision, Recall, F1-score,
    accuratezza sugli eventi esatti ed errori medi) e, se ``images`` è
    fornito, genera una griglia grafica per i primi ``plot_first`` eventi.

    Args:
        preds:
            Array delle predizioni con forma ``(N, max_rings, >=3)`` nel
            formato ``(cx, cy, r, ...)``.
        pred_counts:
            Array 1D con il numero di cerchi predetti validi per ciascun evento.
        targets:
            Array dei cerchi reali (ground truth) con forma ``(N, max_rings, >=3)``.
        true_counts:
            Array 1D con il numero di cerchi reali per ciascun evento.
        images:
            Batch opzionale di immagini ``(N, H, W)`` da visualizzare.
            Se ``None``, non viene generato alcun grafico.
        center_tol:
            Tolleranza massima (in pixel) sulla distanza euclidea tra i centri.
        radius_tol:
            Tolleranza massima (in pixel) sulla differenza dei raggi.
        plot_first:
            Numero massimo di eventi da mostrare nella figura riepilogativa.

    Returns:
        list[dict]:
            Lista di dizionari (uno per evento) con le chiavi ``event``,
            ``predicted``, ``real``, ``TP``, ``FP`` e ``FN``.
    """

    from scipy.optimize import linear_sum_assignment
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    total_tp = total_fp = total_fn = 0
    exact_events = 0
    center_errors = []
    radius_errors = []
    details = []

    for i in range(len(true_counts)):

        pred = np.asarray(preds[i, :pred_counts[i], :3], dtype=float)
        true = np.asarray(targets[i, :true_counts[i], :3], dtype=float)

        n_pred, n_true = len(pred), len(true)

        # Matrice dei costi tra cerchi predetti e reali.
        if n_pred > 0 and n_true > 0:

            dx = pred[:, None, 0] - true[None, :, 0]
            dy = pred[:, None, 1] - true[None, :, 1]

            center_err = np.sqrt(dx**2 + dy**2)
            radius_err = np.abs(
                pred[:, None, 2] - true[None, :, 2]
            )

            valid = (
                (center_err <= center_tol) &
                (radius_err <= radius_tol)
            )

            cost = (
                (center_err / center_tol)**2 +
                (radius_err / radius_tol)**2
            )

            # Penalizza gli abbinamenti geometricamente non validi.
            cost[~valid] = 1e6

            rows, cols = linear_sum_assignment(cost)

            # Mantiene soltanto gli abbinamenti validi.
            matches = [
                (r, c) for r, c in zip(rows, cols)
                if valid[r, c]
            ]

            for r, c in matches:
                center_errors.append(center_err[r, c])
                radius_errors.append(radius_err[r, c])

        else:
            matches = []

        tp = len(matches)
        fp = n_pred - tp
        fn = n_true - tp

        total_tp += tp
        total_fp += fp
        total_fn += fn

        if tp == n_pred == n_true:
            exact_events += 1

        details.append({
            "event": i,
            "predicted": n_pred,
            "real": n_true,
            "TP": tp,
            "FP": fp,
            "FN": fn
        })

    # Metriche globali.
    precision = total_tp / (total_tp + total_fp) if total_tp + total_fp else 0
    recall = total_tp / (total_tp + total_fn) if total_tp + total_fn else 0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    exact_accuracy = exact_events / len(true_counts) if len(true_counts) else 0

    mean_center_error = np.mean(center_errors) if center_errors else 0
    mean_radius_error = np.mean(radius_errors) if radius_errors else 0

    print("\n--- VALUTAZIONE GEOMETRICA HISTOGRAM ---")
    print(f"TP: {total_tp}")
    print(f"FP: {total_fp}")
    print(f"FN: {total_fn}")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall: {recall * 100:.2f}%")
    print(f"F1-score: {f1 * 100:.2f}%")
    print(f"Eventi completamente corretti: {exact_accuracy * 100:.2f}%")
    print(f"Errore medio centro: {mean_center_error:.3f} pixel")
    print(f"Errore medio raggio: {mean_radius_error:.3f} pixel")

    # ---------------------------------------------------------
    # Visualizzazione dei primi eventi.
    # ---------------------------------------------------------
    if images is not None:

        n_plot = min(plot_first, len(images))

        if n_plot > 0:
            cols = 4
            rows = int(np.ceil(n_plot / cols))

            fig, axes = plt.subplots(
                rows, cols,
                figsize=(4 * cols, 4 * rows),
                squeeze=False
            )

            for i, ax in enumerate(axes.flat):

                if i >= n_plot:
                    ax.axis("off")
                    continue

                ax.set_title(f"Evento {i}")

                # Punti dell'immagine.
                y, x = np.nonzero(images[i] > 0.5)
                ax.scatter(x, y, s=12, c="black", label="Hit")

                # Cerchi reali.
                for j, (cx, cy, r) in enumerate(
                    targets[i, :true_counts[i], :3]
                ):
                    ax.add_patch(Circle(
                        (cx, cy), r,
                        fill=False,
                        color="green",
                        linestyle="--",
                        linewidth=2,
                        label="Reale" if j == 0 else None
                    ))

                # Cerchi predetti.
                for j, (cx, cy, r) in enumerate(
                    preds[i, :pred_counts[i], :3]
                ):
                    ax.add_patch(Circle(
                        (cx, cy), r,
                        fill=False,
                        color="red",
                        linewidth=2,
                        label="Predetto" if j == 0 else None
                    ))

                ax.set_xlim(0, images.shape[2])
                ax.set_ylim(images.shape[1], 0)
                ax.set_aspect("equal")
                ax.grid(alpha=0.2)
                ax.legend(fontsize=3, loc="upper right")

            plt.tight_layout()
            plt.show()

    return details






if __name__ == "__main__":
    from cmepda.dati_parall import genera_dataset_parallelo

    for key in HIST_PROFILE:
        HIST_PROFILE[key] = 0.0

    # Generazione del dataset
    imgs, tgts, cnts = genera_dataset_parallelo()


    centers = build_center_grid()

    # Compila tutti i kernel CUDA della nuova implementazione.
    gpu_kernels = compile_histogram_gpu_kernels()


    # Esecuzione Histogram
    t0 = time.perf_counter()

    preds = run_histogram(
        imgs,
        centers,
        gpu_kernels
    )

    elapsed = time.perf_counter() - t0

    # Numero di anelli individuati per evento
    pred_counts = np.sum(preds[:, :, 2] > 0, axis=1)

    # Accuratezza sul numero di anelli
    acc_count = np.mean(pred_counts == cnts) * 100

    print(f"\nEventi elaborati: {len(imgs)}")
    print(f"Tempo totale: {elapsed:.3f} s")
    print(f"Tempo medio per evento: {(elapsed / len(imgs)) * 1000:.2f} ms")
    print(f"Accuratezza numero di anelli: {acc_count:.2f}%")

    # Confronto dei primi eventi
    for idx in range(min(10, len(imgs))):
        n_true = cnts[idx]
        n_pred = pred_counts[idx]

        print(f"\n--- Evento {idx} ---")

        print(f"Anelli reali ({n_true}):")
        print(tgts[idx, :n_true])

        print(f"Anelli individuati ({n_pred}):")
        print(preds[idx, :n_pred, :3])

    details = evaluate_histogram_geometry(
        preds=preds,
        pred_counts=pred_counts,
        targets=tgts,
        true_counts=cnts,
        images=imgs,
        plot_first=20
    )
    print("\n--- PROFILAZIONE HISTOGRAM ---")

    for name, elapsed_time in HIST_PROFILE.items():
        percentage = elapsed_time / elapsed * 100

        print(
            f"{name:25s}: "
            f"{elapsed_time:8.3f} s "
            f"({percentage:5.1f}%)"
        )
