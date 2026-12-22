"""Конвейеры предобработки изображений (пайплайны P1–P5 статьи).

Каждый конвейер отображает сырое grayscale-изображение в один–три компонента
(``orig``, ``hf``, ``lf``) в диапазоне [0, 1]:

* **P1 (plain)** — минимальная обработка: только нормализация в [0, 1];
* **P2 (mask)** — бинарная маска руки, фон заменён белым (для Bosphorus —
  специальная маска с оценкой локального фона медианным фильтром);
* **P3 (roi)** — P2 + квадратный кроп вокруг центра маски руки (простейшее
  выделение области интереса);
* **P4 (mask2)** — инвертированная маска: светлые вены на тёмной руке, чёрный
  фон;
* **P5** — обучение на дампах P2 без zoom-аугментации (абляция; предобработка
  идентична P2).

Поверх каждого конвейера строятся три компонента изображения
(FFT-фильтрация, формулы (1)–(2) статьи): ``orig`` = само изображение,
``hf`` = clip(I + 1.5 * I_hp), ``lf`` = clip(I - 1.0 * I_hp), где I_hp —
отклик гауссова ФНЧ-фильтра (sigma=15) в центрированной Фурье-области.

Реализация делегирует операции ``dorsalnn.core.processing`` (Parameters /
Operation), поэтому дампы, подготовленные фреймворком, побитово совместимы
с историческими ноутбуками ``1-prepare-datasets-*.ipynb``.
"""
import cv2 as cv
import numpy as np

from dorsalnn.core.processing import Parameters, Operation, parametrize as _parametrize

from .datasets import COMPONENTS

# ------------------------------------------------------------------ маски

def mask_identity(img):
    """Тождественная «маска» конвейера P1 (изображение не меняется)."""
    return img


def mask_otsu(img):
    """Маска руки Otsu (P2): фон -> белый, рука — исходные интенсивности."""
    blurred = cv.GaussianBlur(img, (5, 5), 0)
    _, thresh = cv.threshold(blurred, 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU)

    kernel = np.ones((5, 5), np.uint8)
    mask_ = cv.morphologyEx(thresh, cv.MORPH_CLOSE, kernel, iterations=2)
    mask_ = cv.morphologyEx(mask_, cv.MORPH_OPEN, kernel, iterations=1)

    num_labels, labels, stats, _ = cv.connectedComponentsWithStats(mask_, connectivity=8)
    largest_label = 1 + np.argmax(stats[1:, cv.CC_STAT_AREA])
    mask_clean = np.zeros_like(mask_)
    mask_clean[labels == largest_label] = 255

    contours, _ = cv.findContours(mask_clean, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    mask_filled = mask_clean.copy()
    cv.drawContours(mask_filled, contours, -1, 255, thickness=cv.FILLED)

    result = img.copy()
    result[np.logical_not(mask_filled == 0)] = 255
    return result


# --- специальная маска Bosphorus (яркий структурированный фон) -------------

def _mask_base(gray, bg_blur, thr_scale, min_diff):
    """Бинарная маска 'рука темнее локального фона' до морфологии."""
    background = cv.medianBlur(gray, bg_blur)
    diff = cv.subtract(background, gray)
    otsu_thr, _ = cv.threshold(diff, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    thr = max(min_diff, otsu_thr * thr_scale)
    _, m = cv.threshold(diff, thr, 255, cv.THRESH_BINARY)
    return m


def _close_open_largest(m0, k, open_ksize):
    """Замыкание k×k + открытие + самый большой связный компонент."""
    kc = cv.getStructuringElement(cv.MORPH_ELLIPSE, (k, k))
    ko = cv.getStructuringElement(cv.MORPH_ELLIPSE, (open_ksize, open_ksize))
    m = cv.morphologyEx(m0, cv.MORPH_CLOSE, kc)
    m = cv.morphologyEx(m, cv.MORPH_OPEN, ko)
    n, labels, stats, _ = cv.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return None
    largest = 1 + np.argmax(stats[1:, cv.CC_STAT_AREA])
    return np.where(labels == largest, 255, 0).astype(np.uint8)


def _fill_holes(m):
    """Заливка внутренних полостей. Возвращает (маска, площадь дыр)."""
    ff = m.copy()
    h, w = ff.shape
    flood_mask = np.zeros((h + 2, w + 2), np.uint8)
    cv.floodFill(ff, flood_mask, (0, 0), 255)
    holes = cv.bitwise_not(ff)
    return cv.bitwise_or(m, holes), int((holes > 0).sum())


def _auto_close_ksize(m0, open_ksize=3, hole_ratio_thr=0.05,
                      k_min=3, k_max=31, fallback=7):
    """Минимальное нечётное k, при котором контур руки замыкается."""
    for k in range(k_min | 1, k_max + 1, 2):
        m = _close_open_largest(m0, k, open_ksize)
        if m is None:
            continue
        _, hole_area = _fill_holes(m)
        ys, xs = np.where(m > 0)
        bbox_area = (xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1)
        if hole_area / max(bbox_area, 1) >= hole_ratio_thr:
            return k
    return fallback


def mask_bosphorus(image, bg_blur=61, thr_scale=0.25, min_diff=4,
                   close_ksize=None, open_ksize=3, hole_ratio_thr=0.05):
    """Маска руки для Bosphorus: фон -> белый.

    Локальный фон оценивается большим медианным фильтром; карта разности
    (фон − изображение) порогуется масштабированным порогом Otsu; размер
    ядра замыкания подбирается автоматически как наименьшее ядро, при
    котором контур руки замыкается (по доле залитых полостей в bounding box).
    """
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
    m0 = _mask_base(gray, bg_blur, thr_scale, min_diff)
    if close_ksize is None:
        close_ksize = _auto_close_ksize(m0, open_ksize, hole_ratio_thr)
    mask = _close_open_largest(m0, close_ksize, open_ksize)
    if mask is None:
        return np.full_like(image, 255)
    mask, _ = _fill_holes(mask)
    mask = cv.GaussianBlur(mask, (5, 5), 0)
    _, mask = cv.threshold(mask, 127, 255, cv.THRESH_BINARY)
    result = np.full_like(gray, 255)
    result[mask > 0] = gray[mask > 0]
    return result


def mask_inverted(img):
    """Инвертированная маска (P4): светлые вены на тёмной руке, чёрный фон."""
    masked = mask_otsu(img)
    hand = masked < 255
    result = np.zeros_like(img)
    result[hand] = 255 - masked[hand]
    return result


# ------------------------------------------------------------------ конвейеры

#: сила FFT-компонентов (alpha_HF, alpha_LF)
HF_STRENGTH = 1.5
LF_STRENGTH = 1.0

#: параметры CLAHE дополнительных экспериментов статьи (clip limit, сетка тайлов)
CLAHE_CLIP_LIMIT = 3.0
CLAHE_TILE_GRID_SIZE = (16, 16)


def apply_clahe_to_images(images_np, clip_limit=CLAHE_CLIP_LIMIT,
                          tile_grid_size=CLAHE_TILE_GRID_SIZE):
    """Применить CLAHE к массиву изображений (как в экспериментах статьи).

    CLAHE (contrast-limited adaptive histogram equalization) применяется к
    каждому изображению независимо, через квантование в uint8 (как в
    ``CLAHE/train_multi_clahe.py`` и ``cross-dataset-experiment.py``):
    изображение [0, 1] -> uint8 -> cv2.createCLAHE -> [0, 1].

    :param images_np: (N, H, W) или (N, 1, H, W) float32 в [0, 1]
    :param clip_limit: порог ограничения контраста (3.0 в статье)
    :param tile_grid_size: размер сетки тайлов (16x16 в статье)
    :return: массив той же формы, float32 в [0, 1]
    """
    clahe = cv.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    images_uint8 = (np.asarray(images_np) * 255).astype(np.uint8)
    result = np.zeros_like(images_uint8)
    for i in range(images_uint8.shape[0]):
        img = images_uint8[i]
        if img.ndim == 3 and img.shape[0] == 1:
            img = img.squeeze(0)
        result[i] = clahe.apply(img)
    return result.astype(np.float32) / 255.0



def pipeline_parameters(pipeline='P1', mask_func=None):
    """Построить {component: dorsalnn Parameters} для конвейера предобработки.

    :param pipeline: 'P1'...'P5'
    :param mask_func: функция маски; None — маска по умолчанию для конвейера
        (P1: тождественная; P2/P3/P5: :func:`mask_otsu`; P4: инвертированная).
        Для Bosphorus в P2/P3 передайте :func:`mask_bosphorus`.
    """
    pipeline = pipeline.upper()
    if pipeline == 'P1':
        mask_func = mask_func or mask_identity
    elif pipeline == 'P4':
        mask_func = mask_func or mask_inverted
    else:
        mask_func = mask_func or mask_otsu

    operations = [Operation.APPLY_MASK]
    if pipeline == 'P3':
        operations.append(Operation.CROP_TO_SQUARE_CENTERED)

    settings = {
        'orig': Parameters(*operations, Operation.NORMALIZE,
                           mask_func=mask_func),
        'hf': Parameters(*operations, Operation.APPLY_HIGHPASS_FILTER, Operation.NORMALIZE,
                         filter_strength=HF_STRENGTH, mask_func=mask_func),
        'lf': Parameters(*operations, Operation.APPLY_LOWPASS_FILTER, Operation.NORMALIZE,
                         filter_strength=LF_STRENGTH, mask_func=mask_func),
    }
    return settings


def parametrize(pipeline='P1', component='orig', mask_func=None, from_numpy=False):
    """Функция предобработки путь -> Img для scan_dataset / VeinsDataset.

    :param pipeline: 'P1'...'P5'
    :param component: 'orig' / 'hf' / 'lf'
    :param mask_func: см. :func:`pipeline_parameters`
    :param from_numpy: читать .npy вместо cv.imread (датасет hse3)
    """
    settings = pipeline_parameters(pipeline, mask_func)
    return _parametrize(settings[component], from_numpy=from_numpy)


def default_mask_func(dataset_name, pipeline='P1'):
    """Маска по умолчанию для датасета: для Bosphorus в P2/P3 — специальная."""
    if str(dataset_name) in ('bosphorus',) and pipeline.upper() in ('P2', 'P3', 'P5'):
        return mask_bosphorus
    return None


def preprocessing_dict(pipeline='P1', dataset_name=None, from_numpy=False,
                       components=COMPONENTS):
    """{component: callable} для :func:`framework.data.datasets.scan_dataset`.

    Автоматически подставляет специальную маску Bosphorus, если задано
    ``dataset_name='bosphorus'``.
    """
    mask_func = default_mask_func(dataset_name, pipeline) if dataset_name else None
    return {code: parametrize(pipeline, code, mask_func=mask_func, from_numpy=from_numpy)
            for code in components}
