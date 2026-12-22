"""Фреймворк биометрической верификации по дорзальным венам кисти (NIR).

Единый программный интерфейс к функционалу, наработанному при подготовке
статьи «Deep Embeddings for NIR Dorsal Hand Vein Verification:
A Cross-Dataset Study»:

* :mod:`framework.data` — датасеты (6 баз статьи + кастомные), конвейеры
  предобработки P1–P5, сплиты обоих сидов, CLAHE/апскейл/прореживание;
* :mod:`framework.models` — ResNet-18 + ArcFace (обучение/загрузка), ADC
  (доменная путаница), классический SIFT-FLANN-ADV6 пайплайн, модельный
  зоопарк (96 записей, плоские веса, сводка доступности);
* :mod:`framework.training` — ArcFaceTrainer (одиночный/pooled), ADCTrainer,
  XGBoost классификатор пар;
* :mod:`framework.evaluation` — протоколы пар (strict/capped/full), 24 меры
  расстояний, точные и сеточные метрики, субъектный бутстрап с BCa;
* :mod:`framework.experiments` — сценарные ячейки оценки статьи с дисковым
  кэшем (см. также ноутбуки ``framework/notebooks/experiments/``).

Быстрый старт::

    import framework as fw

    data = fw.load_dataset('dhv', split='test', split_seed=42)   # P1, orig+hf+lf
    model = fw.load_pretrained(datasets=['dhv'], component='all')
    emb = fw.embed(model, data)                                  # (3, N, 256)
    res = fw.verify(emb, data.users)                             # точечные метрики
    boot = fw.bootstrap_verify(emb, data.users)                  # + BCa 95% CI
"""
import sys as _sys

# Vendored-ядро dorsalnn (framework/dorsalnn) регистрируем под каноническим
# верхнеуровневым именем 'dorsalnn': так работают и абсолютные импорты
# внутри фреймворка, и десериализация исторических дампов проекта. Если
# настоящий пакет dorsalnn уже импортирован (например, в исходном
# исследовательском репозитории), он имеет приоритет.
from . import dorsalnn as _dorsalnn
_sys.modules.setdefault('dorsalnn', _dorsalnn)

from .data.datasets import (
    COMPONENTS,
    DATASET_REGISTRY,
    PIPELINE_INFIX,
    FolderScanner,
    VeinsData,
    canonical_name,
    dataset_title,
    load_dataset,
    make_scanner,
    scan_dataset,
    split_indices,
    stack_vds,
    train_val_test_split,
    vds_path,
)
from .data.preprocessing import (
    CLAHE_CLIP_LIMIT,
    CLAHE_TILE_GRID_SIZE,
    apply_clahe_to_images,
    mask_bosphorus,
    mask_identity,
    mask_inverted,
    mask_otsu,
    parametrize,
    pipeline_parameters,
    preprocessing_dict,
)
from .models.embedding import (
    ADCEmbeddingModel,
    ArcMarginProduct,
    DomainClassifier,
    EmbeddingModel,
    GradientReversalLayer,
    ResNet18Backbone,
    load_embedding_model,
    load_state_dict_model,
)
from .models.classic import (
    Adv6ClassifierNet,
    SignatureData,
    SiftAdv6Pipeline,
    adv6_parameters,
    load_classic,
)
from .models.zoo import (
    MULTI_DATASETS,
    WEIGHTS_ROOT,
    WEIGHTS_URL,
    ZOO_REGISTRY,
    available_models,
    check_weights,
    entry_files,
    find_entry,
    load_entry,
    load_entry_classifier,
    load_pair_classifier,
    load_pretrained,
    zoo_table,
)
from .models.zoo import summary as zoo_summary
from .training.arcface import (
    ArcFaceConfig,
    ArcFaceTrainer,
    CombinedBatchSampler,
    CombinedVeinsDataset,
    export_embeddings,
)
from .training.adc import ADCConfig, ADCTrainer
from .training.augmentation import augment_batch
from .training.xgboost import (
    build_pair_dataset,
    build_pair_features,
    train_pair_classifier,
)
from .evaluation.pairs import (
    MAX_PAIRS,
    SEED,
    full_pair_universe,
    genuine_pairs,
    pairs_to_labels,
    sample_pairs,
    sample_pairs_capped,
    sample_pairs_strict,
)
from .evaluation.distances import (
    MEASURES_ALL,
    MEASURES_COS,
    canonical_measure,
    compute_measures,
    pair_distances,
)
from .evaluation.metrics import (
    CI_METRICS,
    VerificationResult,
    exact_metrics,
    grid_metrics,
    verification_metrics,
)
from .evaluation.bootstrap import (
    BootstrapResult,
    bca_ci,
    bootstrap_verify,
    combined_bca_ci,
    subject_bootstrap,
)
from .evaluation.verify import (
    classifier_scores,
    embed,
    verify,
    verify_classifier,
)
from .experiments import (
    EVAL_DATASETS,
    MEASURES_DIST,
    MEASURES_XGB,
    POOLED_DATASETS,
    SPLIT_SEEDS,
    bootstrap_cell,
    bootstrap_classifier_cell,
    cell_value,
    combined_users,
    embed_cell,
    fmt_pct,
    load_bootstrap,
    load_target,
    save_bootstrap,
    seed_average,
)

__version__ = '2.0.0'

__all__ = [name for name in dir() if not name.startswith('_')]
