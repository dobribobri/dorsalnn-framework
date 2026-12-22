
Унифицированный программный интерфейс и модельный зоопарк исследования
**«Deep Embeddings for NIR Dorsal Hand Vein Verification: A Cross-Dataset Study»**.
Фреймворк самодостаточен (ядро `dorsalnn` входит vendored-копией) и
собирает весь код статьи воедино:

* обучение нейросетевых эмбеддингов **ResNet-18 + ArcFace** — одиночный
  датасет, pooled-обучение на объединении и **ADC** (adversarial domain
  confusion, GRL + доменный классификатор);
* **классический пайплайн** ROI → SIFT → FLANN → ADV6 → MLP;
* две схемы верификации: **порог расстояния** между эмбеддингами (24 меры)
  и **XGBoost-классификатор пар**;
* три протокола построения пар (`strict`, `capped`, полная вселенная) и два
  вычислителя метрик (точные порядковые статистики и сетка 2001);
* **субъектный (кластерный) бутстрап** метрик с BCa 95% интервалами и
  комбинированные двухсидовые интервалы;
* **модельный зоопарк**: 96 записей — все обученные модели статьи,
  загружаемые **по списку датасетов обучения** или по имени записи;
* **сценарные эксперименты**: готовые функции и ноутбуки, воспроизводящие
  таблицы и тепловые карты статьи (in-dataset, cross-dataset, full union,
  LOO, дополнительные эксперименты с ADC/CLAHE/апскейлом/глубиной выборки).

Ссылки: страница весов и датасета YauzaDHV — https://lab329.net/biometrics ;
исходный код — https://github.com/dobribobri/dorsalnn .

---

## Установка и требования

```python
import framework as fw
```

Пакет импортируется in-place из корня репозитория (установка не требуется).
Зависимости: Python 3.10+, PyTorch 2.x (CUDA при наличии), torchvision,
numpy, scipy, scikit-learn, xgboost, opencv-python, dill, tqdm, matplotlib,
pandas, shapely, joblib, nbformat (для генерации ноутбуков). Тесты — `pytest`.

**Веса моделей** скачиваются отдельно со страницы https://lab329.net/biometrics
и кладутся **плоско** (без подпапок) в `framework/models/weights/`. Имена
файлов на странице глобально уникальны и совпадают с именами в реестре
зоопарка: скачанный дамп просто переносится в эту папку и сразу доступен
фреймворку. Сводка доступности дампов: `fw.zoo_summary()`.

**Данные.** Фреймворк работает с `.vds`-дампами подготовленных изображений
(`fw.load_dataset(..., data_root=...)`) и с сырыми изображениями через
сканеры (`fw.make_scanner`, `fw.scan_dataset`, `fw.FolderScanner`). Датасет
YauzaDHV доступен по ссылке на странице проекта; публичные датасеты
(DHV DB1/DB2, Bosphorus, JLU) — у их правообладателей; DB350 — по запросу
(см. раздел Data Availability статьи).

## Быстрый старт

```python
import framework as fw

# 1. Датасет (дампы DATA/*.vds; конвейер P1, компоненты orig/hf/lf, сид сплита 42)
data = fw.load_dataset('dhv', split='test', split_seed=42)   # DHV DB1 test-сплит

# 2. Предобученная модель по списку датасетов обучения
models = fw.load_pretrained(datasets=['dhv'], component='all')   # dict из 3 моделей

# 3. Эмбеддинги (3, N, 256), «сырые» (без L2-нормализации)
emb = fw.embed(models, data)

# 4а. Точечные метрики (capped-протокол, exact-статистики)
res = fw.verify(emb, data.users, measures=['cos_multi', 'cos_orig'])
res.summary()

# 4б. Субъектный бутстрап с BCa 95% CI
boot = fw.bootstrap_verify(emb, data.users, measures=['cos_multi'], B=1000)
boot.summary()
```

## Основные понятия

| Понятие | Класс/функция | Комментарий |
|---|---|---|
| Данные | `fw.VeinsData` | покомпонентные тензоры `(N,1,H,W)` + `users` |
| Компоненты | `orig`, `hf`, `lf` | FFT-декомпозиция (формулы (1)–(2) статьи) |
| Конвейеры | `'P1'`…`'P5'` | см. ниже |
| Эмбеддинги | `fw.embed` → `(V,N,256)` | V компонентов, orig = индекс 0 |
| Пары | `fw.sample_pairs*` | `strict` (1:10), `capped` (500k), `full_pair_universe` |
| Меры | `fw.evaluation.distances` | 24 меры (cosine, L1/2/3, произведения, агрегации) |
| Метрики | `fw.verify`, `fw.exact_metrics`, `fw.grid_metrics` | EER, AUC, best acc, FMR/FNMR@0.5, FNMR@FMR=1e-3/1e-4 |
| Бутстрап | `fw.bootstrap_verify` | B=1000, BCa 95% CI, jackknife-ускорение |

**Субъект** — одна рука одного человека (левая и правая руки одного человека —
разные субъекты), как в статье.

**Конвейеры предобработки**: `P1` — минимальная (нормализация в [0,1]);
`P2` — маска руки (фон белый; для Bosphorus — специальная маска);
`P3` — маска + квадратный кроп; `P4` — инвертированная маска; `P5` — дампы
P2 (обучение без zoom-аугментации). Конвейер влияет только на то, из каких
дампов грузятся изображения (`{data_root}/{ds}__{infix}{code}[__{split}].vds`).

**Сиды сплитов.** Статья реплицирует все эксперименты на двух сидах
(42 — первичный, 2 — репликация). `fw.load_dataset(..., split_seed=42)`
реконструирует membership сплита из полного дампа алгоритмом
`train_val_test_split(seed=42)` (побитово совпадает со сплитами статьи);
`split_seed=2` читает исторические seed-2 сплит-дампы.

## Датасеты

Шесть баз статьи (реестр `fw.DATASET_REGISTRY`):

| Имя (алиасы) | Название | Субъектов | Изображений |
|---|---|---|---|
| `dorsalhandveins_db1` (`dhv`) | DHV DB1 | 276 | 1104 |
| `dorsalhandveins_db2` (`dhv2`) | DHV DB2 | 226 | 678 |
| `bosphorus` | Bosphorus | 200 | 1500 |
| `db350` (`350`) | DB350 | 350 | 6174 |
| `jilinVeins` (`jilin`, `jlu`) | JLU (raw) | 736 | 3680 |
| `hse3` (`yauza`) | YauzaDHV | 372 | 5580 |

```python
data = fw.load_dataset('jilin', split='test', pipeline='P1', components=('orig','hf'))
full = fw.load_dataset('bosphorus')                    # полный дамп (кросс-датасетный протокол)
```

**Кастомные датасеты.** Два пути:

```python
# (а) папка с подпапками-субъектами: root/<identity>/<image>
scanner = fw.FolderScanner('/path/to/db')
# (б) плоская папка, identity из имени файла регуляркой
scanner = fw.FolderScanner('/path/to/db', identity_regex=r'(\d+)_')

data = fw.scan_dataset(scanner, fw.preprocessing_dict('P1', components=('orig','hf','lf')),
                       name='mydb', n_workers=8)
```

Либо свой `DatabaseScanner` из vendored-ядра `dorsalnn` (наследуйтесь и
реализуйте `scan()`). Сплит по субъектам: `fw.train_val_test_split(users, seed=42)`.

**Пост-обработка VeinsData** (дополнительные эксперименты статьи):

```python
cl = data.apply_clahe()                    # CLAHE (clipLimit=3.0, тайлы 16x16)
up = data.upscale(2)                       # билинейный апскейл x2
sub = data.subsample_per_user(0.2, seed=123)  # «глубина выборки»: 20% кадров/субъекта
```

## Обучение ResNet-18 + ArcFace

```python
cfg = fw.ArcFaceConfig(epochs=100, batch_size=64,
                       model_path='my_{code}.model',     # {code} -> orig/hf/lf
                       info_dir='temp/my_history')        # история обучения (dill)
trainer = fw.ArcFaceTrainer(cfg)

# одиночный датасет
model, history = trainer.fit(train_data, val_data, component='orig')

# pooled-режим (объединение датасетов; CombinedBatchSampler — батчи однородны
# по разрешению, порядок перемешан между датасетами)
model, history = trainer.fit([train_dhv, train_bos], [val_dhv, val_bos], component='orig')
```

Гиперпараметры по умолчанию — конфигурация статьи (таблица Training
configuration): AdamW (lr 1e-4 backbone / 1e-3 голова, wd 5e-4), OneCycle
(pct_start 0.15), кросс-энтропия с label smoothing 0.1, AMP, аугментация
(поворот ±8°, сдвиг ±6%, масштаб [0.92,1.08], яркость ±0.15, контраст ±20%,
шум σ=0.02; опционально zoom 10–15% для маскированных серий —
`ArcFaceConfig(zoom=(0.10, 0.15))`). Отбор чекпоинта — по валидационному EER
(косинусная верификация на L2-нормализованных эмбеддингах, seeded-набор пар 1:10).

**ADC (adversarial domain confusion)** — дополнительный эксперимент статьи:
доменный классификатор (MLP 256→128→N_dom) через gradient reversal layer
(λ=1), вес доменного лосса 0.1:

```python
trainer = fw.ADCTrainer(fw.ADCConfig(epochs=100, domain_weight=0.1, grl_lambda=1.0,
                                     model_path='adc_{code}.model'))
model, history = trainer.fit([train_a, train_b, train_c],
                             [val_a, val_b, val_c], component='orig')  # >= 2 доменов
```

Экспорт эмбеддингов в историческом формате проекта:
`fw.export_embeddings(model, data, 'prefix_resnet18_orig_test.embeddings')`.

## Верификация

### Порог расстояния (без классификатора)

```python
res = fw.verify(emb, users, measures=['cos_multi', 'cos_orig'],
                protocol='capped', method='exact')
```

* `protocol`: `'strict'` (все genuine + 10× impostor, seeded), `'capped'`
  (все genuine + добор impostor до 500k, genuine прореживаются до 500k/11 при
  необходимости). Сэмплеры побитово совпадают с ноутбуками/скриптами проекта.
* `method`: `'exact'` (порядковые статистики, мидпойнты; AUC — точная
  Mann-Whitney) или `'grid'` (сетка 2001 порогов, стиль исходных ноутбуков).

Меры (модуль `fw.evaluation.distances`): `cos_multi` (среднее покомпонентных
косинусных расстояний — основная мера статьи), `cos_orig`, `cos_hf`, `cos_lf`,
`cosine_sum`, `cosine_concat`, `L{1,2,3}_{concat,mean,sum,orig}`,
`cosxL{1,2,3}[_orig]`. Алиасы: `'cosine'`, `'multi-variant cosine x L2'` и т.п.
(`fw.evaluation.distances.MEASURES_14_LEGACY`).

### XGBoost-классификатор пар

```python
# обучение (capped-протокол, scale_pos_weight=10, early stopping по AUCPR)
clf = fw.train_pair_classifier(train_emb, train_users, val_emb, val_users,
                               components='all', save_path='my_xgb.model')

# оценка (скор P(genuine) отображается в расстояние d = 1 - P)
res = fw.verify_classifier(clf, emb, users, protocol='capped', components='all')

# бутстрап схемы с классификатором: скоры на полной вселенной -> subject_bootstrap
from framework.evaluation.pairs import full_pair_universe
I, J, _ = full_pair_universe(users)
scores = {'xgb_multi': fw.classifier_scores(clf, emb, I, J)}
boot = fw.bootstrap_verify(None, users, measures=['xgb_multi'], scores=scores)
```

## Бутстрап и доверительные интервалы

```python
boot = fw.bootstrap_verify(emb, users, measures=['cos_multi'], B=1000, boot_seed=42)
mean, lo, hi = boot.ci('cos_multi', 'eer')          # BCa 95% CI

# комбинированный двухсидовый интервал (формулы статьи)
lo, hi, theta = boot_seed42.combine_with(boot_seed2, 'cos_multi', 'eer')

# точечное значение статьи — среднее bootstrap-средних двух сидов
value, lo, hi = fw.seed_average(boot_seed42, boot_seed2, 'cos_multi', 'eer')
```



## Модельный зоопарк

```python
fw.zoo_summary()                # сводка доступности дампов (лежат в weights/ или нет)
fw.zoo_table()                  # все записи; fw.zoo_table(scenario='loo') — фильтр

models = fw.load_pretrained(datasets=['dorsalhandveins_db1', 'bosphorus', 'db350',
                                      'jilinVeins', 'hse3'],
                            component='all')        # multi-модель статьи (сид 42)
models = fw.load_pretrained(datasets=['dhv'], pipeline='P2', seed=2, component='all')
model  = fw.load_entry('adc_withbosphorus', component='orig')   # по имени записи
clf    = fw.load_pair_classifier(datasets=['dhv'], components='all')
```

Семейства записей (`scenario`; в скобках — конвейеры и сиды):

| Семейство | Записей | Содержание |
|---|---|---|
| `single` | 24 | одиночные доноры (P1/P2 × сиды 42/2) |
| `multi` | 4 | полное объединение 5 датасетов (P1/P2 × сиды 42/2) |
| `loo` | 20 | LOO серии A (5 объединений из четырёх) и B (4 из трёх, без Bosphorus), оба сида; +2 частичные P2-модели |
| `clahe-cross` | 24 | cross-dataset CLAHE-реэксперимент (6 доноров × P1/P2 × сиды; state_dict, 50 эпох) |
| `adc` | 2 | pooled ADC (объединение 5 / 4 без Bosphorus) |
| `clahe-pooled` | 4 | pooled CLAHE и CLAHE+ADC (5 / 4 датасета) |
| `adc-loo` | 12 | LOO-серия ADC/CLAHE/ADC+CLAHE (4 held-out × 3 плеча) |
| `upscale` | 3 | pooled с апскейлом Bosphorus ×1/×2/×3 |
| `depth` | 2 | YauzaDHV full (~15 кадров) / reduced (~3 кадра) |
| `classic` | 1 | CLFMODEL.BIN (SIFT-FLANN-ADV6-MLP) |

По записи — модель на каждый компонент (`orig`/`hf`/`lf`, ~45 МБ) и, для
большинства, XGBoost-классификаторы пар (fused/orig). Форматы: whole-model
pickle (`kind='whole'`) и state_dict (`kind='state'` — число классов/доменов
выводится из форм тензоров при загрузке).

`load_pretrained(datasets=...)` сопоставляет список датасетов (порядок не
важен, имена или алиасы) записи основных серий; параметры `pipeline`
(по умолчанию `'P1'`), `seed` (по умолчанию `42`) и `series`
(`'base' | 'adc' | 'clahe' | 'clahe_adc'`) уточняют выбор. Любую запись можно
загрузить и по имени: `fw.load_entry('multi_clahe_nobosphorus')`.

Веса лежат **плоско** в `framework/models/weights/`; реестр:
`framework/models/zoo.py`. Чекпоинты — dill/torch pickle
(`torch.load(weights_only=False)`): загружайте только артефакты этого
репозитория.

## Сценарные эксперименты (`fw.experiments`)

Модуль `framework/experiments.py` — «клей» для скриптов воспроизведения:

```python
data = fw.load_target('bosphorus', split=None, pipeline='P1', split_seed=42)  # полный дамп
emb, users = fw.embed_cell('dhv', data, cache_path='cache/bos_by_dhv.emb')    # resume-safe
boot = fw.bootstrap_cell(emb, users, fw.MEASURES_DIST, B=1000,
                         cache_path='cache/bos_by_dhv.boot')
value, lo, hi = fw.cell_value({42: boot42, 2: boot2}, 'cos_multi', 'eer')     # среднее сидов + CI
```

Эмбеддинги кэшируются в `.npz`, результаты бутстрапа — в `.boot.json` +
`.reps.npz`; прерванный многочасовой прогон продолжается с места.

## Демонстрационные ноутбуки

`framework/notebooks/`:

1. `01_quickstart.ipynb` — данные → зоопарк → эмбеддинги → метрики → бутстрап;
2. `02_train_arcface.ipynb` — обучение (100 эпох) и pooled-режим;
3. `03_classic_adv6.ipynb` — классический пайплайн end-to-end;
4. `04_protocols_zoo.ipynb` — протоколы, панель 14 мер, XGBoost, зоопарк и LOOCV.

`framework/notebooks/experiments/` — полное воспроизведение сценариев статьи по весам зоопарка,
resume-safe (дисковый кэш `_cache/`):

1. `01_in_dataset.ipynb` — таблицы EER/AUC/acc и операционных точек
   (обе схемы, fusion/orig, P1/P2, среднее двух сидов + комбинированные CI);
2. `02_cross_dataset.ipynb` — тепловые карты EER (distance/XGBoost) и
   FNMR@FMR=1e-3 по матрице «донор × цель»;
3. `03_multi_union.ipynb` — full union: операционные точки на combined-сплите,
   EER по целям, ROC-кривые;
4. `04_loo.ipynb` — leave-one-dataset-out: zero-shot EER серий A/B + референсы
   (лучший донор, full union), столбчатая диаграмма;
5. `05_additional_experiments.ipynb` — ADC, CLAHE (pooled, LOO, cross-dataset),
   апскейл Bosphorus, глубина обучающей выборки.

## Классический пайплайн (SIFT-FLANN-ADV6)

```python
pipe = fw.SiftAdv6Pipeline()

# сигнатуры: из сырых изображений...
sig = pipe.extract(scanner, n_workers=8)
# ...или из готового .vds-дампа проекта
sig = fw.SiftAdv6Pipeline.from_veins_dataset(VeinsDataset.load_dump('bosphorus__ROI__AT__SIFT.vds'))

X_train, y_train = pipe.build_pair_dataset(sig_train, protocol='strict')
pipe.train_classifier(X_train, y_train, X_val, y_val, epochs=100)
res = pipe.verify(sig_test, protocol='strict')   # те же метрики
```

Цепочка предобработки: ROI → маска → denoise → equalize → adaptive threshold → SIFT;
признаки — `dorsalnn.core.features.Advanced` (6-мерные); классификатор —
`Adv6ClassifierNet` (6→256→128→2, GELU, LogSoftmax). Историческая модель
`CLFMODEL.BIN` доступна в зоопарке (`fw.SiftAdv6Pipeline().load(path)`).



## Структура пакета

```
framework/
├── __init__.py              # единый API (re-exports)
├── README.md
├── dorsalnn/                # vendored-ядро: enums, processing, ROI, SIFT,
│   │                        #   признаки, классификаторы, сканеры датасетов
│   ├── core/
│   └── datasets/
├── data/
│   ├── datasets.py          # VeinsData, реестр, load_dataset (split_seed),
│   │                        #   apply_clahe/upscale/subsample, FolderScanner, сплиты
│   └── preprocessing.py     # конвейеры P1–P5, маски, FFT-компоненты, CLAHE
├── models/
│   ├── embedding.py         # ResNet18Backbone / ArcMarginProduct / EmbeddingModel /
│   │                        #   ADCEmbeddingModel (GRL + DomainClassifier)
│   ├── classic.py           # SiftAdv6Pipeline, Adv6ClassifierNet, SignatureData
│   ├── zoo.py               # модельный зоопарк (реестр, load_*, summary)
│   └── weights/             # веса (плоско; скачиваются с lab329.net/biometrics)
├── training/
│   ├── arcface.py           # ArcFaceConfig, ArcFaceTrainer, CombinedBatchSampler
│   ├── adc.py               # ADCConfig, ADCTrainer (доменная путаница)
│   ├── augmentation.py      # GPU-аугментация батчей
│   └── xgboost.py           # XGBoost-классификатор пар
├── evaluation/
│   ├── pairs.py             # сэмплеры пар (strict / capped / full)
│   ├── distances.py         # 24 меры расстояний
│   ├── metrics.py           # exact / grid метрики, VerificationResult
│   ├── bootstrap.py         # субъектный бутстрап + BCa + combined CI
│   └── verify.py            # embed / verify / verify_classifier / classifier_scores
├── experiments.py           # сценарные ячейки (данные->эмбеддинги->бутстрап, кэш)
├── notebooks/               # 4 демо-ноутбука + experiments/ (5 сценарных)
└── tests/                   # pytest: модульные + согласованность (slow)
```


