"""Vendored-ядро пакета ``dorsalnn`` (проект biometrics).

Точная копия модулей ``dorsalnn`` из исходного исследовательского
репозитория: перечисления (:mod:`globals`), конвейер обработки изображений
(:mod:`core.processing`), ROI (:mod:`core.roi`), сигнатуры/признаки
(:mod:`core.signatures`, :mod:`core.features`), классические модели
(:mod:`core.models`), классификаторы (:mod:`core.classifiers`) и сканеры
датасетов (:mod:`datasets`). Копия нужна, чтобы пакет ``framework`` был
самодостаточным и чтобы исторические dill/torch-дампы проекта
(``.vds``, ``CLFMODEL.BIN``) десериализовались по тем же dotted-путям
(``dorsalnn.core.processing.Img`` и т.п.).

:mod:`framework` при импорте регистрирует этот подпакет в ``sys.modules``
под верхнеуровневым именем ``dorsalnn``, поэтому все абсолютные импорты
вида ``from dorsalnn.globals import HandMode`` продолжают работать.
"""
