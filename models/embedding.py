"""Нейросетевые модели эмбеддингов: ResNet-18 + ArcFace.

Каноническое определение классов модели проекта. Исторически эти классы
определялись прямо в ноутбуках ``2-learn-*-resnet18-arc-xboost.ipynb`` и
дублировались в скриптах ``temp/seed2/train_all.py`` и
``temp/loocv/loocv_common.py``; обученные чекпоинты (whole-model pickle)
ссылаются на классы в ``__main__``. Здесь те же классы определены один раз,
а :mod:`framework.models.zoo` при загрузке старых чекпоинтов временно
связывает их с пространством ``__main__``.

Архитектура (в точности как в статье):
    * ResNet-18, предобученный на ImageNet; первая свёртка 7x7 усреднена по
      каналам RGB до одного канала (NIR-изображения);
    * классификационная голова заменена на Dropout(p=0.3) + Linear(512 -> 256);
    * благодаря global average pooling сеть принимает исходное разрешение
      каждого датасета (без resize до 224x224);
    * ArcFace-голова с масштабом s=32 и угловым отступом m=0.5 участвует
      только в обучении; на инференсе используются «сырые» выходы backbone
      (без L2-нормализации) — нормализация выполняется явно на этапе метрик.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class ResNet18Backbone(nn.Module):
    """ResNet-18, адаптированный к одноканальным изображениям вен.

    Первая свёртка свёрнута до одного канала усреднением предобученных
    RGB-весов, поэтому бо́льшая часть ImageNet-признаков сохраняется.

    :param embedding_dim: размерность эмбеддинга (по умолчанию 256)
    :param pretrained: использовать ImageNet-предобученные веса
    :param p_dropout: вероятность dropout перед последним линейным слоем
    """

    def __init__(self, embedding_dim=256, pretrained=True, p_dropout=0.3):
        super().__init__()
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        base = torchvision.models.resnet18(weights=weights)

        w1 = base.conv1.weight.data.mean(dim=1, keepdim=True) if pretrained else None
        base.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        if pretrained:
            base.conv1.weight.data = w1

        self.stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
        self.layer1, self.layer2 = base.layer1, base.layer2
        self.layer3, self.layer4 = base.layer3, base.layer4
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(p_dropout)
        self.fc = nn.Linear(512, embedding_dim)

    def forward(self, x):
        x = (x - 0.5) / 0.5  # в проекте изображения подаются в диапазоне [0, 1]
        x = self.stem(x)
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        x = torch.flatten(self.pool(x), 1)
        return self.fc(self.dropout(x))

    def get_embedding(self, x):
        return self.forward(x)


class ArcMarginProduct(nn.Module):
    """ArcFace-голова: аддитивный угловой отступ на целевом логите.

    :param in_features: размерность эмбеддинга
    :param out_features: число классов (субъектов в обучающей выборке)
    :param s: масштаб логитов
    :param m: угловой отступ (радианы)
    :param easy_margin: вариант easy margin
    """

    def __init__(self, in_features, out_features, s=32.0, m=0.5, easy_margin=False):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)
        self.s, self.m, self.easy_margin = s, m, easy_margin
        self.cos_m, self.sin_m = math.cos(m), math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

    def forward(self, x, labels):
        cosine = F.linear(F.normalize(x, dim=1), F.normalize(self.weight, dim=1))
        sine = torch.sqrt(torch.clamp(1.0 - cosine ** 2, min=0.0, max=1.0))
        phi = cosine * self.cos_m - sine * self.sin_m
        if self.easy_margin:
            phi = torch.where(cosine > 0, phi, cosine)
        else:
            phi = torch.where(cosine > self.th, phi, cosine - self.mm)
        one_hot = F.one_hot(labels, num_classes=self.weight.size(0)).float()
        logits = one_hot * phi + (1.0 - one_hot) * cosine
        return logits * self.s


class EmbeddingModel(nn.Module):
    """Backbone + ArcFace-голова.

    Голова ArcFace обучается на L2-нормализованных эмбеддингах; инференс
    использует «сырые» выходы backbone (``embedding_net``) без нормализации.

    :param num_classes: число классов (субъектов) в обучении
    :param embedding_dim: размерность эмбеддинга
    :param s: масштаб ArcFace
    :param m: угловой отступ ArcFace
    :param pretrained: ImageNet-предобученный backbone
    """

    def __init__(self, num_classes, embedding_dim=256, s=32.0, m=0.5, pretrained=True):
        super().__init__()
        self.embedding_net = ResNet18Backbone(embedding_dim=embedding_dim, pretrained=pretrained)
        self.margin_head = ArcMarginProduct(embedding_dim, num_classes, s=s, m=m)

    def forward(self, x, labels=None):
        embedding = self.embedding_net(x)
        if labels is None:
            return embedding  # инференс: «сырой» выход backbone без нормализации
        return self.margin_head(embedding, labels)  # голова сама нормализует

    def get_embedding(self, x):
        return self.forward(x)


# ------------------------------------------------------------------ ADC (DANN)

class GradientReversalFunction(torch.autograd.Function):
    """Тождество на прямом проходе; градиент * (-lambda) на обратном."""

    @staticmethod
    def forward(ctx, x, lambda_):
        ctx.lambda_ = lambda_
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lambda_, None


class GradientReversalLayer(nn.Module):
    """Gradient Reversal Layer (GRL) адверсариальной доменной путаницы
    (adversarial domain confusion, Ganin & Lempitsky, 2015)."""

    def __init__(self, lambda_=1.0):
        super().__init__()
        self.lambda_ = lambda_

    def forward(self, x):
        return GradientReversalFunction.apply(x, self.lambda_)


class DomainClassifier(nn.Module):
    """MLP-классификатор домена (датасета-источника) по эмбеддингу:
    256 -> 128 -> N_dom с ReLU и dropout 0.3 (как в ADC-экспериментах статьи).

    :param in_features: размерность эмбеддинга
    :param num_domains: число доменов (датасетов обучающего объединения)
    """

    def __init__(self, in_features, num_domains):
        super().__init__()
        self.fc1 = nn.Linear(in_features, in_features // 2)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(in_features // 2, num_domains)

    def forward(self, x):
        return self.fc2(self.dropout(self.relu(self.fc1(x))))


class ADCEmbeddingModel(nn.Module):
    """EmbeddingModel + доменный классификатор через GRL.

    Backbone обучается одновременно разделять идентичности (ArcFace) и делать
    домены неразличимыми (доменный классификатор, градиент которого
    разворачивается GRL). Доменная голова участвует только в обучении и на
    инференсе отбрасывается; эмбеддинги — «сырые» выходы backbone, как у
    базовой модели.

    :param num_classes: число классов (субъектов) в обучении
    :param num_domains: число доменов (датасетов) обучающего объединения
    :param embedding_dim: размерность эмбеддинга
    :param s: масштаб ArcFace
    :param m: угловой отступ ArcFace
    :param pretrained: ImageNet-предобученный backbone
    :param grl_lambda: вес разворота градиента GRL (1.0 в статье)
    """

    def __init__(self, num_classes, num_domains, embedding_dim=256,
                 s=32.0, m=0.5, pretrained=True, grl_lambda=1.0):
        super().__init__()
        self.embedding_net = ResNet18Backbone(embedding_dim=embedding_dim,
                                              pretrained=pretrained)
        self.margin_head = ArcMarginProduct(embedding_dim, num_classes, s=s, m=m)
        self.grl = GradientReversalLayer(lambda_=grl_lambda)
        self.domain_head = DomainClassifier(embedding_dim, num_domains)

    def forward(self, x, labels=None, domain_labels=None):
        embedding = self.embedding_net(x)
        arcface_logits = self.margin_head(embedding, labels) \
            if labels is not None else None
        domain_logits = self.domain_head(self.grl(embedding)) \
            if domain_labels is not None else None
        return arcface_logits, domain_logits

    def get_embedding(self, x):
        return self.embedding_net(x)



# Классы, необходимые для распаковки исторических чекпоинтов проекта
# (whole-model pickle со ссылками на __main__).
LEGACY_CLASS_NAMES = ('ResNet18Backbone', 'ArcMarginProduct', 'EmbeddingModel')


def bind_to_main(namespace=None, extra=None):
    """Связать классы модели с пространством ``__main__`` (для unpickling).

    Старые чекпоинты ``resnet18_arcface_*.model`` сериализованы как объекты
    классов из ``__main__``; при загрузке таких файлов нужно, чтобы имена
    :data:`LEGACY_CLASS_NAMES` разрешались в ``__main__``. Функция выставляет
    эти имена и возвращает словарь прежних значений для восстановления.

    :param namespace: словарь пространства ``__main__`` (по умолчанию берётся
        автоматически)
    :param extra: необязательный dict {имя: класс} с дополнительными
        классами для связывания (например Adv6ClassifierNet)
    :return: dict прежних значений (передайте в :func:`restore_main`)
    """
    import __main__

    if namespace is None:
        namespace = __main__.__dict__
    mapping = {
        'ResNet18Backbone': ResNet18Backbone,
        'ArcMarginProduct': ArcMarginProduct,
        'EmbeddingModel': EmbeddingModel,
    }
    if extra:
        mapping.update(extra)
    previous = {name: namespace.get(name, None) for name in mapping}
    namespace.update(mapping)
    return previous


def restore_main(previous, namespace=None):
    """Восстановить пространство ``__main__`` после :func:`bind_to_main`."""
    import __main__

    if namespace is None:
        namespace = __main__.__dict__
    for name, value in previous.items():
        if value is None:
            namespace.pop(name, None)
        else:
            namespace[name] = value


def load_embedding_model(path, map_location=None, weights_only=False, extra=None):
    """Загрузить чекпоинт EmbeddingModel (новый или исторический формат).

    :param path: путь к ``*.model`` (whole-model torch pickle)
    :param map_location: устройство для torch.load
    :param weights_only: режим torch.load (для старых чекпоинтов нужен False)
    :param extra: дополнительные классы {имя: класс} для unpickling
    :return: :class:`EmbeddingModel` (или совместимый nn.Module)
    """
    previous = bind_to_main(extra=extra)
    try:
        model = torch.load(path, map_location=map_location, weights_only=weights_only)
    finally:
        restore_main(previous)
    return model


def load_state_dict_model(path, map_location=None, strict=True):
    """Загрузить чекпоинт формата state_dict (``*_best.model``, ``best_*.pt``).

    Конструирует :class:`EmbeddingModel` (или :class:`ADCEmbeddingModel`,
    если в state_dict есть ключи ``domain_head.*``) с числом классов и
    доменов, выведенным из форм тензоров, и загружает веса.

    :param path: путь к state_dict (torch.save словаря тензоров)
    :param map_location: устройство для torch.load
    :param strict: режим load_state_dict
    :return: :class:`EmbeddingModel` или :class:`ADCEmbeddingModel` (eval)
    """
    state = torch.load(path, map_location='cpu', weights_only=True)
    num_classes = int(state['margin_head.weight'].shape[0])
    if any(k.startswith('domain_head.') for k in state):
        num_domains = int(state['domain_head.fc2.weight'].shape[0])
        model = ADCEmbeddingModel(num_classes=num_classes,
                                  num_domains=num_domains, pretrained=False)
    else:
        model = EmbeddingModel(num_classes=num_classes, pretrained=False)
    model.load_state_dict(state, strict=strict)
    if map_location is not None:
        model = model.to(map_location)
    model.eval()
    return model
