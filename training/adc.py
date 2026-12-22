"""Доменно-адверсариальное обучение (ADC/DANN) — дополнительный эксперимент
статьи (Section «Adversarial domain confusion», Ganin & Lempitsky, 2015).

К pooled-обучению ResNet-18 + ArcFace добавляется доменный классификатор
(MLP 256 -> 128 -> N_dom, ReLU, dropout 0.3), подключённый к эмбеддингу через
gradient reversal layer (GRL, lambda=1): полный лосс

    L = L_id + w_dom * L_dom,

где L_id — кросс-энтропия ArcFace с label smoothing, L_dom — кросс-энтропия
доменного классификатора по меткам датасета, w_dom = 0.1. Оптимизатор,
расписание, аугментация и отбор лучшего чекпоинта (pooled val EER) —
идентичны базовому протоколу (:class:`ArcFaceTrainer`).

Доменная голова участвует только в обучении и отбрасывается на инференсе:
эмбеддинги — «сырые» выходы backbone, как у базовой модели.
"""
from dataclasses import dataclass

import torch
import torch.nn as nn

from ..models.embedding import ADCEmbeddingModel
from .arcface import ArcFaceConfig, ArcFaceTrainer


@dataclass
class ADCConfig(ArcFaceConfig):
    """Гиперпараметры ADC-обучения (умолчания — конфигурация статьи)."""
    domain_weight: float = 0.1   # вес доменного лосса w_dom
    grl_lambda: float = 1.0      # lambda gradient reversal layer


class ADCTrainer(ArcFaceTrainer):
    """Pooled-обучение :class:`ADCEmbeddingModel` по протоколу статьи.

    Обучение требует как минимум два домена (датасета): ``fit`` принимает
    списки VeinsData (train/val), как в pooled-режиме базового тренера.

    :param config: :class:`ADCConfig`
    """

    _return_domains = True

    def __init__(self, config: ADCConfig = None):
        super().__init__(config or ADCConfig())

    def fit(self, train, val, component='orig'):
        if not isinstance(train, (list, tuple)) or len(train) < 2:
            raise ValueError(
                'ADC-обучение требует pooled-режим: список из >= 2 VeinsData '
                '(по одному на домен/датасет)')
        return super().fit(train, val, component=component)

    def _build_model(self, n_classes, n_domains=0):
        cfg = self.config
        return ADCEmbeddingModel(num_classes=n_classes, num_domains=n_domains,
                                 embedding_dim=cfg.embedding_dim,
                                 s=cfg.arcface_s, m=cfg.arcface_m,
                                 pretrained=cfg.pretrained,
                                 grl_lambda=cfg.grl_lambda)

    def _param_groups(self, model):
        cfg = self.config
        return [{'params': model.embedding_net.parameters(), 'lr': cfg.lr_backbone},
                {'params': model.margin_head.parameters(), 'lr': cfg.lr_head},
                {'params': model.domain_head.parameters(), 'lr': cfg.lr_head}]

    def _batch_loss(self, model, criterion, x, y, domains):
        cfg = self.config
        id_logits, domain_logits = model(x, labels=y, domain_labels=domains)
        loss = criterion(id_logits, y) \
            + cfg.domain_weight * nn.functional.cross_entropy(domain_logits, domains)
        return loss, id_logits
