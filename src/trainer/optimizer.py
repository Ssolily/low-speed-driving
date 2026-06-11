"""优化器与学习率调度器"""

import math
import torch
from torch import optim


def build_optimizer(model, cfg):
    """构建优化器

    Args:
        model: nn.Module
        cfg: 训练配置 dict

    Returns:
        optimizer
    """
    name = cfg.get('optimizer', {}).get('name', 'SGD')
    lr = cfg.get('lr', 0.01)
    momentum = cfg.get('momentum', 0.937)
    weight_decay = cfg.get('weight_decay', 5e-4)

    # 区分权重衰减: BN/bias 不做 decay
    decay, no_decay = [], []
    for name_p, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 1 or name_p.endswith('.bias'):
            no_decay.append(p)
        else:
            decay.append(p)

    if name == 'AdamW':
        optimizer = optim.AdamW([
            {'params': decay, 'weight_decay': weight_decay},
            {'params': no_decay, 'weight_decay': 0.0},
        ], lr=lr, betas=(momentum, 0.999))
    else:
        optimizer = optim.SGD([
            {'params': decay, 'weight_decay': weight_decay},
            {'params': no_decay, 'weight_decay': 0.0},
        ], lr=lr, momentum=momentum, nesterov=True)

    return optimizer


def build_scheduler(optimizer, cfg, epochs, steps_per_epoch):
    """构建学习率调度器

    Args:
        optimizer: 优化器
        cfg: 训练配置 dict
        epochs: 总epoch数
        steps_per_epoch: 每个epoch的step数

    Returns:
        scheduler (LambdaLR)
    """
    name = cfg.get('scheduler', {}).get('name', 'cosine')
    warmup_epochs = cfg.get('scheduler', {}).get('warmup_epochs', 3)
    lrf = cfg.get('lrf', 0.01)
    warmup_steps = warmup_epochs * steps_per_epoch
    total_steps = epochs * steps_per_epoch

    def lr_lambda(step):
        if step < warmup_steps:
            return 0.1 + 0.9 * step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        if name == 'cosine':
            return lrf + (1 - lrf) * (1 + math.cos(math.pi * progress)) / 2
        else:
            return 1.0 - progress * (1 - lrf)

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
