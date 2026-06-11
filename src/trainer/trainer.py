"""训练循环 — 封装训练/验证/日志/保存/EMA"""
import os, time, torch
from pathlib import Path
from torch.cuda.amp import GradScaler, autocast
from src.perception.head import DetectionLoss, make_anchors, dist2bbox


class EMA:
    def __init__(self, model, decay=0.9999):
        self.model = model; self.decay = decay
        self.shadow = {}; self.backup = {}
    def register(self):
        for n, p in self.model.named_parameters():
            if p.requires_grad: self.shadow[n] = p.data.clone()
    def update(self, model):
        with torch.no_grad():
            for n, p in model.named_parameters():
                if p.requires_grad and n in self.shadow:
                    self.shadow[n] = self.decay * self.shadow[n] + (1 - self.decay) * p.data
    def apply_shadow(self):
        for n, p in self.model.named_parameters():
            if p.requires_grad and n in self.shadow:
                self.backup[n] = p.data.clone(); p.data.copy_(self.shadow[n])
    def restore(self):
        for n, p in self.model.named_parameters():
            if n in self.backup: p.data.copy_(self.backup[n])
        self.backup = {}


class Trainer:
    def __init__(self, model, cfg, device):
        self.model = model.to(device); self.cfg = cfg; self.device = device
        self.epoch = 0; self.best_map = 0.0
        import yaml
        tcfg = cfg.get('train', {})
        lr = tcfg.get('lr', 0.01); mom = tcfg.get('momentum', 0.937)
        wd = tcfg.get('weight_decay', 5e-4)
        decay_p, no_decay_p = [], []
        for n, p in model.named_parameters():
            if not p.requires_grad: continue
            if p.ndim == 1 or n.endswith('.bias'): no_decay_p.append(p)
            else: decay_p.append(p)
        self.optimizer = torch.optim.SGD([
            {'params': decay_p, 'weight_decay': wd},
            {'params': no_decay_p, 'weight_decay': 0}
        ], lr=lr, momentum=mom, nesterov=True)
        self.scheduler = None
        self.scaler = GradScaler(enabled=cfg.get('device', {}).get('amp', True))
        ed = cfg.get('ema', {}).get('decay', 0)
        self.ema = EMA(model, ed) if ed > 0 else None
        if self.ema: self.ema.register()
        nc = cfg['model'].get('nc', 10)
        rm = cfg['loss'].get('reg_max', 16)
        self.criterion = DetectionLoss(nc=nc, reg_max=rm)
        lp = cfg.get('log', {})
        self.log_dir = Path(lp.get('project', 'runs/train')) / lp.get('name', 'exp')
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_interval = lp.get('log_interval', 10)
        self.save_interval = lp.get('save_interval', 10)
        with open(self.log_dir / 'config.yaml', 'w') as f: yaml.dump(cfg, f)
        self.writer = None
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(str(self.log_dir))
        except: pass

    def _build_scheduler(self, steps):
        import math
        scfg = self.cfg.get('scheduler', {})
        total = self.cfg.get('train', {}).get('epochs', 300) * steps
        warm = scfg.get('warmup_epochs', 3) * steps
        lrf = self.cfg.get('lrf', 0.01)
        name = scfg.get('name', 'cosine')
        def fn(s):
            if s < warm: return 0.1 + 0.9 * s / max(warm, 1)
            p = (s - warm) / max(total - warm, 1)
            if name == 'cosine': return lrf + (1 - lrf) * (1 + math.cos(math.pi * p)) / 2
            return 1.0 - p * (1 - lrf)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, fn)

    def train_epoch(self, loader):
        self.model.train()
        acc = {'loss_cls': 0., 'loss_iou': 0., 'loss_dfl': 0., 'loss': 0.}
        nb = len(loader)
        if self.scheduler is None: self._build_scheduler(nb)
        for bi, (imgs, targets) in enumerate(loader):
            imgs = imgs.to(self.device)
            targets = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in targets.items()}
            with autocast(enabled=self.scaler.is_enabled()):
                cls_outs, reg_outs = self.model(imgs)
                strides = [8, 16, 32]
                all_boxes, all_ap, all_s = [], [], []
                for co, ro, s in zip(cls_outs, reg_outs, strides):
                    _, _, h, w = co.shape
                    ap = make_anchors([(h, w)], [s])
                    bx = dist2bbox(ro, ap)
                    all_boxes.append(bx)
                    all_ap.append(ap)
                    all_s.append(torch.full((ap.shape[0], 1), s, device=self.device))
                boxes = torch.cat(all_boxes, dim=-1)
                ap = torch.cat(all_ap, dim=0)
                st = torch.cat(all_s, dim=0)
                ld = self.criterion(list(zip(cls_outs, reg_outs)), targets, boxes, ap, st)
                loss = (ld['loss_cls'] * self.cfg.get('loss', {}).get('cls', 0.5) +
                        ld['loss_iou'] * self.cfg.get('loss', {}).get('box', 7.5) +
                        ld['loss_dfl'] * self.cfg.get('loss', {}).get('dfl', 1.5))
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad()
            if self.scheduler: self.scheduler.step()
            if self.ema: self.ema.update(self.model)
            for k in acc: acc[k] += ld.get(k, torch.tensor(0.)).item()
            if bi % self.log_interval == 0 and bi > 0:
                print(f"  [{self.epoch:3d}] Batch {bi:4d}/{nb:4d} | Loss {loss.item():.3f} | LR {self.optimizer.param_groups[0]['lr']:.6f}")
        return {k: v / nb for k, v in acc.items()}

    @torch.no_grad()
    def validate(self, loader):
        self.model.eval()
        if self.ema: self.ema.apply_shadow()
        ct = self.cfg.get('val', {}).get('conf_threshold', 0.001)
        total = 0
        for imgs, _ in loader:
            imgs = imgs.to(self.device)
            co, ro = self.model(imgs)
            for c in co: total += (c.sigmoid() > ct).sum().item()
        if self.ema: self.ema.restore()
        print(f"  Validation: {total} detections")
        return {'detections': total, 'mAP': 0.}

    def save_checkpoint(self, is_best=False):
        ckpt = {
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_map': self.best_map,
        }
        if self.ema: ckpt['ema_shadow'] = self.ema.shadow
        torch.save(ckpt, self.log_dir / 'last.pt')
        if is_best: torch.save(ckpt, self.log_dir / 'best.pt')
        print(f"  Checkpoint saved (epoch {self.epoch})")

    def fit(self, train_loader, val_loader, epochs=None):
        if epochs is None: epochs = self.cfg.get('train', {}).get('epochs', 300)
        t0 = time.time()
        for ep in range(self.epoch, epochs):
            self.epoch = ep
            tm = self.train_epoch(train_loader)
            if self.writer:
                self.writer.add_scalar('train/loss', tm['loss'], ep)
                self.writer.add_scalar('train/lr', self.optimizer.param_groups[0]['lr'], ep)
            vm = None
            if (ep + 1) % self.cfg.get('val', {}).get('interval', 10) == 0:
                vm = self.validate(val_loader)
                if self.writer and vm: self.writer.add_scalar('val/detections', vm['detections'], ep)
            el = time.time() - t0
            eta = el / (ep + 1) * (epochs - ep - 1) if ep > 0 else 0
            print(f"Epoch {ep:3d}/{epochs:3d} | Loss {tm['loss']:.4f} | LR {self.optimizer.param_groups[0]['lr']:.6f} | {el:.0f}s")
            if (ep + 1) % self.save_interval == 0 or ep == epochs - 1:
                is_best = vm and vm['mAP'] > self.best_map if vm else False
                if is_best: self.best_map = vm['mAP']
                self.save_checkpoint(is_best=is_best)
        self.save_checkpoint(is_best=True)
        if self.writer: self.writer.close()
        print(f"Training complete! Best mAP: {self.best_map:.4f}")
