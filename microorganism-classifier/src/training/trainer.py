import os

import numpy as np
import torch
from tqdm import tqdm

from src.evaluation.metrics import compute_metrics, per_class_f1


class Trainer:
    """Training loop with macro-F1 model selection and staged backbone unfreeze."""

    def __init__(self, model, train_loader, val_loader, criterion,
                 optimizer, device, scheduler=None, checkpoint_dir='checkpoints',
                 num_classes=None, class_names=None, grad_clip=1.0,
                 amp=True, freeze_backbone_epochs=0, early_stop_patience=10):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        self.num_classes = num_classes or len(class_names)
        self.class_names = class_names
        self.grad_clip = grad_clip
        self.freeze_backbone_epochs = freeze_backbone_epochs
        self.early_stop_patience = early_stop_patience

        # Autocast is CUDA-only in practice; MPS support for fp16 training is
        # incomplete, so it is disabled there rather than failing mid-epoch.
        self.amp = amp and device.type == 'cuda'
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.amp)

        self.train_losses = []
        self.val_losses = []
        self.train_accs = []
        self.val_accs = []
        self.val_f1s = []
        self.best_val_f1 = 0.0
        self.best_val_acc = 0.0
        self.best_epoch = -1
        self.start_epoch = 0
        self._epochs_without_improvement = 0

    def train_epoch(self, epoch):
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch + 1} [train]')
        for step, (images, labels) in enumerate(pbar, start=1):
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast('cuda', enabled=self.amp):
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)

            self.scaler.scale(loss).backward()
            if self.grad_clip:
                # Unscale first, or the clip threshold is applied to scaled
                # gradients and effectively does nothing.
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            pbar.set_postfix({
                'loss': f'{running_loss / step:.4f}',
                'acc': f'{100. * correct / total:.2f}%',
            })

        return running_loss / len(self.train_loader), 100. * correct / total

    @torch.no_grad()
    def validate(self, epoch=None):
        self.model.eval()
        running_loss = 0.0
        all_preds = []
        all_labels = []

        desc = 'validate' if epoch is None else f'Epoch {epoch + 1} [val]'
        for images, labels in tqdm(self.val_loader, desc=desc):
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            outputs = self.model(images)
            running_loss += self.criterion(outputs, labels).item()

            all_preds.append(outputs.argmax(1).cpu().numpy())
            all_labels.append(labels.cpu().numpy())

        y_pred = np.concatenate(all_preds)
        y_true = np.concatenate(all_labels)
        metrics = compute_metrics(y_true, y_pred, self.num_classes)

        return running_loss / len(self.val_loader), metrics, y_true, y_pred

    def train(self, num_epochs):
        for epoch in range(self.start_epoch, num_epochs):
            # The transformer is randomly initialised. Letting its early,
            # high-magnitude gradients reach the pretrained CNN destroys the
            # features that made pretraining worthwhile, so hold the backbone
            # still until the head has settled.
            if self.freeze_backbone_epochs:
                should_freeze = epoch < self.freeze_backbone_epochs
                self.model.freeze_backbone(should_freeze)
                if epoch == 0:
                    print(f'Backbone frozen for {self.freeze_backbone_epochs} epochs')
                elif epoch == self.freeze_backbone_epochs:
                    print('Backbone unfrozen')

            train_loss, train_acc = self.train_epoch(epoch)
            val_loss, metrics, y_true, y_pred = self.validate(epoch)

            self.train_losses.append(train_loss)
            self.train_accs.append(train_acc)
            self.val_losses.append(val_loss)
            self.val_accs.append(metrics['accuracy'])
            self.val_f1s.append(metrics['macro_f1'])

            print(f'  train loss {train_loss:.4f}  acc {train_acc:.2f}%')
            print(f'  val   loss {val_loss:.4f}  acc {metrics["accuracy"]:.2f}%  '
                  f'macro-F1 {metrics["macro_f1"]:.2f}%')

            if self.scheduler:
                self.scheduler.step()

            # Select on macro-F1, not accuracy: accuracy will happily reward a
            # model that abandons the rarest classes.
            if metrics['macro_f1'] > self.best_val_f1:
                self.best_val_f1 = metrics['macro_f1']
                self.best_val_acc = metrics['accuracy']
                self.best_epoch = epoch
                self._epochs_without_improvement = 0
                self.save_checkpoint('best_model.pth', epoch)
                print(f'  saved best model (macro-F1 {metrics["macro_f1"]:.2f}%)')

                if self.class_names:
                    f1s = per_class_f1(y_true, y_pred, self.num_classes)
                    worst = np.argsort(f1s)[:3]
                    print('  weakest classes: ' + ', '.join(
                        f'{self.class_names[i]} {f1s[i]:.1f}%' for i in worst))
            else:
                self._epochs_without_improvement += 1

            self.save_checkpoint('last_model.pth', epoch)

            if self._epochs_without_improvement >= self.early_stop_patience:
                print(f'\nNo macro-F1 improvement for '
                      f'{self.early_stop_patience} epochs, stopping early.')
                break

        print(f'\nBest macro-F1 {self.best_val_f1:.2f}% at epoch {self.best_epoch + 1}')

    def save_checkpoint(self, filename, epoch):
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': (
                self.scheduler.state_dict() if self.scheduler else None),
            'class_names': self.class_names,
            'num_classes': self.num_classes,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_accs': self.train_accs,
            'val_accs': self.val_accs,
            'val_f1s': self.val_f1s,
            'best_val_f1': self.best_val_f1,
            'best_val_acc': self.best_val_acc,
            'best_epoch': self.best_epoch,
        }, os.path.join(self.checkpoint_dir, filename))

    def load_checkpoint(self, path):
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt['model_state_dict'])
        self.optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        if self.scheduler and ckpt.get('scheduler_state_dict'):
            self.scheduler.load_state_dict(ckpt['scheduler_state_dict'])

        self.train_losses = ckpt.get('train_losses', [])
        self.val_losses = ckpt.get('val_losses', [])
        self.train_accs = ckpt.get('train_accs', [])
        self.val_accs = ckpt.get('val_accs', [])
        self.val_f1s = ckpt.get('val_f1s', [])
        self.best_val_f1 = ckpt.get('best_val_f1', 0.0)
        self.best_val_acc = ckpt.get('best_val_acc', 0.0)
        self.best_epoch = ckpt.get('best_epoch', -1)
        self.start_epoch = ckpt.get('epoch', -1) + 1

        print(f'Resumed from {path} at epoch {self.start_epoch}')
        return ckpt
