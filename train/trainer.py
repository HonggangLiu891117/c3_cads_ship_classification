"""
训练器模块 (增强版)
包含训练、验证、评估 + 丰富可视化
"""
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, OneCycleLR
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from utils.visualization import (
    plot_confusion_matrix, plot_tsne, plot_class_distribution,
    plot_per_class_metrics, plot_model_comparison, plot_feature_distribution,
    plot_attention_heatmap
)


class Trainer:
    def __init__(self, model, train_loader, val_loader, test_loader,
                 lr=3e-4, weight_decay=1e-4, num_epochs=50, patience=12,
                 device='cuda', save_dir='outputs/checkpoints',
                 features=None, labels=None, class_names=None, output_dir='outputs'):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.device = device
        self.num_epochs = num_epochs
        self.patience = patience
        self.save_dir = save_dir
        self.output_dir = output_dir
        self.features = features
        self.labels = labels
        self.class_names = class_names or ['cargo', 'fishing', 'tanker', 'pleasure']

        os.makedirs(save_dir, exist_ok=True)

        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            betas=(0.9, 0.999)
        )
        # 使用 OneCycleLR 调度器 (更好的收敛)
        steps_per_epoch = len(train_loader)
        self.scheduler = OneCycleLR(
            self.optimizer,
            max_lr=lr,
            steps_per_epoch=steps_per_epoch,
            epochs=num_epochs,
            pct_start=0.1,
            anneal_strategy='cos'
        )

        self.train_losses = []
        self.val_losses = []
        self.train_accs = []
        self.val_accs = []

    def train_epoch(self):
        self.model.train()
        total_loss = 0
        all_preds = []
        all_labels = []

        for features, labels in self.train_loader:
            features = features.to(self.device)
            labels = labels.to(self.device)

            self.optimizer.zero_grad()
            logits = self.model(features)
            loss = self.criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            self.scheduler.step()

            total_loss += loss.item() * features.size(0)
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

        avg_loss = total_loss / len(self.train_loader.dataset)
        avg_acc = accuracy_score(all_labels, all_preds)
        return avg_loss, avg_acc

    def validate(self):
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for features, labels in self.val_loader:
                features = features.to(self.device)
                labels = labels.to(self.device)

                logits = self.model(features)
                loss = self.criterion(logits, labels)

                total_loss += loss.item() * features.size(0)
                preds = logits.argmax(dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(labels.cpu().numpy())

        avg_loss = total_loss / len(self.val_loader.dataset)
        avg_acc = accuracy_score(all_labels, all_preds)
        return avg_loss, avg_acc

    def evaluate(self, loader, prefix='Test'):
        self.model.eval()
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for features, labels in loader:
                features = features.to(self.device)
                logits = self.model(features)
                preds = logits.argmax(dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(labels.cpu().numpy())

        acc = accuracy_score(all_labels, all_preds)
        macro_p = precision_score(all_labels, all_preds, average='macro', zero_division=0)
        macro_r = recall_score(all_labels, all_preds, average='macro', zero_division=0)
        macro_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)

        self._flush_print(f"\n{'='*50}")
        self._flush_print(f"{prefix} Results:")
        self._flush_print(f"  准确率:  {acc:.4f}")
        self._flush_print(f"  宏平均精确率:   {macro_p:.4f}")
        self._flush_print(f"  宏平均召回率:   {macro_r:.4f}")
        self._flush_print(f"  宏平均F1:  {macro_f1:.4f}")
        self._flush_print(f"{'='*50}")

        return acc, macro_p, macro_r, macro_f1

    def _flush_print(self, *args, **kwargs):
        """打印并立即刷新"""
        kwargs.setdefault('flush', True)
        print(*args, **kwargs)

    def train(self, model_name='CADS'):
        best_val_acc = 0
        best_val_f1 = 0
        patience_counter = 0

        self._flush_print(f"\n开始训练: {model_name}...")
        self._flush_print(f"设备: {self.device}")
        self._flush_print(f"训练轮次: {self.num_epochs}, 学习率: {self.optimizer.param_groups[0]['lr']:.6f}")
        self._flush_print(f"{'='*70}")

        for epoch in range(1, self.num_epochs + 1):
            start_time = time.time()

            train_loss, train_acc = self.train_epoch()
            val_loss, val_acc = self.validate()

            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_accs.append(train_acc)
            self.val_accs.append(val_acc)

            current_lr = self.optimizer.param_groups[0]['lr']
            elapsed = time.time() - start_time

            self._flush_print(f"Epoch [{epoch:3d}/{self.num_epochs}] | "
                  f"训练损失: {train_loss:.4f} 准确率: {train_acc:.4f} | "
                  f"验证损失: {val_loss:.4f} 准确率: {val_acc:.4f} | "
                  f"学习率: {current_lr:.6f} | 耗时: {elapsed:.1f}秒")

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                self.save_checkpoint(f'{model_name}_best.pth')
            else:
                patience_counter += 1

            if patience_counter >= self.patience:
                self._flush_print(f"\n提前停止于第 {epoch} 轮。最佳验证准确率: {best_val_acc:.4f}")
                break

        self._flush_print(f"\n训练完成。最佳验证准确率: {best_val_acc:.4f}")
        self.load_checkpoint(f'{model_name}_best.pth')

    def save_checkpoint(self, filename):
        path = os.path.join(self.save_dir, filename)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
        }, path)

    def load_checkpoint(self, filename):
        path = os.path.join(self.save_dir, filename)
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])

    def generate_visualizations(self, model_name, test_features_np, test_labels_np):
        """生成所有可视化图表"""
        fig_dir = os.path.join(self.output_dir, 'figures', model_name)
        os.makedirs(fig_dir, exist_ok=True)

        self._flush_print(f"\n正在为 {model_name} 生成可视化图表...")

        # 1. 混淆矩阵
        self.model.eval()
        all_preds = []
        with torch.no_grad():
            for features, _ in self.test_loader:
                logits = self.model(features.to(self.device))
                preds = logits.argmax(dim=1).cpu().numpy()
                all_preds.extend(preds)

        plot_confusion_matrix(
            test_labels_np, np.array(all_preds),
            self.class_names,
            save_path=os.path.join(fig_dir, 'confusion_matrix.png'),
            title=f'{model_name} - Confusion Matrix'
        )

        # 2. Per-class metrics
        plot_per_class_metrics(
            test_labels_np, np.array(all_preds),
            self.class_names,
            save_path=os.path.join(fig_dir, 'per_class_metrics.png'),
            title=f'{model_name} - Per-Class Metrics'
        )

        # 3. t-SNE 特征可视化 (仅支持有 get_features 的模型)
        all_features = []
        if hasattr(self.model, 'get_features'):
            with torch.no_grad():
                for features, _ in self.test_loader:
                    fused = self.model.get_features(features.to(self.device))
                    pooled = fused.mean(dim=1).cpu().numpy()
                    all_features.append(pooled)
            all_features = np.concatenate(all_features, axis=0)

            plot_tsne(
                all_features, test_labels_np,
                self.class_names,
                save_path=os.path.join(fig_dir, 'tsne_features.png'),
                title=f'{model_name} - t-SNE Feature Visualization'
            )
        else:
            print(f"Skipping t-SNE for {model_name} (no get_features method)")

        # 4. 训练曲线
        self.plot_training_curves(os.path.join(fig_dir, 'training_curves.png'))

        print(f"All visualizations saved to {fig_dir}")

    def plot_training_curves(self, save_path='outputs/training_curves.png'):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
        plt.rcParams['axes.unicode_minus'] = False

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        # Loss
        axes[0].plot(self.train_losses, label='训练损失', linewidth=2, color='#1f77b4')
        axes[0].plot(self.val_losses, label='验证损失', linewidth=2, color='#ff7f0e')
        axes[0].set_xlabel('训练轮次 (Epoch)', fontsize=13)
        axes[0].set_ylabel('损失值', fontsize=13)
        axes[0].set_title('训练与验证损失曲线', fontsize=15, fontweight='bold')
        axes[0].legend(fontsize=12)
        axes[0].grid(True, alpha=0.3)

        # Accuracy
        axes[1].plot(self.train_accs, label='训练准确率', linewidth=2, color='#2ca02c')
        axes[1].plot(self.val_accs, label='验证准确率', linewidth=2, color='#d62728')
        axes[1].set_xlabel('训练轮次 (Epoch)', fontsize=13)
        axes[1].set_ylabel('准确率', fontsize=13)
        axes[1].set_title('训练与验证准确率曲线', fontsize=15, fontweight='bold')
        axes[1].legend(fontsize=12)
        axes[1].grid(True, alpha=0.3)

        # LR schedule
        lrs = [self.optimizer.param_groups[0]['lr']]
        axes[2].plot(range(len(self.train_losses)), lrs * len(self.train_losses),
                     linewidth=2, color='#9467bd')
        axes[2].set_xlabel('训练步数 (Step)', fontsize=13)
        axes[2].set_ylabel('学习率', fontsize=13)
        axes[2].set_title('学习率调度曲线', fontsize=15, fontweight='bold')
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
        plt.close()
        print(f"训练曲线已保存至 {save_path}")
