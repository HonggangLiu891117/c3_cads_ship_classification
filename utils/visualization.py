"""
可视化工具模块 - 全中文输出
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.manifold import TSNE

# ===== 设置中文字体 =====
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Micro Hei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False  # 正常显示负号


# 船型中文名映射
SHIP_NAME_CN = {
    'cargo': '货船',
    'fishing': '渔船',
    'tanker': '油轮',
    'pleasure': '快艇'
}


def _cn_names(class_names):
    """将英文船名转换为中文"""
    return [SHIP_NAME_CN.get(n, n) for n in class_names]


def plot_confusion_matrix(y_true, y_pred, class_names, save_path, title='混淆矩阵'):
    """绘制混淆矩阵热力图"""
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    fig, ax = plt.subplots(figsize=(8, 6))

    cn_labels = _cn_names(class_names)

    sns.heatmap(cm_norm, annot=True, fmt='.1%', cmap='Blues',
                xticklabels=cn_labels, yticklabels=cn_labels,
                ax=ax, cbar=True, linewidths=0.5)

    ax.set_xlabel('预测类别', fontsize=13, fontweight='bold')
    ax.set_ylabel('真实类别', fontsize=13, fontweight='bold')
    ax.set_title(title, fontsize=15, fontweight='bold', pad=15)

    # 在每个格子中同时显示数量
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j + 0.5, i + 0.65, f'n={cm[i, j]}',
                    ha='center', va='center', fontsize=9, color='gray')

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"混淆矩阵已保存至 {save_path}")


def plot_tsne(features, labels, class_names, save_path, title='t-SNE 特征降维可视化', max_samples=3000):
    """t-SNE 特征降维可视化"""
    n = len(features)
    if n > max_samples:
        indices = np.random.choice(n, max_samples, replace=False)
        features_sampled = features[indices]
        labels_sampled = labels[indices]
    else:
        features_sampled = features
        labels_sampled = labels

    print(f"正在计算 t-SNE ({len(features_sampled)} 个样本)...")

    tsne = TSNE(n_components=2, perplexity=30, max_iter=1000, random_state=42, init='pca')
    tsne_result = tsne.fit_transform(features_sampled)

    fig, ax = plt.subplots(figsize=(10, 8))

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    cn_labels = _cn_names(class_names)

    for i, name in enumerate(class_names):
        mask = labels_sampled == i
        ax.scatter(tsne_result[mask, 0], tsne_result[mask, 1],
                   c=colors[i % len(colors)], label=cn_labels[i], alpha=0.7, s=20, edgecolors='none')

    ax.set_title(title, fontsize=15, fontweight='bold', pad=15)
    ax.set_xlabel('t-SNE 维度 1', fontsize=13)
    ax.set_ylabel('t-SNE 维度 2', fontsize=13)
    ax.legend(fontsize=12, loc='best')
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"t-SNE 图已保存至 {save_path}")


def plot_class_distribution(labels, class_names, save_path, title='类别分布'):
    """绘制类别分布柱状图"""
    unique, counts = np.unique(labels, return_counts=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    cn_labels = _cn_names(class_names)
    bars = ax.bar([cn_labels[i] for i in unique], counts,
                  color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'],
                  edgecolor='white', linewidth=1.5)

    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(counts) * 0.01,
                f'{count} ({count/len(labels)*100:.1f}%)',
                ha='center', va='bottom', fontsize=11, fontweight='bold')

    ax.set_xlabel('船舶类型', fontsize=13)
    ax.set_ylabel('样本数量', fontsize=13)
    ax.set_title(title, fontsize=15, fontweight='bold', pad=15)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"类别分布图已保存至 {save_path}")


def plot_per_class_metrics(y_true, y_pred, class_names, save_path, title='各类别评估指标'):
    """绘制每个类别的 Precision/Recall/F1"""
    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)

    metrics = []
    for name in class_names:
        if name in report:
            metrics.append({
                'class': name,
                'precision': report[name]['precision'],
                'recall': report[name]['recall'],
                'f1-score': report[name]['f1-score']
            })

    df = {k: [m[k] for m in metrics] for k in ['class', 'precision', 'recall', 'f1-score']}

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(class_names))
    cn_labels = _cn_names(class_names)
    width = 0.25

    ax.bar(x - width, df['precision'], width, label='精确率 (Precision)', color='#1f77b4')
    ax.bar(x, df['recall'], width, label='召回率 (Recall)', color='#ff7f0e')
    ax.bar(x + width, df['f1-score'], width, label='F1 分数', color='#2ca02c')

    ax.set_xlabel('船舶类型', fontsize=13)
    ax.set_ylabel('分数', fontsize=13)
    ax.set_title(title, fontsize=15, fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(cn_labels, fontsize=12)
    ax.legend(fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"各类别指标图已保存至 {save_path}")


def plot_model_comparison(results_dict, save_path, title='模型对比'):
    """
    绘制模型对比图 (柱状图 + 雷达图)
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    metrics_names = ['准确率 (Accuracy)', '宏平均精确率 (Macro-P)', '宏平均召回率 (Macro-R)', '宏平均 F1 (Macro-F1)']
    raw_metrics = ['Accuracy', 'Macro-P', 'Macro-R', 'Macro-F1']
    x = np.arange(len(metrics_names))
    width = 0.15
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']

    # 柱状对比图
    ax = axes[0]
    for i, (model_name, metrics) in enumerate(results_dict.items()):
        values = [metrics.get(m, 0) for m in raw_metrics]
        ax.bar(x + i * width, values, width, label=model_name, color=colors[i % len(colors)])

    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(metrics_names, fontsize=10)
    ax.set_ylabel('分数', fontsize=13)
    ax.set_title('总体指标对比', fontsize=15, fontweight='bold')
    ax.legend(fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.grid(axis='y', alpha=0.3)

    # 雷达图
    angles = np.linspace(0, 2 * np.pi, len(metrics_names), endpoint=False).tolist()
    angles += angles[:1]

    ax = plt.subplot(122, projection='polar')
    for i, (model_name, metrics) in enumerate(results_dict.items()):
        values = [metrics.get(m, 0) for m in raw_metrics]
        values += values[:1]
        ax.plot(angles, values, 'o-', linewidth=2, label=model_name, color=colors[i % len(colors)])
        ax.fill(angles, values, alpha=0.15, color=colors[i % len(colors)])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics_names, fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_title('雷达图对比', fontsize=15, fontweight='bold', pad=20)
    ax.legend(fontsize=10, loc='upper right', bbox_to_anchor=(1.3, 1.0))
    ax.grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"模型对比图已保存至 {save_path}")


def plot_feature_distribution(features, labels, class_names, save_path, title='特征分布'):
    """绘制 SOG 和 COG 特征分布"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    cn_labels = _cn_names(class_names)

    for i, name in enumerate(class_names):
        mask = labels == i
        sog_vals = features[mask, :, 0].flatten()
        axes[0].plot(np.linspace(0, 1, 100),
                     np.histogram(sog_vals, bins=100, range=(0, 1), density=True)[0],
                     label=cn_labels[i], color=colors[i], linewidth=1.5, alpha=0.8)
        cog_vals = features[mask, :, 1].flatten()
        axes[1].plot(np.linspace(0, 1, 100),
                     np.histogram(cog_vals, bins=100, range=(0, 1), density=True)[0],
                     label=cn_labels[i], color=colors[i], linewidth=1.5, alpha=0.8)

    axes[0].set_xlabel('归一化航速 (SOG)', fontsize=13)
    axes[0].set_ylabel('密度', fontsize=13)
    axes[0].set_title('各船型航速 (SOG) 分布', fontsize=15, fontweight='bold')
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel('归一化航向 (COG)', fontsize=13)
    axes[1].set_ylabel('密度', fontsize=13)
    axes[1].set_title('各船型航向 (COG) 分布', fontsize=15, fontweight='bold')
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"特征分布图已保存至 {save_path}")


def plot_attention_heatmap(attn_weights, save_path, title='注意力权重热力图'):
    """绘制注意力权重热力图"""
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(attn_weights, cmap='YlOrRd', ax=ax, cbar=True,
                linewidths=0.3, vmin=0, vmax=1)
    ax.set_xlabel('键 (Key) 位置', fontsize=13)
    ax.set_ylabel('查询 (Query) 位置', fontsize=13)
    ax.set_title(title, fontsize=15, fontweight='bold', pad=15)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"注意力热力图已保存至 {save_path}")
