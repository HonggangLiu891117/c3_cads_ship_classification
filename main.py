"""
第三章 CADS 实验入口脚本

实验一：模型对比实验 - CADS vs CNN1D vs LSTM vs Transformer（均衡数据）
实验二：数据比例实验 - CADS 均衡 vs CADS 非均衡
"""
import os
import sys
import argparse
import json
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    BATCH_SIZE, LEARNING_RATE, WEIGHT_DECAY, NUM_EPOCHS, PATIENCE,
    SEQ_LEN, HIDDEN_DIM, NUM_HEADS, DROPOUT, NUM_CLASSES, CLASSIFIER_HIDDEN,
    ALPHA, DFSE_KERNEL_SIZE, DFSE_NUM_KERNELS, NUM_ENCODER_LAYERS,
    AIS_DATA_PATH_BALANCED, AIS_DATA_PATH_IMBALANCED,
    DATA_CACHE_DIR, CKPT_DIR, OUTPUT_DIR, FIGURE_DIR, SHIP_TYPE_NAMES
)
from data.preprocess import preprocess_ais_data, normalize_features, create_dataloaders
from models.cads import CADS
from models.baselines import CNN1D, LSTMClassifier, StandardTransformer
from train.trainer import Trainer
from utils.visualization import (
    plot_class_distribution, plot_feature_distribution, plot_model_comparison
)


def get_device():
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print(f"使用 GPU: {torch.cuda.get_device_name(0)}", flush=True)
        print(f"GPU 显存: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB", flush=True)
    else:
        device = torch.device('cpu')
        print("使用 CPU", flush=True)
    return device


def get_model(model_name):
    """创建模型实例"""
    if model_name == 'CADS':
        return CADS(
            d_model=HIDDEN_DIM,
            num_heads=NUM_HEADS,
            num_classes=NUM_CLASSES,
            classifier_hidden=CLASSIFIER_HIDDEN,
            alpha=ALPHA,
            dropout=DROPOUT,
            dfse_kernel_size=DFSE_KERNEL_SIZE,
            dfse_num_kernels=DFSE_NUM_KERNELS,
            num_encoder_layers=NUM_ENCODER_LAYERS,
        )
    elif model_name == 'CNN1D':
        return CNN1D(seq_len=SEQ_LEN, input_dim=2, hidden_dim=HIDDEN_DIM, num_classes=NUM_CLASSES)
    elif model_name == 'LSTM':
        return LSTMClassifier(input_dim=2, hidden_dim=HIDDEN_DIM * 2, num_classes=NUM_CLASSES)
    elif model_name == 'Transformer':
        return StandardTransformer(input_dim=2, d_model=HIDDEN_DIM, num_heads=NUM_HEADS, num_classes=NUM_CLASSES)
    raise ValueError(f"未知模型: {model_name}")


def run_single_experiment(model_name, train_loader, val_loader, test_loader,
                          test_features_np, test_labels_np, device,
                          lr=LEARNING_RATE, epochs=NUM_EPOCHS, exp_name=''):
    """运行单个模型的训练、评估和可视化"""
    print(f"\n{'='*70}")
    print(f"训练模型: {model_name} ({exp_name})")
    print(f"{'='*70}", flush=True)

    model = get_model(model_name)
    save_dir = os.path.join(CKPT_DIR, f'{model_name}_{exp_name}')

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        lr=lr,
        weight_decay=WEIGHT_DECAY,
        num_epochs=epochs,
        patience=PATIENCE,
        device=device,
        save_dir=save_dir,
        class_names=SHIP_TYPE_NAMES,
        output_dir=OUTPUT_DIR
    )

    trainer.train(model_name=f'{model_name}_{exp_name}')
    acc, macro_p, macro_r, macro_f1 = trainer.evaluate(test_loader, prefix='测试集')

    # 生成可视化
    trainer.generate_visualizations(
        model_name=f'{model_name}_{exp_name}',
        test_features_np=test_features_np,
        test_labels_np=test_labels_np
    )

    return acc, macro_p, macro_r, macro_f1


def get_test_data(test_loader):
    """获取测试集数据用于可视化"""
    test_features_list = []
    test_labels_list = []
    for feat, lab in test_loader:
        test_features_list.append(feat.numpy())
        test_labels_list.append(lab.numpy())
    return np.concatenate(test_features_list, axis=0), np.concatenate(test_labels_list, axis=0)


def experiment1_model_comparison(device, args):
    """
    实验一：模型对比实验
    CADS vs CNN1D vs LSTM vs Transformer（使用均衡数据）
    """
    print(f"\n{'#'*70}")
    print("# 实验一：模型对比实验（均衡数据）")
    print(f"{'#'*70}\n", flush=True)

    cache_bal = os.path.join(DATA_CACHE_DIR, 'balanced_v2.npz') if args.cache else None
    features, labels = preprocess_ais_data(AIS_DATA_PATH_BALANCED, cache_path=cache_bal)

    # 可视化
    plot_class_distribution(
        labels, SHIP_TYPE_NAMES,
        save_path=os.path.join(FIGURE_DIR, 'exp1_class_distribution.png'),
        title='实验一 - 类别分布（均衡数据）'
    )

    features = normalize_features(features)
    plot_feature_distribution(
        features, labels, SHIP_TYPE_NAMES,
        save_path=os.path.join(FIGURE_DIR, 'exp1_feature_distribution.png'),
        title='实验一 - 航速与航向特征分布'
    )

    train_loader, val_loader, test_loader = create_dataloaders(
        features, labels, batch_size=args.batch_size
    )
    test_features_np, test_labels_np = get_test_data(test_loader)

    models = ['CADS', 'CNN1D', 'LSTM', 'Transformer']
    results = {}

    for model_name in models:
        acc, p, r, f1 = run_single_experiment(
            model_name=model_name,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            test_features_np=test_features_np,
            test_labels_np=test_labels_np,
            device=device,
            lr=args.lr,
            epochs=args.epochs,
            exp_name='模型对比_均衡'
        )
        results[model_name] = {
            'Accuracy': float(acc),
            'Macro-P': float(p),
            'Macro-R': float(r),
            'Macro-F1': float(f1)
        }

    # 模型对比图
    plot_model_comparison(
        results,
        save_path=os.path.join(FIGURE_DIR, 'exp1_model_comparison_bar.png'),
        title='实验一 - 模型对比（柱状图）'
    )

    return results


def experiment2_data_ratio(device, args):
    """
    实验二：数据比例实验
    CADS 均衡数据 vs CADS 非均衡数据
    """
    print(f"\n{'#'*70}")
    print("# 实验二：数据比例实验（CADS 均衡 vs 非均衡）")
    print(f"{'#'*70}\n", flush=True)

    results = {}

    for mode_name, data_path, cache_name in [
        ('均衡数据', AIS_DATA_PATH_BALANCED, 'balanced_v2.npz'),
        ('非均衡数据（快艇少数）', AIS_DATA_PATH_IMBALANCED, 'imbalanced_v2.npz')
    ]:
        cache_path = os.path.join(DATA_CACHE_DIR, cache_name) if args.cache else None
        features, labels = preprocess_ais_data(data_path, cache_path=cache_path)

        plot_class_distribution(
            labels, SHIP_TYPE_NAMES,
            save_path=os.path.join(FIGURE_DIR, f'exp2_class_dist_{mode_name}.png'),
            title=f'实验二 - 类别分布（{mode_name}）'
        )

        features = normalize_features(features)
        train_loader, val_loader, test_loader = create_dataloaders(
            features, labels, batch_size=args.batch_size
        )
        test_features_np, test_labels_np = get_test_data(test_loader)

        acc, p, r, f1 = run_single_experiment(
            model_name='CADS',
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            test_features_np=test_features_np,
            test_labels_np=test_labels_np,
            device=device,
            lr=args.lr,
            epochs=args.epochs,
            exp_name=f'数据比例_{mode_name}'
        )
        results[mode_name] = {
            'Accuracy': float(acc),
            'Macro-P': float(p),
            'Macro-R': float(r),
            'Macro-F1': float(f1)
        }

    # 对比图
    plot_model_comparison(
        results,
        save_path=os.path.join(FIGURE_DIR, 'exp2_data_ratio_comparison.png'),
        title='实验二 - 数据比例对比（CADS）'
    )

    return results


def main():
    parser = argparse.ArgumentParser(description='CADS 船舶分类训练')
    parser.add_argument('--exp', type=str, default='all',
                        choices=['exp1', 'exp2', 'all'],
                        help='运行哪个实验')
    parser.add_argument('--epochs', type=int, default=NUM_EPOCHS)
    parser.add_argument('--lr', type=float, default=LEARNING_RATE)
    parser.add_argument('--batch_size', type=int, default=BATCH_SIZE)
    parser.add_argument('--cache', action='store_true', default=True,
                        help='使用缓存数据')
    args = parser.parse_args()

    device = get_device()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(DATA_CACHE_DIR, exist_ok=True)
    os.makedirs(FIGURE_DIR, exist_ok=True)

    all_results = {}

    if args.exp in ['exp1', 'all']:
        all_results['实验一_模型对比'] = experiment1_model_comparison(device, args)

    if args.exp in ['exp2', 'all']:
        all_results['实验二_数据比例'] = experiment2_data_ratio(device, args)

    # ===== 结果汇总 =====
    print(f"\n{'='*70}")
    print("所有实验结果汇总")
    print(f"{'='*70}", flush=True)

    for exp_name, exp_results in all_results.items():
        print(f"\n{'─'*70}")
        print(f"【{exp_name}】")
        print(f"{'─'*70}")
        print(f"{'模型/数据':<20} {'准确率':>10} {'宏平均精确率':>12} {'宏平均召回率':>12} {'宏平均F1':>10}")
        print("-" * 66)
        for name, metrics in exp_results.items():
            print(f"{name:<20} {metrics['Accuracy']:>10.4f} {metrics['Macro-P']:>12.4f} "
                  f"{metrics['Macro-R']:>12.4f} {metrics['Macro-F1']:>10.4f}")

    # 保存结果
    results_path = os.path.join(OUTPUT_DIR, 'results.json')
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存至 {results_path}", flush=True)


if __name__ == '__main__':
    main()
