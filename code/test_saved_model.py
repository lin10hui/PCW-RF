import argparse
import pickle
import numpy as np
import os
import sys
from data_preprocessor import DataPreprocessor
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, average_precision_score


def get_dataset_base():
    """数据集路径"""
    return r'd:\bishe_code\bishe\dataset'


def parse_args():
    parser = argparse.ArgumentParser(description='加载模型进行测试')
    parser.add_argument('--model_file', type=str, required=True,
                        help='已有模型文件路径')
    parser.add_argument('--dataset', type=str,
                        choices=['unsw-nb15', 'nsl-kdd', 'nsl-kdd-20'],
                        help='数据集名称')
    return parser.parse_args()


def load_dataset(dataset_name):
    """加载数据集"""
    preprocessor = DataPreprocessor()
    DATASET_BASE = get_dataset_base()
    if dataset_name == 'unsw-nb15':
        train_path = os.path.join(
            DATASET_BASE, 'UNSW_NB15', 'UNSW_NB15_training-set.csv')
        test_path = os.path.join(
            DATASET_BASE, 'UNSW_NB15', 'UNSW_NB15_testing-set.csv')
        (X_train, y_train), (X_val, y_val), (X_test, y_test) = preprocessor.load_unsw_nb15(
            train_path, test_path, val_size=0.5)
    elif dataset_name == 'nsl-kdd':
        train_path = os.path.join(DATASET_BASE, 'NSL-KDD', 'KDDTrain+.txt')
        test_path = os.path.join(DATASET_BASE, 'NSL-KDD', 'KDDTest+.txt')
        (X_train, y_train), (X_val, y_val), (X_test, y_test) = preprocessor.load_nsl_kdd(
            train_path, test_path, val_size=0.5)

    elif dataset_name == 'nsl-kdd-20':
        train_path = os.path.join(
            DATASET_BASE, 'NSL-KDD', 'KDDTrain+_20Percent.txt')
        test_path = os.path.join(DATASET_BASE, 'NSL-KDD', 'KDDTest-21.txt')
        (X_train, y_train), (X_val, y_val), (X_test, y_test) = preprocessor.load_nsl_kdd_20(
            train_path, test_path, val_size=0.5)
    return X_train, y_train, X_val, y_val, X_test, y_test


def load_model(model_file):
    """加载已训练的模型"""
    print(f"加载模型文件: {model_file}")
    if not os.path.exists(model_file):
        print(f"错误: 模型文件不存在: {model_file}")
        sys.exit(1)
    with open(model_file, 'rb') as f:
        ensemble_info = pickle.load(f)
    models = ensemble_info['models']
    weights = ensemble_info['weights']
    threshold = ensemble_info['threshold']
    args = ensemble_info['args']
    print(f"模型信息:")
    print(f"\t数据集: {args['dataset']}")
    print(f"\t训练集比例: {args['train_ratio']}")
    print(f"\tPCW-RF模型数量: {args['n_models']}")
    print(f"\t侦察兵森林树数: {args['scout_n_estimators']}")
    print(f"\t侦察兵森林深度: {args['scout_max_depth']}")
    print(f"\t主力军森林树数: {args['main_n_estimators']}")
    print(f"\t主力军森林深度: {args['main_max_depth']}")
    print(f"\t随机种子: {args['seed']}")
    print(f"\t决策阈值: {threshold:.4f}")
    print(f"\t模型数量: {len(models)}")
    print(f"\t集成权重: {weights}")
    return models, weights, threshold, args


def predict_with_threshold(models, X_test, weights, threshold):
    """测试"""
    test_probas = []
    for i, model in enumerate(models):
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(X_test)[:, 1]
        else:
            proba = model.predict_proba(X_test)[:, 1]
        test_probas.append(proba)
    test_probas = np.array(test_probas)
    avg_proba = np.average(test_probas, axis=0, weights=weights)
    y_pred = (avg_proba >= threshold).astype(int)
    return y_pred, avg_proba


def evaluate(y_test, y_pred, y_pred_proba):
    """评估模型性能"""
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)
    try:
        auc = roc_auc_score(y_test, y_pred_proba)
    except:
        auc = 0.0
    try:
        auprc = average_precision_score(y_test, y_pred_proba)
    except:
        auprc = 0.0
    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc,
        'auprc': auprc,
        'confusion_matrix': cm
    }
    return metrics


def main():
    """主函数"""
    args = parse_args()
    print("=" * 80)
    print("加载模型进行测试")
    # 加载模型
    models, weights, threshold, model_args = load_model(args.model_file)
    if args.dataset:
        dataset_name = args.dataset
    else:
        dataset_name = model_args['dataset']
    print(f"\n使用数据集: {dataset_name}")
    # 加载测试数据
    print("\n加载测试数据...")
    X_train, y_train, X_val, y_val, X_test, y_test = load_dataset(dataset_name)
    print(f"\t测试集大小: {X_test.shape[0]}")
    print(f"\t测试集特征维度: {X_test.shape[1]}")
    print(f"\t测试集正样本比例: {y_test.mean():.4f}")
    # 测试
    print("\n开始测试...")
    y_pred, y_pred_proba = predict_with_threshold(
        models, X_test, weights, threshold)
    # 评估模型
    print("评估模型性能...")
    metrics = evaluate(y_test, y_pred, y_pred_proba)
    # 输出结果
    print(f"{dataset_name.upper()} 数据集测试结果")
    print(f"准确率 (Accuracy): {metrics['accuracy']:.4f}")
    print(f"精确率 (Precision): {metrics['precision']:.4f}")
    print(f"召回率 (Recall): {metrics['recall']:.4f}")
    print(f"F1 分数: {metrics['f1']:.4f}")
    print(f"ROC-AUC: {metrics['auc']:.4f}")
    print(f"PR-AUC: {metrics['auprc']:.4f}")
    tn, fp, fn, tp = metrics['confusion_matrix'].ravel()
    print(f"混淆矩阵:")
    print(f"\t真负例 (TN): {tn}")
    print(f"\t假正例 (FP): {fp}")
    print(f"\t假负例 (FN): {fn}")
    print(f"\t真正例 (TP): {tp}")
    print("\n测试完成！")
    print("=" * 80)


if __name__ == "__main__":
    main()
