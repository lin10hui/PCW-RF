from models import (
    RandomForestModel, RFEnsembleModel,
    XGBoostModel, LightGBMModel, AdaBoostModel, GBDTModel,
    DecisionTreeModel, NaiveBayesModel, KNNModel,
    DNNModel, CNNModel, LSTMModel
)
import argparse
import numpy as np
import os
import warnings
from data_preprocessor import DataPreprocessor
from imblearn.over_sampling import SMOTE
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, average_precision_score
import pandas as pd

warnings.filterwarnings('ignore', category=FutureWarning,
                        message="`BaseEstimator._validate_data` is deprecated")


MODELS = {
    'm0: 随机森林': RandomForestModel,
    'm1: 随机森林集成': RFEnsembleModel,
    'm2: XGBoost': XGBoostModel,
    'm3: LightGBM': LightGBMModel,
    'm4: AdaBoost': AdaBoostModel,
    'm5: GBDT': GBDTModel,
    'm7: 决策树': DecisionTreeModel,
    'm8: 朴素贝叶斯': NaiveBayesModel,
    'm9: KNN': KNNModel,
    'm10: DNN': DNNModel,
    'm11: CNN': CNNModel,
    'm12: LSTM': LSTMModel
}

DATASET_BASE = r'd:\bishe_code\bishe\dataset'


def parse_args():
    """可选参数"""
    parser = argparse.ArgumentParser(description='多模型对比实验')
    parser.add_argument('--model', type=str, default=None,
                        choices=list(MODELS.keys()),
                        help='模型名称')
    parser.add_argument('--dataset', type=str, default=None,
                        choices=['unsw-nb15', 'nsl-kdd', 'nsl-kdd-20'],
                        help='数据集名称')
    parser.add_argument('--train_ratio', type=float, default=0.5,
                        help='训练集比例')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子')
    return parser.parse_args()


def load_dataset(args):
    """加载数据集"""
    preprocessor = DataPreprocessor()
    if args.dataset == 'unsw-nb15':
        train_path = os.path.join(
            DATASET_BASE, 'UNSW_NB15', 'UNSW_NB15_training-set.csv')
        test_path = os.path.join(
            DATASET_BASE, 'UNSW_NB15', 'UNSW_NB15_testing-set.csv')
        (X_train, y_train), (X_val, y_val), (X_test, y_test) = preprocessor.load_unsw_nb15(
            train_path, test_path, val_size=1-args.train_ratio)
    elif args.dataset == 'nsl-kdd':
        train_path = os.path.join(DATASET_BASE, 'NSL-KDD', 'KDDTrain+.txt')
        test_path = os.path.join(DATASET_BASE, 'NSL-KDD', 'KDDTest+.txt')
        (X_train, y_train), (X_val, y_val), (X_test, y_test) = preprocessor.load_nsl_kdd(
            train_path, test_path, val_size=1-args.train_ratio)
    elif args.dataset == 'nsl-kdd-20':
        train_path = os.path.join(
            DATASET_BASE, 'NSL-KDD', 'KDDTrain+_20Percent.txt')
        test_path = os.path.join(DATASET_BASE, 'NSL-KDD', 'KDDTest-21.txt')
        (X_train, y_train), (X_val, y_val), (X_test, y_test) = preprocessor.load_nsl_kdd_20(
            train_path, test_path, val_size=1-args.train_ratio)

    return X_train, y_train, X_val, y_val, X_test, y_test


def apply_smote(X_train, y_train, seed):
    """使用SMOTE"""
    print("\n应用SMOTE数据增强...")
    smote = SMOTE(random_state=seed)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
    print(f"SMOTE前训练集大小: {X_train.shape[0]}")
    print(f"SMOTE后训练集大小: {X_train_resampled.shape[0]}")
    return X_train_resampled, y_train_resampled


def optimize_weights(models, X_val, y_val):
    """计算最优权重"""
    val_probas = []
    for model in models:
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(X_val)[:, 1]
        else:
            proba = model.predict_proba(X_val)[:, 1]
        val_probas.append(proba)
    val_probas = np.array(val_probas)
    best_f1 = 0
    best_weights = np.ones(len(models)) / len(models)
    if len(models) <= 5:
        for w1 in np.linspace(0, 1, 6):
            for w2 in np.linspace(0, 1-w1, 6):
                if len(models) == 2:
                    weights = np.array([w1, 1-w1])
                elif len(models) == 3:
                    weights = np.array([w1, w2, 1-w1-w2])
                elif len(models) == 4:
                    for w3 in np.linspace(0, 1-w1-w2, 6):
                        weights = np.array([w1, w2, w3, 1-w1-w2-w3])
                        avg_proba = np.average(
                            val_probas, axis=0, weights=weights)
                        y_pred = (avg_proba >= 0.5).astype(int)
                        f1 = f1_score(y_val, y_pred, zero_division=0)
                        if f1 > best_f1:
                            best_f1 = f1
                            best_weights = weights
                elif len(models) == 5:
                    for w3 in np.linspace(0, 1-w1-w2, 6):
                        for w4 in np.linspace(0, 1-w1-w2-w3, 6):
                            weights = np.array([w1, w2, w3, w4, 1-w1-w2-w3-w4])
                            avg_proba = np.average(
                                val_probas, axis=0, weights=weights)
                            y_pred = (avg_proba >= 0.5).astype(int)
                            f1 = f1_score(y_val, y_pred, zero_division=0)
                            if f1 > best_f1:
                                best_f1 = f1
                                best_weights = weights
                else:
                    weights = np.array(
                        [w1, w2] + [(1-w1-w2)/(len(models)-2)] * (len(models)-2))
                    avg_proba = np.average(val_probas, axis=0, weights=weights)
                    y_pred = (avg_proba >= 0.5).astype(int)
                    f1 = f1_score(y_val, y_pred, zero_division=0)
                    if f1 > best_f1:
                        best_f1 = f1
                        best_weights = weights
    else:
        best_weights = np.ones(len(models)) / len(models)
        avg_proba = np.average(val_probas, axis=0, weights=best_weights)
        y_pred = (avg_proba >= 0.5).astype(int)
        best_f1 = f1_score(y_val, y_pred, zero_division=0)
    print(f"\n最优验证集F1: {best_f1:.4f}")
    print(f"最优权重: {best_weights}")
    return best_weights


def optimize_threshold(model, X_val, y_val):
    """计算最优阈值"""
    proba = model.predict_proba(X_val)[:, 1]
    thresholds = np.linspace(0.1, 0.9, 200)
    best_f1 = 0
    best_th = 0.5
    for th in thresholds:
        y_pred = (proba >= th).astype(int)
        f1 = f1_score(y_val, y_pred, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_th = th
    print(f"最优阈值: {best_th:.4f}")
    return best_th


def evaluate_models(models, X_test, y_test, weights, threshold):
    """模型评估"""
    test_probas = []
    for model in models:
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(X_test)[:, 1]
        else:
            proba = model.predict_proba(X_test)[:, 1]
        test_probas.append(proba)
    test_probas = np.array(test_probas)
    avg_proba = np.average(test_probas, axis=0, weights=weights)
    y_pred_final = (avg_proba >= threshold).astype(int)
    accuracy = accuracy_score(y_test, y_pred_final)
    precision = precision_score(y_test, y_pred_final, zero_division=0)
    recall = recall_score(y_test, y_pred_final, zero_division=0)
    f1 = f1_score(y_test, y_pred_final, zero_division=0)
    cm = confusion_matrix(y_test, y_pred_final)
    try:
        auc = roc_auc_score(y_test, avg_proba)
    except:
        auc = 0.0
    try:
        auprc = average_precision_score(y_test, avg_proba)
    except:
        auprc = 0.0
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': auc,
        'pr_auc': auprc,
        'confusion_matrix': cm,
        'avg_proba': avg_proba,
        'y_pred': y_pred_final
    }


def evaluate_single_model(model, X_test, y_test, threshold=0.5):
    """单个模型评估"""
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_pred_proba >= threshold).astype(int)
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
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': auc,
        'pr_auc': auprc,
        'confusion_matrix': cm,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba
    }


def print_metrics(metrics, model_name, threshold=0.5):
    """打印评估结果"""
    print(f"\n{model_name} 评估结果")
    print(f"决策阈值: {threshold:.4f}")
    print(f"准确率 (Accuracy): {metrics['accuracy']:.4f}")
    print(f"精确率 (Precision): {metrics['precision']:.4f}")
    print(f"召回率 (Recall): {metrics['recall']:.4f}")
    print(f"F1 分数: {metrics['f1']:.4f}")
    print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
    print(f"PR-AUC: {metrics['pr_auc']:.4f}")
    print("混淆矩阵:")
    print(metrics['confusion_matrix'])


def train_and_evaluate_model(model_name, model_class, X_train, y_train, X_val, y_val, X_test, y_test, seed):
    """训练和评估模型"""
    print(f"\n{'='*80}")
    print(f"训练模型: {model_name}")

    try:
        if any(model_type in model_name for model_type in ['DNN', 'CNN', 'LSTM']):
            input_dim = X_train.shape[1]
            model = model_class(input_dim, random_state=seed)
        elif 'm1: 随机森林集成' in model_name:
            model = model_class(n_models=5, n_estimators=150,
                                max_depth=25, random_state=seed)
        elif 'm0: 随机森林' in model_name:
            model = model_class(n_estimators=100, random_state=seed)
        elif 'm4: AdaBoost' in model_name:
            model = model_class(n_estimators=50, random_state=seed)
        elif 'm5: GBDT' in model_name:
            model = model_class(n_estimators=100, random_state=seed)
        elif 'm9: KNN' in model_name:
            model = model_class(n_neighbors=5)
        elif 'm8: 朴素贝叶斯' in model_name:
            model = model_class()
        else:
            model = model_class(random_state=seed)

        print("模型初始化完成，开始训练...")

        if 'm1: 随机森林集成' in model_name:
            model.train(X_train, y_train)
            print("优化集成权重...")
            weights = model.optimize_weights(X_val, y_val)
            print("评估集成模型...")
            metrics = evaluate_models(
                model.models, X_test, y_test, weights, 0.5)
            print("优化决策阈值...")
            # 计算阈值

            class EnsembleWrapper:
                def __init__(self, models, weights):
                    self.models = models
                    self.weights = weights

                def predict_proba(self, X):
                    test_probas = []
                    for model in self.models:
                        proba = model.predict_proba(X)[:, 1]
                        test_probas.append(proba)
                    test_probas = np.array(test_probas)
                    avg_proba = np.average(
                        test_probas, axis=0, weights=self.weights)
                    return np.column_stack((1 - avg_proba, avg_proba))
            ensemble_wrapper = EnsembleWrapper(model.models, weights)
            threshold = optimize_threshold(ensemble_wrapper, X_val, y_val)
            metrics = evaluate_models(
                model.models, X_test, y_test, weights, threshold)
        elif 'm0: 随机森林' in model_name:
            model.train(X_train, y_train)
            metrics = evaluate_single_model(
                model, X_test, y_test, threshold=0.5)
            threshold = 0.5
        else:
            model.train(X_train, y_train)
            print("优化决策阈值...")
            threshold = optimize_threshold(model, X_val, y_val)
            print("评估模型性能...")
            metrics = evaluate_single_model(model, X_test, y_test, threshold)

        print_metrics(metrics, model_name, threshold)

        return model, metrics, threshold

    except Exception as e:
        print(f"{model_name} 训练失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return None, None, None


def run_experiment(dataset, args):
    """开始实验"""
    print("=" * 100)
    print(f"{dataset.upper()} 数据集")
    print(f"参数配置:")
    print(f"  训练集比例: {args.train_ratio}")
    print(f"  随机种子: {args.seed}")
    X_train, y_train, X_val, y_val, X_test, y_test = load_dataset(args)
    print(f"\n原始数据集信息:")
    print(f"训练集大小: {X_train.shape[0]}")
    print(f"验证集大小: {X_val.shape[0]}")
    print(f"测试集大小: {X_test.shape[0]}")
    print(f"特征维度: {X_train.shape[1]}")
    print(f"训练集正样本比例: {y_train.mean():.4f}")
    print("=" * 100)
    np.random.seed(args.seed)
    X_train_smote, y_train_smote = apply_smote(X_train, y_train, args.seed)
    models_to_run = [args.model] if args.model else list(MODELS.keys())
    dataset_results = {}
    for model_name in models_to_run:
        model_class = MODELS[model_name]
        if 'm0: 随机森林' in model_name:
            print(f"\n{'='*80}")
            print(f"训练模型: {model_name}")
            model = RandomForestModel(n_estimators=100, random_state=args.seed)
            model.train(X_train, y_train)
            metrics = evaluate_single_model(
                model, X_test, y_test, threshold=0.5)
            print_metrics(metrics, model_name, threshold=0.5)
            dataset_results[model_name] = {
                'metrics': metrics,
                'threshold': 0.5
            }
        else:
            model, metrics, threshold = train_and_evaluate_model(
                model_name, model_class,
                X_train_smote, y_train_smote,
                X_val, y_val, X_test, y_test,
                args.seed
            )
            if metrics is not None:
                dataset_results[model_name] = {
                    'metrics': metrics,
                    'threshold': threshold
                }

    return dataset_results


def main():
    """主函数"""
    args = parse_args()
    all_results = {}
    datasets_to_run = [args.dataset] if args.dataset else [
        'unsw-nb15', 'nsl-kdd', 'nsl-kdd-20']
    for dataset_name in datasets_to_run:
        temp_args = type('Args', (), {
                         'dataset': dataset_name, 'train_ratio': args.train_ratio, 'seed': args.seed, 'model': args.model})()
        dataset_results = run_experiment(dataset_name, temp_args)
        all_results[dataset_name] = dataset_results

    print(f"\n{'='*100}")
    print("所有模型综合性能对比")

    all_metrics = []

    for dataset_name, dataset_results in all_results.items():
        for model_name, result in dataset_results.items():
            if result is not None:
                metrics = result['metrics']
                threshold = result['threshold']
                all_metrics.append({
                    '数据集': dataset_name,
                    '模型': model_name,
                    '阈值': f"{threshold:.4f}",
                    '准确率': metrics['accuracy'],
                    '精确率': metrics['precision'],
                    '召回率': metrics['recall'],
                    'F1分数': metrics['f1'],
                    'ROC-AUC': metrics['roc_auc'],
                    'PR-AUC': metrics['pr_auc']
                })

    if all_metrics:
        df = pd.DataFrame(all_metrics)
        print(df.to_string(index=False))
        output_file = 'performance_comparison.csv'
        df.to_csv(output_file, index=False, encoding='utf-8-sig')
        print(f"\n性能对比表格已保存到 {output_file}")
    else:
        print("没有可用的性能数据")
    print(f"{'='*100}")


if __name__ == "__main__":
    main()
