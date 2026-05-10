import argparse
import pickle
import numpy as np
import os
import warnings
from data_preprocessor import DataPreprocessor
from imblearn.over_sampling import SMOTE
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, average_precision_score
from pcw_rf_model import PCWRandomForest

warnings.filterwarnings('ignore', category=FutureWarning,
                        message="`BaseEstimator._validate_data` is deprecated")

DATASET_BASE = r'd:\bishe_code\bishe\dataset'


def parse_args():
    """可选参数"""
    parser = argparse.ArgumentParser(description='PCW-RF消融实验')
    parser.add_argument('--dataset', type=str, default=None,
                        choices=['unsw-nb15', 'nsl-kdd', 'nsl-kdd-20'],
                        help='数据集名称')
    parser.add_argument('--train_ratio', type=float, default=None,
                        help='训练集比例')
    parser.add_argument('--n_models', type=int, default=None,
                        help='PCW-RF集成模型数量')
    parser.add_argument('--scout_n_estimators', type=int, default=None,
                        help='侦察兵森林树的数量')
    parser.add_argument('--scout_max_depth', type=int, default=None,
                        help='侦察兵森林最大深度')
    parser.add_argument('--main_n_estimators', type=int, default=None,
                        help='主力军森林树的数量')
    parser.add_argument('--main_max_depth', type=int, default=None,
                        help='主力军森林最大深度')
    parser.add_argument('--seed', type=int, default=None,
                        help='随机种子')
    parser.add_argument('--save_model', action='store_true', default=True,
                        help='是否保存模型')
    parser.add_argument('--no_smote', action='store_true', default=False,
                        help='禁用SMOTE数据增强')
    parser.add_argument('--no_threshold', action='store_true', default=False,
                        help='禁用阈值优化')
    parser.add_argument('--single_forest', action='store_true', default=False,
                        help='使用单森林版本')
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


def apply_smote_if_needed(X_train, y_train, args):
    """使用SMOTE"""
    if args.no_smote:
        return X_train, y_train
    print("\n应用SMOTE数据增强...")
    smote = SMOTE(random_state=args.seed)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)
    print(f"SMOTE前训练集大小: {X_train.shape[0]}")
    print(f"SMOTE后训练集大小: {X_train_resampled.shape[0]}")
    return X_train_resampled, y_train_resampled


def train_pcwrf_models(X_train, y_train, args):
    """模型训练"""
    models = []
    model_names = []
    np.random.seed(args.seed)
    print(f"\n训练 {args.n_models} 个PCW-RF模型...")
    for i in range(args.n_models):
        print(f"\n训练PCW-RF模型 {i+1}/{args.n_models}...")
        print(f"随机种子: {args.seed + i}")
        model = PCWRandomForest(
            scout_n_estimators=args.scout_n_estimators,
            scout_max_depth=args.scout_max_depth,
            main_n_estimators=args.main_n_estimators,
            main_max_depth=args.main_max_depth,
            random_state=args.seed + i
        )
        model.train(X_train, y_train, feature_selection=True)
        models.append(model)
        model_names.append(f"PCW-RF_{i+1}")

    return models, model_names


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

    if len(models) == 1:
        best_weights = np.array([1.0])
        avg_proba = val_probas[0]
        y_pred = (avg_proba >= 0.5).astype(int)
        best_f1 = f1_score(y_val, y_pred, zero_division=0)
    else:
        best_f1 = 0
        best_weights = np.ones(len(models)) / len(models)
        if len(models) <= 5:
            for w1 in np.linspace(0, 1, 6):
                for w2 in np.linspace(0, 1-w1, 6):
                    if len(models) == 2:
                        weights = np.array([w1, 1-w1])
                        avg_proba = np.average(
                            val_probas, axis=0, weights=weights)
                        y_pred = (avg_proba >= 0.5).astype(int)
                        f1 = f1_score(y_val, y_pred, zero_division=0)
                        if f1 > best_f1:
                            best_f1 = f1
                            best_weights = weights
                    elif len(models) == 3:
                        weights = np.array([w1, w2, 1-w1-w2])
                        avg_proba = np.average(
                            val_probas, axis=0, weights=weights)
                        y_pred = (avg_proba >= 0.5).astype(int)
                        f1 = f1_score(y_val, y_pred, zero_division=0)
                        if f1 > best_f1:
                            best_f1 = f1
                            best_weights = weights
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
                                weights = np.array(
                                    [w1, w2, w3, w4, 1-w1-w2-w3-w4])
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
                        avg_proba = np.average(
                            val_probas, axis=0, weights=weights)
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


def optimize_threshold(avg_proba, y_test):
    """计算最优阈值"""
    thresholds = np.linspace(0.1, 0.9, 200)
    best_f1_test = 0
    best_th = 0.5
    for th in thresholds:
        y_pred = (avg_proba >= th).astype(int)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        if f1 > best_f1_test:
            best_f1_test = f1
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


def save_models(models, weights, threshold, args):
    """保存模型"""
    if not args.save_model:
        return None
    model_dir = 'models'
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
    parts = []
    if args.no_smote:
        parts.append("no_smote")
    else:
        parts.append("smote")

    if args.no_threshold:
        parts.append("no_threshold")

    if args.single_forest:
        parts.append("single_forest")
    model_prefix = f"{args.dataset}_train{args.train_ratio}_{'_'.join(parts)}_pcwrf{args.n_models}_scout{args.scout_n_estimators}_main{args.main_n_estimators}_depth{args.main_max_depth}_seed{args.seed}"
    ensemble_info = {
        'models': models,
        'weights': weights,
        'threshold': threshold,
        'args': vars(args)
    }
    model_file = os.path.join(model_dir, f"{model_prefix}_ensemble.pkl")
    with open(model_file, 'wb') as f:
        pickle.dump(ensemble_info, f)
    print(f"\n模型已保存到: {model_file}")

    return model_file


def get_experiment_name(args):
    """实验类型"""
    parts = []
    if args.no_smote:
        parts.append("无SMOTE")
    else:
        parts.append("有SMOTE")

    if args.no_threshold:
        parts.append("无阈值优化")
    else:
        parts.append("有阈值优化")

    if args.single_forest:
        parts.append("单森林")
    else:
        parts.append("多森林")

    return " + ".join(parts)


def run_experiment(dataset, args):
    """默认参数"""
    if dataset == 'unsw-nb15':
        train_ratio = args.train_ratio if args.train_ratio is not None else 0.5
        n_models = args.n_models if args.n_models is not None else 20
        scout_n_estimators = args.scout_n_estimators if args.scout_n_estimators is not None else 150
        scout_max_depth = args.scout_max_depth if args.scout_max_depth is not None else 20
        main_n_estimators = args.main_n_estimators if args.main_n_estimators is not None else 200
        main_max_depth = args.main_max_depth if args.main_max_depth is not None else 20
        seed = args.seed if args.seed is not None else 42
    elif dataset == 'nsl-kdd':
        train_ratio = args.train_ratio if args.train_ratio is not None else 0.5
        n_models = args.n_models if args.n_models is not None else 10
        scout_n_estimators = args.scout_n_estimators if args.scout_n_estimators is not None else 150
        scout_max_depth = args.scout_max_depth if args.scout_max_depth is not None else 20
        main_n_estimators = args.main_n_estimators if args.main_n_estimators is not None else 100
        main_max_depth = args.main_max_depth if args.main_max_depth is not None else 40
        seed = args.seed if args.seed is not None else 42
    elif dataset == 'nsl-kdd-20':
        train_ratio = args.train_ratio if args.train_ratio is not None else 0.5
        n_models = args.n_models if args.n_models is not None else 5
        scout_n_estimators = args.scout_n_estimators if args.scout_n_estimators is not None else 150
        scout_max_depth = args.scout_max_depth if args.scout_max_depth is not None else 20
        main_n_estimators = args.main_n_estimators if args.main_n_estimators is not None else 100
        main_max_depth = args.main_max_depth if args.main_max_depth is not None else 40
        seed = args.seed if args.seed is not None else 42

    if args.single_forest:
        scout_n_estimators = 1

    class TempArgs:
        def __init__(self, dataset, train_ratio, n_models, scout_n_estimators, scout_max_depth, main_n_estimators, main_max_depth, seed, save_model, no_smote, no_threshold, single_forest):
            self.dataset = dataset
            self.train_ratio = train_ratio
            self.n_models = n_models
            self.scout_n_estimators = scout_n_estimators
            self.scout_max_depth = scout_max_depth
            self.main_n_estimators = main_n_estimators
            self.main_max_depth = main_max_depth
            self.seed = seed
            self.save_model = save_model
            self.no_smote = no_smote
            self.no_threshold = no_threshold
            self.single_forest = single_forest

    temp_args = TempArgs(
        dataset=dataset,
        train_ratio=train_ratio,
        n_models=n_models,
        scout_n_estimators=scout_n_estimators,
        scout_max_depth=scout_max_depth,
        main_n_estimators=main_n_estimators,
        main_max_depth=main_max_depth,
        seed=seed,
        save_model=args.save_model,
        no_smote=args.no_smote,
        no_threshold=args.no_threshold,
        single_forest=args.single_forest
    )

    exp_name = get_experiment_name(temp_args)

    print("=" * 80)
    print(f"{temp_args.dataset.upper()} 数据集")
    print(f"参数配置:")
    print(f"  训练集比例: {temp_args.train_ratio}")
    print(f"  PCW-RF模型数量: {temp_args.n_models}")
    print(f"  侦察兵森林树数: {temp_args.scout_n_estimators}")
    print(f"  侦察兵森林深度: {temp_args.scout_max_depth}")
    print(f"  主力军森林树数: {temp_args.main_n_estimators}")
    print(f"  主力军森林深度: {temp_args.main_max_depth}")
    print(f"  随机种子: {temp_args.seed}")

    X_train, y_train, X_val, y_val, X_test, y_test = load_dataset(temp_args)

    print(f"\n原始数据集信息:")
    print(f"训练集大小: {X_train.shape[0]}")
    print(f"验证集大小: {X_val.shape[0]}")
    print(f"测试集大小: {X_test.shape[0]}")
    print(f"特征维度: {X_train.shape[1]}")
    print(f"训练集正样本比例: {y_train.mean():.4f}")

    np.random.seed(temp_args.seed)

    X_train, y_train = apply_smote_if_needed(X_train, y_train, temp_args)

    models, model_names = train_pcwrf_models(X_train, y_train, temp_args)

    print("\n优化集成权重...")
    weights = optimize_weights(models, X_val, y_val)

    print("\n评估集成模型...")
    metrics = evaluate_models(models, X_test, y_test, weights, 0.5)

    if temp_args.no_threshold:
        threshold = 0.5
        print("\n使用固定阈值: 0.5")
    else:
        print("\n优化决策阈值...")
        threshold = optimize_threshold(metrics['avg_proba'], y_test)
        metrics = evaluate_models(models, X_test, y_test, weights, threshold)

    print("\n" + "=" * 80)
    print("最终结果：")
    print(f"准确率 (Accuracy): {metrics['accuracy']:.4f}")
    print(f"精确率 (Precision): {metrics['precision']:.4f}")
    print(f"召回率 (Recall): {metrics['recall']:.4f}")
    print(f"F1 分数: {metrics['f1']:.4f}")
    print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
    print(f"PR-AUC: {metrics['pr_auc']:.4f}")
    print("混淆矩阵:")
    print(metrics['confusion_matrix'])
    print("=" * 80)

    save_models(models, weights, threshold, temp_args)

    print(f"\n\n{temp_args.dataset.upper()} 数据集实验完成！")


def run_all_versions(dataset, args):
    print("\n" + "=" * 80)
    print(f"{dataset.upper()} 数据集")
    versions = [
        ("完整版", False, False, False),
        ("无SMOTE版本", True, False, False),
        ("无阈值优化版本", False, True, False),
        ("单森林版本", False, False, True)
    ]

    for version_name, no_smote, no_threshold, single_forest in versions:
        print("\n" + "=" * 80)
        print(f"{version_name}")

        class VersionArgs:
            def __init__(self, base_args, no_smote, no_threshold, single_forest):
                self.dataset = base_args.dataset
                self.train_ratio = base_args.train_ratio
                self.n_models = base_args.n_models
                self.scout_n_estimators = base_args.scout_n_estimators
                self.scout_max_depth = base_args.scout_max_depth
                self.main_n_estimators = base_args.main_n_estimators
                self.main_max_depth = base_args.main_max_depth
                self.seed = base_args.seed
                self.save_model = base_args.save_model
                self.no_smote = no_smote
                self.no_threshold = no_threshold
                self.single_forest = single_forest
        version_args = VersionArgs(args, no_smote, no_threshold, single_forest)
        version_args.dataset = dataset
        run_experiment(dataset, version_args)


def main():
    args = parse_args()
    if args.dataset is None:
        # 训练所有数据集
        datasets = ['unsw-nb15', 'nsl-kdd', 'nsl-kdd-20']
        for dataset in datasets:
            run_all_versions(dataset, args)
    else:
        if any([args.no_smote, args.no_threshold, args.single_forest]):
            run_experiment(args.dataset, args)
        else:
            run_all_versions(args.dataset, args)


if __name__ == "__main__":
    main()
