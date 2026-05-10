import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, average_precision_score
import pickle


class PCWRandomForest:
    """PCW-RF模型"""

    def __init__(self, scout_n_estimators=300, scout_max_depth=20, main_n_estimators=200, main_max_depth=25, random_state=42):
        """初始化PCW-RF模型"""
        self.scout_n_estimators = scout_n_estimators
        self.scout_max_depth = scout_max_depth
        self.main_n_estimators = main_n_estimators
        self.main_max_depth = main_max_depth
        self.random_state = random_state

        # 模型组件
        self.rf_scout = None  # 侦察兵森林
        self.rf_main = None   # 主力军森林
        self.sample_weights = None  # 样本权重
        self.consensus = None  # 共识度
        self.avg_path_len = None  # 平均路径长度
        self.difficulty = None  # 难度分数
        self.y_train = None  # 训练标签
        self.selected_features = None  # 选择的特征

    def compute_consensus_entropy(self, X):
        """基于熵计算样本的共识度"""
        # 获取每棵树的预测类别
        tree_preds = np.array([tree.predict(X)
                              for tree in self.rf_scout.estimators_])
        # 计算每棵树的类别概率
        p1 = np.mean(tree_preds, axis=0)
        # 计算熵
        entropy = - (p1 * np.log2(p1 + 1e-9) + (1-p1) * np.log2(1-p1 + 1e-9))
        consensus = 1 - entropy / 1.0
        return consensus

    def compute_avg_path_length(self, X):
        """计算样本在决策树中的平均路径长度"""
        path_lengths = []
        # 遍历每棵决策树
        for tree in self.rf_scout.estimators_:
            decision_path = tree.decision_path(X)
            path_len = np.array(decision_path.sum(axis=1)).flatten() - 1
            path_lengths.append(path_len)
        # 转换为数组并计算平均值
        path_lengths = np.array(path_lengths)
        avg_path_len = np.mean(path_lengths, axis=0)
        return avg_path_len

    def compute_sample_weights(self, X_train, y_train):
        """计算样本权重"""
        # 计算共识度
        self.consensus = self.compute_consensus_entropy(X_train)
        # 计算平均路径长度
        self.avg_path_len = self.compute_avg_path_length(X_train)
        # 计算难度分数
        self.difficulty = (1 - self.consensus) * self.avg_path_len
        # 类别加权
        class_weight_factor = np.ones(len(y_train))
        rare_mask = (y_train == 1) & (self.consensus < 0.6)
        class_weight_factor[rare_mask] = 5.0
        # 非线性难度加权
        difficulty_norm = self.difficulty / \
            (np.percentile(self.difficulty, 95) + 1e-9)
        exp_weight = np.exp(4 * difficulty_norm)
        # 组合权重
        sample_weight = class_weight_factor * exp_weight
        sample_weight = np.clip(sample_weight, 0.5, 30)
        self.sample_weights = sample_weight
        return sample_weight

    def train(self, X_train, y_train, feature_selection=True):
        """训练PCW-RF模型"""
        # 存储训练标签
        self.y_train = y_train
        print("1、训练侦察兵森林...")
        # 创建并训练侦察兵森林
        self.rf_scout = RandomForestClassifier(
            n_estimators=self.scout_n_estimators,
            max_depth=self.scout_max_depth,
            min_samples_split=2,
            min_samples_leaf=1,
            random_state=self.random_state,
            n_jobs=-1
        )
        self.rf_scout.fit(X_train, y_train)
        print("\t计算样本难度指标...")
        # 计算样本权重
        sample_weight = self.compute_sample_weights(X_train, y_train)
        # 打印难度指标范围
        print(
            f"\t\t共识度范围: [{self.consensus.min():.4f}, {self.consensus.max():.4f}]")
        print(
            f"\t\t平均路径长度范围: [{self.avg_path_len.min():.2f}, {self.avg_path_len.max():.2f}]")
        print(
            f"\t\t难度分数范围: [{self.difficulty.min():.4f}, {self.difficulty.max():.4f}]")
        print(
            f"\t\t样本权重范围: [{sample_weight.min():.4f}, {sample_weight.max():.4f}]")
        # 特征选择
        if feature_selection:
            print("\t特征选择...")
            importances = self.rf_scout.feature_importances_
            threshold = np.percentile(importances, 20)
            self.selected_features = np.where(importances >= threshold)[0]
            print(
                f"\t\t保留特征数: {len(self.selected_features)} / {X_train.shape[1]}")
            X_train_selected = X_train[:, self.selected_features]
        else:
            X_train_selected = X_train

        print("2、训练主力军森林...")
        # 创建并训练主力军森林
        self.rf_main = RandomForestClassifier(
            n_estimators=self.main_n_estimators,
            max_depth=self.main_max_depth,
            min_samples_split=2,
            min_samples_leaf=1,
            random_state=self.random_state,
            n_jobs=-1
        )
        self.rf_main.fit(X_train_selected, y_train,
                         sample_weight=sample_weight)

        print("PCW-RF 训练完成！")

    def evaluate(self, X_val, y_val):
        """评估模型性能 """
        if self.selected_features is not None:
            X_val = X_val[:, self.selected_features]
        y_pred = self.rf_main.predict(X_val)
        y_pred_proba = self.rf_main.predict_proba(X_val)
        # 计算评估指标
        accuracy = accuracy_score(y_val, y_pred)
        precision = precision_score(y_val, y_pred, zero_division=0)
        recall = recall_score(y_val, y_pred, zero_division=0)
        f1 = f1_score(y_val, y_pred, zero_division=0)
        cm = confusion_matrix(y_val, y_pred)
        # 计算ROC-AUC
        try:
            auc = roc_auc_score(y_val, y_pred_proba[:, 1])
        except:
            auc = 0.0
        # 计算PR-AUC
        try:
            auprc = average_precision_score(y_val, y_pred_proba[:, 1])
        except:
            auprc = 0.0
        # 构建指标字典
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

    def predict(self, X_test):
        """预测数据"""
        if self.selected_features is not None:
            X_test = X_test[:, self.selected_features]
        return self.rf_main.predict(X_test)

    def predict_proba(self, X_test):
        """预测概率"""
        if self.selected_features is not None:
            X_test = X_test[:, self.selected_features]
        return self.rf_main.predict_proba(X_test)

    def find_optimal_threshold(self, X_val, y_val):
        """寻找最优阈值"""
        from sklearn.metrics import f1_score
        if self.selected_features is not None:
            X_val = X_val[:, self.selected_features]
        proba = self.rf_main.predict_proba(X_val)[:, 1]
        # 生成阈值候选
        thresholds = np.linspace(0.1, 0.9, 100)
        best_f1 = 0
        best_th = 0.5
        for th in thresholds:
            y_pred = (proba >= th).astype(int)
            f1 = f1_score(y_val, y_pred, zero_division=0)
            if f1 > best_f1:
                best_f1 = f1
                best_th = th
        return best_th

    def predict_with_threshold(self, X_test, threshold=0.5):
        """测试"""
        if self.selected_features is not None:
            X_test = X_test[:, self.selected_features]
        proba = self.rf_main.predict_proba(X_test)[:, 1]
        # 根据阈值生成测试标签
        return (proba >= threshold).astype(int)

    def save(self, model_path):
        """保存模型"""
        model_data = {
            'rf_scout': self.rf_scout,
            'rf_main': self.rf_main,
            'sample_weights': self.sample_weights,
            'consensus': self.consensus,
            'avg_path_len': self.avg_path_len,
            'difficulty': self.difficulty,
            'scout_n_estimators': self.scout_n_estimators,
            'main_n_estimators': self.main_n_estimators,
            'random_state': self.random_state
        }
        with open(model_path, 'wb') as f:
            pickle.dump(model_data, f)

    def load(self, model_path):
        """加载模型"""
        # 加载模型数据
        with open(model_path, 'rb') as f:
            model_data = pickle.load(f)
        # 恢复模型组件
        self.rf_scout = model_data['rf_scout']
        self.rf_main = model_data['rf_main']
        self.sample_weights = model_data['sample_weights']
        self.consensus = model_data['consensus']
        self.avg_path_len = model_data['avg_path_len']
        self.difficulty = model_data['difficulty']
        self.scout_n_estimators = model_data['scout_n_estimators']
        self.main_n_estimators = model_data['main_n_estimators']
        self.random_state = model_data['random_state']
