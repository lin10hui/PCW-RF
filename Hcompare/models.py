from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
import xgboost as xgb
import lightgbm as lgb
import torch
import torch.nn as nn
import numpy as np
import torch.optim as optim
from sklearn.metrics import f1_score

# m0: 随机森林


class RandomForestModel:
    def __init__(self, n_estimators=100, random_state=42):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators, random_state=random_state, n_jobs=-1)

    def train(self, X_train, y_train):
        """训练模型"""
        X_train = np.array(X_train)
        y_train = np.array(y_train)
        self.model.fit(X_train, y_train)

    def predict(self, X_test):
        """测试"""
        X_test = np.array(X_test)
        return self.model.predict(X_test)

    def predict_proba(self, X_test):
        """测试概率"""
        X_test = np.array(X_test)
        return self.model.predict_proba(X_test)

# m1: 随机森林集成


class RFEnsembleModel:
    def __init__(self, n_models=5, n_estimators=150, max_depth=25, random_state=42):
        self.n_models = n_models
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self.models = []
        self.weights = None

    def train(self, X_train, y_train):
        """训练模型"""
        X_train = np.array(X_train)
        y_train = np.array(y_train)
        # 训练多个随机森林模型
        for i in range(self.n_models):
            model = RandomForestClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                random_state=self.random_state + i,
                n_jobs=-1
            )
            model.fit(X_train, y_train)
            self.models.append(model)

    def predict(self, X_test):
        """测试"""
        X_test = np.array(X_test)
        test_probas = []
        for model in self.models:
            proba = model.predict_proba(X_test)[:, 1]
            test_probas.append(proba)
        test_probas = np.array(test_probas)
        avg_proba = np.average(test_probas, axis=0, weights=self.weights)
        y_pred_final = (avg_proba >= self.threshold).astype(int)
        return y_pred_final

    def predict_proba(self, X_test):
        """测试概率"""
        X_test = np.array(X_test)
        test_probas = []
        for model in self.models:
            proba = model.predict_proba(X_test)[:, 1]
            test_probas.append(proba)
        test_probas = np.array(test_probas)
        avg_proba = np.average(test_probas, axis=0, weights=self.weights)
        return np.column_stack((1 - avg_proba, avg_proba))

    def optimize_weights(self, X_val, y_val):
        """优化模型权重"""
        X_val = np.array(X_val)
        y_val = np.array(y_val)
        val_probas = []
        for model in self.models:
            proba = model.predict_proba(X_val)[:, 1]
            val_probas.append(proba)
        val_probas = np.array(val_probas)
        best_f1 = 0
        best_weights = np.ones(len(self.models)) / len(self.models)
        if len(self.models) <= 5:
            for w1 in np.linspace(0, 1, 6):
                for w2 in np.linspace(0, 1-w1, 6):
                    if len(self.models) == 2:
                        weights = np.array([w1, 1-w1])
                    elif len(self.models) == 3:
                        weights = np.array([w1, w2, 1-w1-w2])
                    elif len(self.models) == 4:
                        for w3 in np.linspace(0, 1-w1-w2, 6):
                            weights = np.array([w1, w2, w3, 1-w1-w2-w3])
                            avg_proba = np.average(
                                val_probas, axis=0, weights=weights)
                            y_pred = (avg_proba >= 0.5).astype(int)
                            f1 = f1_score(y_val, y_pred, zero_division=0)
                            if f1 > best_f1:
                                best_f1 = f1
                                best_weights = weights
                    elif len(self.models) == 5:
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
                            [w1, w2] + [(1-w1-w2)/(len(self.models)-2)] * (len(self.models)-2))
                        avg_proba = np.average(
                            val_probas, axis=0, weights=weights)
                        y_pred = (avg_proba >= 0.5).astype(int)
                        f1 = f1_score(y_val, y_pred, zero_division=0)
                        if f1 > best_f1:
                            best_f1 = f1
                            best_weights = weights
        else:
            best_weights = np.ones(len(self.models)) / len(self.models)
            avg_proba = np.average(val_probas, axis=0, weights=best_weights)
            y_pred = (avg_proba >= 0.5).astype(int)
            best_f1 = f1_score(y_val, y_pred, zero_division=0)

        self.weights = best_weights
        return best_weights

# m2: XGBoost


class XGBoostModel:
    def __init__(self, random_state=42):
        self.model = xgb.XGBClassifier(random_state=random_state)

    def train(self, X_train, y_train):
        """训练模型"""
        self.model.fit(X_train, y_train)

    def predict(self, X_test):
        """测试"""
        return self.model.predict(X_test)

    def predict_proba(self, X_test):
        """测试概率"""
        return self.model.predict_proba(X_test)

# m3: LightGBM


class LightGBMModel:
    def __init__(self, random_state=42):
        self.model = lgb.LGBMClassifier(random_state=random_state)

    def train(self, X_train, y_train):
        """训练模型"""
        self.model.fit(X_train, y_train)

    def predict(self, X_test):
        """测试"""
        return self.model.predict(X_test)

    def predict_proba(self, X_test):
        """测试概率"""
        return self.model.predict_proba(X_test)

# m4: AdaBoost


class AdaBoostModel:
    def __init__(self, n_estimators=50, random_state=42):
        self.model = AdaBoostClassifier(
            n_estimators=n_estimators, random_state=random_state)

    def train(self, X_train, y_train):
        """训练模型"""
        self.model.fit(X_train, y_train)

    def predict(self, X_test):
        """测试"""
        return self.model.predict(X_test)

    def predict_proba(self, X_test):
        """测试概率"""
        return self.model.predict_proba(X_test)

# m5: GBDT


class GBDTModel:
    def __init__(self, n_estimators=100, random_state=42):
        self.model = GradientBoostingClassifier(
            n_estimators=n_estimators, random_state=random_state)

    def train(self, X_train, y_train):
        """训练模型"""
        self.model.fit(X_train, y_train)

    def predict(self, X_test):
        """测试"""
        return self.model.predict(X_test)

    def predict_proba(self, X_test):
        """测试概率"""
        return self.model.predict_proba(X_test)

# m7: 决策树


class DecisionTreeModel:
    def __init__(self, random_state=42):
        self.model = DecisionTreeClassifier(random_state=random_state)

    def train(self, X_train, y_train):
        """训练模型"""
        self.model.fit(X_train, y_train)

    def predict(self, X_test):
        """测试"""
        return self.model.predict(X_test)

    def predict_proba(self, X_test):
        """测试概率"""
        return self.model.predict_proba(X_test)

# m8: 朴素贝叶斯


class NaiveBayesModel:
    def __init__(self):
        self.model = GaussianNB()

    def train(self, X_train, y_train):
        """训练模型"""
        self.model.fit(X_train, y_train)

    def predict(self, X_test):
        """测试"""
        return self.model.predict(X_test)

    def predict_proba(self, X_test):
        """测试概率"""
        return self.model.predict_proba(X_test)

# m9: KNN


class KNNModel:
    def __init__(self, n_neighbors=5):
        self.model = KNeighborsClassifier(n_neighbors=n_neighbors)

    def train(self, X_train, y_train):
        """训练模型"""
        self.model.fit(X_train, y_train)

    def predict(self, X_test):
        """测试"""
        return self.model.predict(X_test)

    def predict_proba(self, X_test):
        """测试概率"""
        return self.model.predict_proba(X_test)

# m10: DNN


class DNNModel:
    def __init__(self, input_dim, random_state=42):
        torch.manual_seed(random_state)
        # 构建DNN模型
        self.model = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 2)
        )
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)

    def __call__(self, x):
        """调用模型"""
        return self.model(x)

    def train(self, X_train, y_train, epochs=10, batch_size=32):
        """训练模型"""
        X_train = np.array(X_train)
        y_train = np.array(y_train)
        X_train = torch.tensor(X_train, dtype=torch.float32)
        y_train = torch.tensor(y_train, dtype=torch.long)
        for epoch in range(epochs):
            for i in range(0, len(X_train), batch_size):
                batch_X = X_train[i:i+batch_size]
                batch_y = y_train[i:i+batch_size]

                self.optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = self.criterion(outputs, batch_y)
                loss.backward()
                self.optimizer.step()

    def predict(self, X_test):
        """测试"""
        X_test = np.array(X_test)
        X_test = torch.tensor(X_test, dtype=torch.float32)
        with torch.no_grad():
            outputs = self.model(X_test)
            _, predicted = torch.max(outputs, 1)
        return predicted.numpy()

    def predict_proba(self, X_test):
        """测试概率"""
        X_test = np.array(X_test)
        X_test = torch.tensor(X_test, dtype=torch.float32)
        with torch.no_grad():
            outputs = self.model(X_test)
            probabilities = torch.softmax(outputs, dim=1)
        return probabilities.numpy()

# m11: CNN


class CNNModel:
    def __init__(self, input_dim, random_state=42):
        torch.manual_seed(random_state)
        self.input_dim = input_dim
        # 构建CNN模型
        self.model = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=32,
                      kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Flatten(),
            nn.Linear(32 * (input_dim // 2), 64),
            nn.ReLU(),
            nn.Linear(64, 2)
        )
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)

    def __call__(self, x):
        """调用模型"""
        x = x.unsqueeze(1)
        return self.model(x)

    def train(self, X_train, y_train, epochs=10, batch_size=32):
        """训练模型"""
        X_train = np.array(X_train)
        y_train = np.array(y_train)
        X_train = torch.tensor(X_train, dtype=torch.float32)
        y_train = torch.tensor(y_train, dtype=torch.long)
        for epoch in range(epochs):
            for i in range(0, len(X_train), batch_size):
                batch_X = X_train[i:i+batch_size]
                batch_y = y_train[i:i+batch_size]
                self.optimizer.zero_grad()
                batch_X = batch_X.unsqueeze(1)
                outputs = self.model(batch_X)
                loss = self.criterion(outputs, batch_y)
                loss.backward()
                self.optimizer.step()

    def predict(self, X_test):
        """测试"""
        X_test = np.array(X_test)
        X_test = torch.tensor(X_test, dtype=torch.float32)
        X_test = X_test.unsqueeze(1)
        with torch.no_grad():
            outputs = self.model(X_test)
            _, predicted = torch.max(outputs, 1)
        return predicted.numpy()

    def predict_proba(self, X_test):
        """测试概率"""
        X_test = np.array(X_test)
        X_test = torch.tensor(X_test, dtype=torch.float32)
        X_test = X_test.unsqueeze(1)
        with torch.no_grad():
            outputs = self.model(X_test)
            probabilities = torch.softmax(outputs, dim=1)
        return probabilities.numpy()

# m12: LSTM


class LSTMModel:
    def __init__(self, input_dim, hidden_dim=64, random_state=42):
        torch.manual_seed(random_state)

        self.hidden_dim = hidden_dim
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 2)

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(
            list(self.lstm.parameters()) + list(self.fc.parameters()), lr=0.001)

    def __call__(self, x):
        """调用模型"""
        x = x.unsqueeze(1)
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.fc(out)
        return out

    def train(self, X_train, y_train, epochs=10, batch_size=32):
        """训练模型"""
        X_train = np.array(X_train)
        y_train = np.array(y_train)
        X_train = torch.tensor(X_train, dtype=torch.float32)
        y_train = torch.tensor(y_train, dtype=torch.long)
        for epoch in range(epochs):
            for i in range(0, len(X_train), batch_size):
                batch_X = X_train[i:i+batch_size]
                batch_y = y_train[i:i+batch_size]
                self.optimizer.zero_grad()
                batch_X = batch_X.unsqueeze(1)
                out, _ = self.lstm(batch_X)
                out = out[:, -1, :]
                outputs = self.fc(out)
                loss = self.criterion(outputs, batch_y)
                loss.backward()
                self.optimizer.step()

    def predict(self, X_test):
        """测试 """
        X_test = np.array(X_test)
        X_test = torch.tensor(X_test, dtype=torch.float32)
        X_test = X_test.unsqueeze(1)
        with torch.no_grad():
            out, _ = self.lstm(X_test)
            out = out[:, -1, :]
            outputs = self.fc(out)
            _, predicted = torch.max(outputs, 1)
        return predicted.numpy()

    def predict_proba(self, X_test):
        """测试概率"""
        X_test = np.array(X_test)
        X_test = torch.tensor(X_test, dtype=torch.float32)
        X_test = X_test.unsqueeze(1)
        with torch.no_grad():
            out, _ = self.lstm(X_test)
            out = out[:, -1, :]
            outputs = self.fc(out)
            probabilities = torch.softmax(outputs, dim=1)
        return probabilities.numpy()

# m13: RNN


class RNNModel:
    def __init__(self, input_dim, hidden_dim=64, random_state=42):
        torch.manual_seed(random_state)
        self.hidden_dim = hidden_dim
        self.rnn = nn.RNN(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 2)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(
            list(self.rnn.parameters()) + list(self.fc.parameters()), lr=0.001)

    def __call__(self, x):
        """调用模型"""
        x = x.unsqueeze(1)
        out, _ = self.rnn(x)
        out = out[:, -1, :]
        out = self.fc(out)
        return out

    def train(self, X_train, y_train, epochs=10, batch_size=32):
        """训练模型"""
        X_train = np.array(X_train)
        y_train = np.array(y_train)
        X_train = torch.tensor(X_train, dtype=torch.float32)
        y_train = torch.tensor(y_train, dtype=torch.long)
        for epoch in range(epochs):
            for i in range(0, len(X_train), batch_size):
                batch_X = X_train[i:i+batch_size]
                batch_y = y_train[i:i+batch_size]
                self.optimizer.zero_grad()
                batch_X = batch_X.unsqueeze(1)
                out, _ = self.rnn(batch_X)
                out = out[:, -1, :]
                outputs = self.fc(out)
                loss = self.criterion(outputs, batch_y)
                loss.backward()
                self.optimizer.step()

    def predict(self, X_test):
        """测试"""
        X_test = np.array(X_test)
        X_test = torch.tensor(X_test, dtype=torch.float32)
        X_test = X_test.unsqueeze(1)
        with torch.no_grad():
            out, _ = self.rnn(X_test)
            out = out[:, -1, :]
            outputs = self.fc(out)
            _, predicted = torch.max(outputs, 1)
        return predicted.numpy()

    def predict_proba(self, X_test):
        """测试概率"""
        X_test = np.array(X_test)
        X_test = torch.tensor(X_test, dtype=torch.float32)
        X_test = X_test.unsqueeze(1)
        with torch.no_grad():
            out, _ = self.rnn(X_test)
            out = out[:, -1, :]
            outputs = self.fc(out)
            probabilities = torch.softmax(outputs, dim=1)
        return probabilities.numpy()
