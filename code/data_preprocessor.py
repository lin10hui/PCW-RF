import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split


class DataPreprocessor:
    """数据预处理"""

    def __init__(self):
        self.encoders = {}
        self.scalers = {}

    def load_unsw_nb15(self, train_path, test_path, val_size=0.4):
        """加载并预处理UNSW-NB15数据集"""
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)
        X_train = train_df.drop(['id', 'attack_cat', 'label'], axis=1)
        y_train = train_df['label']
        X_test = test_df.drop(['id', 'attack_cat', 'label'], axis=1)
        y_test = test_df['label']
        categorical_cols = ['proto', 'service', 'state']
        encoder = OneHotEncoder(
            handle_unknown='infrequent_if_exist', min_frequency=0.001, max_categories=None)
        X_train_categorical = encoder.fit_transform(
            X_train[categorical_cols]).toarray()
        X_test_categorical = encoder.transform(
            X_test[categorical_cols]).toarray()
        self.encoders['unsw_nb15'] = encoder
        numerical_cols = [
            col for col in X_train.columns if col not in categorical_cols]
        scaler = StandardScaler()
        X_train_numerical = scaler.fit_transform(X_train[numerical_cols])
        X_test_numerical = scaler.transform(X_test[numerical_cols])
        self.scalers['unsw_nb15'] = scaler
        X_train = np.hstack([X_train_numerical, X_train_categorical])
        X_test = np.hstack([X_test_numerical, X_test_categorical])
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=val_size, random_state=42, stratify=y_train)
        return (X_train, y_train), (X_val, y_val), (X_test, y_test)

    def load_nsl_kdd(self, train_path, test_path, val_size=0.4):
        """加载并预处理NSL-KDD数据集"""
        cols = ['duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes', 'land', 'wrong_fragment', 'urgent',
                'hot', 'num_failed_logins', 'logged_in', 'num_compromised', 'root_shell', 'su_attempted', 'num_root',
                'num_file_creations', 'num_shells', 'num_access_files', 'num_outbound_cmds', 'is_host_login', 'is_guest_login',
                'count', 'srv_count', 'serror_rate', 'srv_serror_rate', 'rerror_rate', 'srv_rerror_rate', 'same_srv_rate',
                'diff_srv_rate', 'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count', 'dst_host_same_srv_rate',
                'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate', 'dst_host_srv_diff_host_rate', 'dst_host_serror_rate',
                'dst_host_srv_serror_rate', 'dst_host_rerror_rate', 'dst_host_srv_rerror_rate', 'attack_type', 'difficulty']

        train_df = pd.read_csv(train_path, names=cols)
        test_df = pd.read_csv(test_path, names=cols)

        train_df['label'] = train_df['attack_type'].apply(
            lambda x: 0 if x == 'normal' else 1)
        test_df['label'] = test_df['attack_type'].apply(
            lambda x: 0 if x == 'normal' else 1)

        X_train = train_df.drop(['attack_type', 'difficulty', 'label'], axis=1)
        y_train = train_df['label']

        X_test = test_df.drop(['attack_type', 'difficulty', 'label'], axis=1)
        y_test = test_df['label']

        categorical_cols = ['protocol_type', 'service', 'flag']

        encoder = OneHotEncoder(
            handle_unknown='infrequent_if_exist', min_frequency=0.05, max_categories=None)
        X_train_categorical = encoder.fit_transform(
            X_train[categorical_cols]).toarray()
        X_test_categorical = encoder.transform(
            X_test[categorical_cols]).toarray()

        self.encoders['nsl_kdd'] = encoder

        numerical_cols = [
            col for col in X_train.columns if col not in categorical_cols]

        scaler = StandardScaler()
        X_train_numerical = scaler.fit_transform(X_train[numerical_cols])
        X_test_numerical = scaler.transform(X_test[numerical_cols])

        self.scalers['nsl_kdd'] = scaler

        X_train = np.hstack([X_train_numerical, X_train_categorical])
        X_test = np.hstack([X_test_numerical, X_test_categorical])

        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=val_size, random_state=43, stratify=y_train)

        return (X_train, y_train), (X_val, y_val), (X_test, y_test)

    def load_nsl_kdd_20(self, train_path, test_path, val_size=0.4):
        """加载并预处理NSL-KDD-20数据集"""
        cols = ['duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes', 'land', 'wrong_fragment', 'urgent',
                'hot', 'num_failed_logins', 'logged_in', 'num_compromised', 'root_shell', 'su_attempted', 'num_root',
                'num_file_creations', 'num_shells', 'num_access_files', 'num_outbound_cmds', 'is_host_login', 'is_guest_login',
                'count', 'srv_count', 'serror_rate', 'srv_serror_rate', 'rerror_rate', 'srv_rerror_rate', 'same_srv_rate',
                'diff_srv_rate', 'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count', 'dst_host_same_srv_rate',
                'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate', 'dst_host_srv_diff_host_rate', 'dst_host_serror_rate',
                'dst_host_srv_serror_rate', 'dst_host_rerror_rate', 'dst_host_srv_rerror_rate', 'attack_type', 'difficulty']

        train_df = pd.read_csv(train_path, names=cols)
        test_df = pd.read_csv(test_path, names=cols)

        train_df['label'] = train_df['attack_type'].apply(
            lambda x: 0 if x == 'normal' else 1)
        test_df['label'] = test_df['attack_type'].apply(
            lambda x: 0 if x == 'normal' else 1)

        X_train = train_df.drop(['attack_type', 'difficulty', 'label'], axis=1)
        y_train = train_df['label']

        X_test = test_df.drop(['attack_type', 'difficulty', 'label'], axis=1)
        y_test = test_df['label']

        categorical_cols = ['protocol_type', 'service', 'flag']

        encoder = OneHotEncoder(
            handle_unknown='infrequent_if_exist', min_frequency=0.01, max_categories=None)
        X_train_categorical = encoder.fit_transform(
            X_train[categorical_cols]).toarray()
        X_test_categorical = encoder.transform(
            X_test[categorical_cols]).toarray()

        self.encoders['nsl_kdd_20'] = encoder

        numerical_cols = [
            col for col in X_train.columns if col not in categorical_cols]

        scaler = StandardScaler()
        X_train_numerical = scaler.fit_transform(X_train[numerical_cols])
        X_test_numerical = scaler.transform(X_test[numerical_cols])

        self.scalers['nsl_kdd_20'] = scaler

        X_train = np.hstack([X_train_numerical, X_train_categorical])
        X_test = np.hstack([X_test_numerical, X_test_categorical])

        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=val_size, random_state=43, stratify=y_train)

        return (X_train, y_train), (X_val, y_val), (X_test, y_test)
