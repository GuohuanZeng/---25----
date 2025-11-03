import pandas as pd
import numpy as np
import random
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder, MinMaxScaler, PolynomialFeatures
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import precision_recall_curve, auc, recall_score, precision_score, classification_report, \
    confusion_matrix
from sklearn.feature_selection import SelectFromModel, VarianceThreshold
from sklearn.cluster import KMeans
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline
import xgboost as xgb
import lightgbm as lgb
import warnings
from scipy.stats import ks_2samp, entropy
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, Lambda, Layer
from tensorflow.keras import backend as K
from tensorflow.keras.losses import mse
import tensorflow as tf

# 设置随机种子，确保结果可重现
SEED = 42
np.random.seed(SEED)
random.seed(SEED)
tf.random.set_seed(SEED)

warnings.filterwarnings('ignore')
plt.style.use('ggplot')
plt.rcParams['font.sans-serif'] = ['SimHei']  # 解决中文显示问题
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 1.数据加载与初步探索
train_df = pd.read_excel(r'C:\Users\Lenovo\Desktop\初赛选手数据\训练数据集.xlsx', sheet_name='Sheet1')
test_df = pd.read_excel(r'C:\Users\Lenovo\Desktop\初赛选手数据\测试集.xlsx', sheet_name='Sheet1')

print("训练集形状:", train_df.shape)
print("测试集形状:", test_df.shape)
print("\n训练集前5行:")
print(train_df.head())
print("\n训练集目标变量分布:")
print(train_df['target'].value_counts(normalize=True))

print("\n训练集缺失值情况:")
print(train_df.isnull().sum())
print("\n测试集缺失值情况:")
print(test_df.isnull().sum())

print("\n训练集数据类型:")
print(train_df.dtypes)

# 2.数据预处理
X_train = train_df.drop('target', axis=1)
y_train = train_df['target']
X_test = test_df.copy()

# 初始特征分类与命名跟踪
id_cols = [col for col in X_train.columns if 'id' in col.lower()]
numeric_features = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
numeric_features = [col for col in numeric_features if col not in id_cols]
categorical_features = X_train.select_dtypes(include=['object', 'category']).columns.tolist()
categorical_features = [col for col in categorical_features if col not in id_cols]

print("初始数值型特征:", numeric_features)
print("初始类别型特征:", categorical_features)


def handle_outliers(df, columns, method='iqr', z_threshold=3, train_stats=None):
    df_clean = df.copy()
    if train_stats is None:
        stats = {}
        for col in columns:
            if method == 'iqr':
                Q1 = df_clean[col].quantile(0.25)
                Q3 = df_clean[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                stats[col] = (lower_bound, upper_bound)
                df_clean[col] = df_clean[col].clip(lower_bound, upper_bound)
            elif method == 'zscore':
                mean = df_clean[col].mean()
                std = df_clean[col].std()
                median = df_clean[col].median()
                stats[col] = (mean, std, median)
                z_scores = np.abs((df_clean[col] - mean) / std)
                df_clean[col] = np.where(z_scores > z_threshold, median, df_clean[col])
        return df_clean, stats
    else:
        for col in columns:
            if method == 'iqr':
                lower_bound, upper_bound = train_stats[col]
                df_clean[col] = df_clean[col].clip(lower_bound, upper_bound)
            elif method == 'zscore':
                mean, std, median = train_stats[col]
                z_scores = np.abs((df_clean[col] - mean) / std)
                df_clean[col] = np.where(z_scores > z_threshold, median, df_clean[col])
        return df_clean


X_train_clean, outlier_stats = handle_outliers(X_train, numeric_features, method='iqr')
X_test_clean = handle_outliers(X_test, numeric_features, method='iqr', train_stats=outlier_stats)

# 更新异常值处理后的特征列表（保持不变，仅值变化）
numeric_features_after_outlier = numeric_features.copy()
categorical_features_after_outlier = categorical_features.copy()


# 3.特征工程（增加时间序列、交互和黑箱特征）
class VAEFeatureGenerator:
    """变分自编码器用于生成潜在特征和合成样本"""

    def __init__(self, latent_dim=5, epochs=50, batch_size=32, random_state=SEED):
        self.latent_dim = latent_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.encoder = None
        self.decoder = None
        self.model = None
        self.scaler = MinMaxScaler()  # VAE对数据范围敏感，使用0-1缩放
        self.random_state = random_state
        # 设置TensorFlow随机种子
        tf.random.set_seed(random_state)

    # 定义采样层
    def sampling(self, args):
        z_mean, z_log_var = args
        epsilon = K.random_normal(shape=K.shape(z_mean), seed=self.random_state)
        return z_mean + K.exp(0.5 * z_log_var) * epsilon

    # 定义KL损失层（计算并添加KL损失）
    class KLLossLayer(Layer):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)

        def call(self, inputs):
            z_mean, z_log_var = inputs
            # 计算KL损失并添加到模型
            kl_loss = -0.5 * K.sum(1 + z_log_var - K.square(z_mean) - K.exp(z_log_var), axis=-1)
            self.add_loss(K.mean(kl_loss))
            return z_mean  # 不改变输入，仅传递

    # 定义重构损失层（计算并添加重构损失）
    class ReconstructionLossLayer(Layer):
        def __init__(self, input_dim, **kwargs):
            self.input_dim = input_dim  # 输入特征维度
            super().__init__(**kwargs)

        def call(self, inputs):
            input_layer, output = inputs  # 输入原始数据和重构数据
            # 计算重构损失并添加到模型
            reconstruction_loss = mse(input_layer, output)  # 均方误差
            reconstruction_loss *= self.input_dim  # 乘以特征维度（缩放损失）
            self.add_loss(K.mean(reconstruction_loss))
            return output  # 返回重构结果，不改变数据

    def build_model(self, input_dim):
        # 编码器
        input_layer = Input(shape=(input_dim,), name='encoder_input')
        x = Dense(64, activation='relu',
                  kernel_initializer=tf.keras.initializers.GlorotUniform(seed=self.random_state))(input_layer)
        x = Dense(32, activation='relu',
                  kernel_initializer=tf.keras.initializers.GlorotUniform(seed=self.random_state))(x)
        z_mean = Dense(self.latent_dim, name='z_mean',
                       kernel_initializer=tf.keras.initializers.GlorotUniform(seed=self.random_state))(x)
        z_log_var = Dense(self.latent_dim, name='z_log_var',
                          kernel_initializer=tf.keras.initializers.GlorotUniform(seed=self.random_state))(x)

        # 使用KL损失层添加KL损失
        z_mean_with_loss = self.KLLossLayer()([z_mean, z_log_var])
        z = Lambda(self.sampling, output_shape=(self.latent_dim,), name='z')([z_mean, z_log_var])
        self.encoder = Model(input_layer, [z_mean, z_log_var, z], name='encoder')

        # 解码器
        latent_input = Input(shape=(self.latent_dim,), name='z_sampling')
        x = Dense(32, activation='relu',
                  kernel_initializer=tf.keras.initializers.GlorotUniform(seed=self.random_state))(latent_input)
        x = Dense(64, activation='relu',
                  kernel_initializer=tf.keras.initializers.GlorotUniform(seed=self.random_state))(x)
        output_layer = Dense(input_dim, activation='sigmoid',
                             kernel_initializer=tf.keras.initializers.GlorotUniform(seed=self.random_state))(x)
        self.decoder = Model(latent_input, output_layer, name='decoder')

        # 完整VAE模型（通过重构损失层添加重构损失）
        z = self.encoder(input_layer)[2]  # 获取采样的潜在变量
        reconstruction_output = self.decoder(z)  # 解码器输出重构结果
        # 通过自定义层添加重构损失（确保张量操作在层内）
        final_output = self.ReconstructionLossLayer(input_dim)([input_layer, reconstruction_output])
        self.model = Model(input_layer, final_output, name='vae')

        # 编译模型（无需额外损失，所有损失已通过层添加）
        self.model.compile(optimizer='adam')

    def fit(self, X):
        X_scaled = self.scaler.fit_transform(X)
        self.build_model(X_scaled.shape[1])
        self.model.fit(X_scaled, epochs=self.epochs, batch_size=self.batch_size, verbose=0, shuffle=True)
        return self

    def transform(self, X):
        X_scaled = self.scaler.transform(X)
        z_mean, _, _ = self.encoder.predict(X_scaled, verbose=0)  # 取均值作为稳定特征
        return z_mean

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)

    def generate_samples(self, X, n_samples):
        """生成与输入数据分布相似的合成样本"""
        X_scaled = self.scaler.transform(X)
        z_mean, z_log_var, _ = self.encoder.predict(X_scaled, verbose=0)

        # 从潜在空间采样
        z_samples = np.random.normal(
            loc=np.mean(z_mean, axis=0),
            scale=np.exp(np.mean(z_log_var, axis=0) / 2),
            size=(n_samples, self.latent_dim)
        )

        # 解码生成样本
        generated_scaled = self.decoder.predict(z_samples, verbose=0)
        generated_samples = self.scaler.inverse_transform(generated_scaled)
        return generated_samples


def create_time_series_features(df):
    """生成时间序列特征并返回新特征名称列表"""
    df_new = df.copy()
    new_features = []

    # 时间相关特征
    time_cols = [col for col in df.columns if 'date' in col.lower() or 'time' in col.lower()]

    # 逾期频率与趋势特征
    if 'recent_overdue_dates' in df.columns:
        # 近3个月逾期频率
        df_new['overdue_freq_3m'] = df_new['recent_overdue_dates'].apply(
            lambda x: sum(1 for d in x if pd.Timestamp(d) >= pd.Timestamp.now() - pd.DateOffset(months=3))
            if isinstance(x, list) else 0
        )
        new_features.append('overdue_freq_3m')

        # 逾期频率变化趋势（斜率）
        def calculate_trend(dates):
            if not isinstance(dates, list) or len(dates) < 2:
                return 0
            sorted_dates = sorted(pd.to_datetime(dates))
            months = [(d.year - sorted_dates[0].year) * 12 + (d.month - sorted_dates[0].month)
                      for d in sorted_dates]
            return np.polyfit(months, [1] * len(months), 1)[0]  # 计算线性趋势

        df_new['overdue_trend'] = df_new['recent_overdue_dates'].apply(calculate_trend)
        new_features.append('overdue_trend')

    # 账户时间特征
    if 'account_open_date' in df.columns:
        df_new['account_age_months'] = (pd.Timestamp.now() - pd.to_datetime(df_new['account_open_date'])).dt.days // 30
        new_features.append('account_age_months')

        # 最近6个月活跃度变化
        if 'transaction_counts_6m' in df.columns:
            df_new['activity_change_rate'] = df_new['transaction_counts_6m'] / (df_new['account_age_months'] + 1)
            new_features.append('activity_change_rate')

    # 贷款申请间隔特征
    if 'last_application_date' in df.columns and 'current_application_date' in df.columns:
        df_new['application_interval_days'] = (
                pd.to_datetime(df_new['current_application_date']) -
                pd.to_datetime(df_new['last_application_date'])
        ).dt.days.fillna(-1)
        new_features.append('application_interval_days')

    return df_new, new_features


def create_interaction_features(df):
    """生成交互特征并返回新特征名称列表"""
    df_new = df.copy()
    new_features = []

    # 贷款类型与金额的交互
    if 'loan_type' in df.columns and 'amount' in df.columns:
        # 为主要贷款类型创建交互项
        top_loan_types = df['loan_type'].value_counts().head(3).index
        for loan_type in top_loan_types:
            feat_name = f'is_{loan_type}_high_amount'
            df_new[feat_name] = ((df_new['loan_type'] == loan_type) &
                                 (df_new['amount'] > df_new['amount'].median())).astype(int)
            new_features.append(feat_name)

    # 多特征交叉组合
    if 'income' in df.columns and 'credit_score' in df.columns and 'overdue_times' in df.columns:
        df_new['risk_income_ratio'] = (df_new['overdue_times'] + 1) / (
                df_new['income'] / (df_new['credit_score'] + 1) + 1)
        new_features.append('risk_income_ratio')

    # 担保类型与贷款期限的交互
    if 'guarantee_type' in df.columns and 'loan_term' in df.columns:
        df_new['guarantee_term_risk'] = df_new.groupby(['guarantee_type', 'loan_term'])['amount'].transform('mean')
        df_new['guarantee_term_risk'] = df_new['guarantee_term_risk'] / (df_new['amount'] + 1)
        new_features.append('guarantee_term_risk')

    # 收入与贷款期限的交互
    if 'income' in df.columns and 'loan_term' in df.columns:
        df_new['income_per_month'] = df_new['income'] / (df_new['loan_term'] + 1)
        new_features.append('income_per_month')

    # 信用分与贷款金额的交互
    if 'credit_score' in df.columns and 'amount' in df.columns:
        df_new['credit_amount_ratio'] = df_new['credit_score'] / (df_new['amount'] + 1)
        new_features.append('credit_amount_ratio')

    return df_new, new_features


def create_blackbox_features(df, numeric_cols):
    """生成黑箱特征并返回新特征名称列表"""
    df_new = df.copy()
    new_features = []
    num_df = df[numeric_cols].copy()

    # 1. 多项式交互特征 - 用原始特征名组合命名
    poly = PolynomialFeatures(degree=2, include_bias=False, interaction_only=True)
    poly_features = poly.fit_transform(num_df.fillna(num_df.median()))
    # 获取原始特征名组合的交互特征名，替换特殊字符确保可读性
    poly_feature_names = poly.get_feature_names_out(num_df.columns)
    poly_feature_names = [name.replace(' ', '_x_').replace('^', '_pow_') for name in poly_feature_names]
    poly_df = pd.DataFrame(poly_features, columns=poly_feature_names, index=df.index)
    new_features.extend(poly_feature_names)

    # 2. 聚类特征
    kmeans = KMeans(n_clusters=5, random_state=SEED)
    df_new['cluster_label'] = kmeans.fit_predict(num_df.fillna(num_df.median()))
    new_features.append('cluster_label')

    # 3. 特征分箱统计
    for col in ['income', 'credit_score'] if all(c in numeric_cols for c in ['income', 'credit_score']) else []:
        bin_feat = f'{col}_bin'
        df_new[bin_feat] = pd.qcut(df_new[col], 5, labels=False, duplicates='drop', random_state=SEED)
        new_features.append(bin_feat)

        for target_col in ['amount', 'overdue_times'] if all(
                c in df.columns for c in ['amount', 'overdue_times']) else []:
            stat_feat = f'{col}_bin_{target_col}_mean'
            df_new[stat_feat] = df_new.groupby(bin_feat)[target_col].transform('mean')
            new_features.append(stat_feat)

    # 合并多项式特征
    df_new = pd.concat([df_new, poly_df], axis=1)
    return df_new, new_features


def create_business_features(df):
    """扩展业务特征工程，整合各类新特征并返回新特征列表"""
    df_new = df.copy()
    new_features = []

    # 原有业务特征
    if 'amount' in df.columns and 'income' in df.columns:
        df_new['loan_burden_ratio'] = df_new['amount'] / (df_new['income'] + 1)
        new_features.append('loan_burden_ratio')

    if 'overdue_times' in df.columns and 'loan_history' in df.columns:
        df_new['overdue_risk_index'] = df_new['overdue_times'] / (df_new['loan_history'] + 1)
        new_features.append('overdue_risk_index')

    if 'amount' in df.columns and 'length' in df.columns and 'income' in df.columns:
        df_new['monthly_payment_pressure'] = df_new['amount'] / (df_new['length'] * df_new['income'] + 1)
        new_features.append('monthly_payment_pressure')

    if 'loan_history' in df.columns and 'recent_account_months' in df.columns:
        df_new['credit_history_depth'] = df_new['loan_history'] / (df_new['recent_account_months'] + 1)
        new_features.append('credit_history_depth')

    if 'amount' in df.columns and 'credict_limit' in df.columns:
        df_new['credit_limit_usage'] = df_new['amount'] / (df_new['credict_limit'] + 1)
        new_features.append('credit_limit_usage')

    if 'income' in df.columns and 'total_balance' in df.columns and 'amount' in df.columns:
        df_new['income_debt_ratio'] = df_new['income'] / (df_new['total_balance'] + df_new['amount'] + 1)
        new_features.append('income_debt_ratio')

    # 添加时间序列特征
    df_new, time_feats = create_time_series_features(df_new)
    new_features.extend(time_feats)

    # 添加交互特征
    df_new, interaction_feats = create_interaction_features(df_new)
    new_features.extend(interaction_feats)

    return df_new, new_features


def enhance_features_with_vae(X_train, X_test, numeric_cols, latent_dim=5):
    """结合VAE生成新特征，同步更新特征名称列表"""
    # 先生成黑箱特征
    X_train_blackbox, blackbox_feats = create_blackbox_features(X_train, numeric_cols)
    X_test_blackbox, _ = create_blackbox_features(X_test, numeric_cols)  # 测试集不重新生成特征名

    # 更新数值列（包含新生成的黑箱特征）
    updated_numeric = X_train_blackbox.select_dtypes(include=['int64', 'float64']).columns.tolist()
    updated_numeric = [col for col in updated_numeric if
                       col not in [col for col in X_train.columns if 'id' in col.lower()]]

    # 处理缺失值
    train_num = X_train_blackbox[updated_numeric].copy()
    test_num = X_test_blackbox[updated_numeric].copy()

    imputer = SimpleImputer(strategy='median')
    train_num_imputed = imputer.fit_transform(train_num)
    test_num_imputed = imputer.transform(test_num)

    # VAE特征生成
    vae = VAEFeatureGenerator(latent_dim=latent_dim, epochs=50, batch_size=32, random_state=SEED)
    train_vae_features = vae.fit_transform(train_num_imputed)
    test_vae_features = vae.transform(test_num_imputed)

    # 合并所有特征
    vae_feature_names = [f'vae_feature_{i + 1}' for i in range(latent_dim)]
    train_vae_df = pd.DataFrame(train_vae_features, columns=vae_feature_names, index=X_train.index)
    test_vae_df = pd.DataFrame(test_vae_features, columns=vae_feature_names, index=X_test.index)

    X_train_enhanced = pd.concat([X_train_blackbox, train_vae_df], axis=1)
    X_test_enhanced = pd.concat([X_test_blackbox, test_vae_df], axis=1)

    # 删除重复列（保留首次出现的列，后续重复列丢弃）
    X_train_enhanced = X_train_enhanced.loc[:, ~X_train_enhanced.columns.duplicated()]
    X_test_enhanced = X_test_enhanced.loc[:, ~X_test_enhanced.columns.duplicated()]

    # 特征列表去重（保持原始顺序，避免重复特征名）
    all_new_features = list(dict.fromkeys(blackbox_feats + vae_feature_names))
    updated_numeric_unique = list(dict.fromkeys(updated_numeric + vae_feature_names))

    return X_train_enhanced, X_test_enhanced, all_new_features, updated_numeric_unique


# 执行特征增强并同步跟踪特征名
X_train_business, business_feats = create_business_features(X_train_clean)
X_test_business, _ = create_business_features(X_test_clean)  # 测试集不重新生成特征名

# 更新业务特征后的数值型特征列表
updated_numeric_features = X_train_business.select_dtypes(include=['int64', 'float64']).columns.tolist()
updated_numeric_features = [col for col in updated_numeric_features if col not in id_cols]
updated_categorical_features = X_train_business.select_dtypes(include=['object', 'category']).columns.tolist()
updated_categorical_features = [col for col in updated_categorical_features if col not in id_cols]

print("业务特征工程后数值型特征:", updated_numeric_features)
print("业务特征工程后类别型特征:", updated_categorical_features)
print("新增业务特征:", business_feats)

# 增强特征并获取新特征名称
X_train_enhanced, X_test_enhanced, new_feats, enhanced_numeric_features = enhance_features_with_vae(
    X_train_business, X_test_business, updated_numeric_features, latent_dim=5
)

# 最终增强后的特征分类
new_numeric_features = list(dict.fromkeys(enhanced_numeric_features))  # 去重并保留顺序
new_categorical_features = X_train_enhanced.select_dtypes(include=['object', 'category']).columns.tolist()
new_categorical_features = [col for col in new_categorical_features if col not in id_cols]

print("增强后的数值型特征（含VAE和黑箱特征）:", new_numeric_features)
print("增强后的类别型特征:", new_categorical_features)
print("新增增强特征总数:", len(new_feats))

# 预处理管道与特征名映射
numeric_transformer_new = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer_new = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor_new = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer_new, new_numeric_features),
        ('cat', categorical_transformer_new, new_categorical_features)
    ])

# 此时预处理无重复列，可正常执行
X_train_preprocessed_new = preprocessor_new.fit_transform(X_train_enhanced)
X_test_preprocessed_new = preprocessor_new.transform(X_test_enhanced)

# 生成完整特征名列表（包含独热编码后的特征）
new_cat_feature_names = list(
    preprocessor_new.named_transformers_['cat']['onehot'].get_feature_names_out(new_categorical_features))
all_feature_names_new = new_numeric_features + new_cat_feature_names

print("特征增强后总特征数量:", len(all_feature_names_new))


# 4.增强版特征筛选
def calculate_distribution_distance(train_feat, test_feat, feature_type='numeric'):
    if feature_type == 'numeric':
        stat, _ = ks_2samp(train_feat, test_feat)
        return stat
    else:
        train_counts = pd.Series(train_feat).value_counts(normalize=True)
        test_counts = pd.Series(test_feat).value_counts(normalize=True)
        all_cats = np.union1d(train_counts.index, test_counts.index)
        train_probs = np.array([train_counts.get(cat, 0.0001) for cat in all_cats])
        test_probs = np.array([test_counts.get(cat, 0.0001) for cat in all_cats])
        mean_probs = (train_probs + test_probs) / 2
        js = 0.5 * entropy(train_probs, mean_probs) + 0.5 * entropy(test_probs, mean_probs)
        return js


def advanced_feature_selection(X_train, X_test, feature_names, y_train,
                               core_business_features, corr_threshold=0.8,
                               var_threshold=0.01, dist_threshold=0.15):
    train_df = pd.DataFrame(X_train, columns=feature_names)
    test_df = pd.DataFrame(X_test, columns=feature_names)

    # 计算分布差异
    dist_scores = {}
    for feat in feature_names:
        is_numeric = feat in new_numeric_features
        dist = calculate_distribution_distance(
            train_df[feat], test_df[feat],
            'numeric' if is_numeric else 'categorical'
        )
        dist_scores[feat] = dist

    # 低方差筛选
    var_selector = VarianceThreshold(threshold=var_threshold)
    X_var = var_selector.fit_transform(train_df)
    selected_vars = train_df.columns[var_selector.get_support()].tolist()
    train_df = train_df[selected_vars]
    test_df = test_df[selected_vars]
    print(f"低方差筛选后保留 {len(selected_vars)} 个特征")

    # 高相关性筛选
    corr_matrix = train_df.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = []
    for col in upper.columns:
        if col in to_drop:
            continue
        correlated_cols = [c for c in upper.index if upper.loc[c, col] > corr_threshold and c not in to_drop]
        if correlated_cols:
            all_candidates = [col] + correlated_cols
            dists = {c: dist_scores[c] for c in all_candidates}
            best_candidate = min(dists, key=dists.get)
            to_drop.extend([c for c in all_candidates if c != best_candidate])
    train_df = train_df.drop(to_drop, axis=1)
    test_df = test_df.drop(to_drop, axis=1)
    print(f"高相关性筛选后保留 {train_df.shape[1]} 个特征")

    # 特征重要性评估
    rf = RandomForestClassifier(n_estimators=100, random_state=SEED)
    rf.fit(train_df, y_train)
    rf_importance = pd.Series(rf.feature_importances_, index=train_df.columns, name='rf')

    gbt = GradientBoostingClassifier(n_estimators=100, random_state=SEED)
    gbt.fit(train_df, y_train)
    gbt_importance = pd.Series(gbt.feature_importances_, index=train_df.columns, name='gbt')

    xgb_model = xgb.XGBClassifier(n_estimators=100, random_state=SEED, use_label_encoder=False, eval_metric='logloss')
    xgb_model.fit(train_df, y_train)
    xgb_importance = pd.Series(xgb_model.feature_importances_, index=train_df.columns, name='xgb')

    lgb_model = lgb.LGBMClassifier(n_estimators=100, random_state=SEED)
    lgb_model.fit(train_df, y_train)
    lgb_importance = pd.Series(lgb_model.feature_importances_, index=train_df.columns, name='lgb')

    importance_df = pd.concat([rf_importance, gbt_importance, xgb_importance, lgb_importance], axis=1)
    importance_df['mean_importance'] = importance_df.mean(axis=1)
    importance_df = importance_df.sort_values('mean_importance', ascending=False)

    importance_df['dist_score'] = [dist_scores[feat] for feat in importance_df.index]
    print("\n特征重要性与分布差异（前20）:")
    print(importance_df[['mean_importance', 'dist_score']].head(20))

    # 最终特征筛选
    importance_threshold = importance_df['mean_importance'].median()
    print(f"动态重要性基础阈值: {importance_threshold:.4f}")

    selected_features = []
    for feat in importance_df.index:
        is_core = feat in core_business_features
        importance = importance_df.loc[feat, 'mean_importance']
        dist = importance_df.loc[feat, 'dist_score']

        if is_core:
            if importance > importance_threshold * 0.5:
                selected_features.append(feat)
        else:
            if importance > importance_threshold and dist < dist_threshold:
                selected_features.append(feat)

    train_df = train_df[selected_features]
    test_df = test_df[selected_features]
    print(f"综合筛选后保留 {len(selected_features)} 个特征")
    print(f"保留的核心业务特征: {[f for f in selected_features if f in core_business_features]}")

    return train_df.values, test_df.values, selected_features


core_business_features = [
    'loan_burden_ratio',
    'overdue_risk_index',
    'income_debt_ratio',
    'overdue_freq_3m',  # 新增核心时间序列特征
    'risk_income_ratio'  # 新增核心交互特征
]

X_train_filtered, X_test_filtered, filtered_feature_names = advanced_feature_selection(
    X_train_preprocessed_new,
    X_test_preprocessed_new,
    all_feature_names_new,
    y_train,
    core_business_features=core_business_features,
    corr_threshold=0.8,
    var_threshold=0.01,
    dist_threshold=0.15
)

print("最终筛选后特征数量:", len(filtered_feature_names))
print("最终筛选后特征列表:", filtered_feature_names)

# 5.类别不平衡处理
print("\n===== 类别不平衡处理 =====")
print("处理前类别分布:", np.bincount(y_train) / len(y_train))
count_0, count_1 = np.bincount(y_train)
imbalance_ratio = count_0 / count_1
print(f"类别不平衡比例 (0:1): {imbalance_ratio:.2f}:1")

# 分离少数类和多数类样本
X_minority = X_train_filtered[y_train == 1]
X_majority = X_train_filtered[y_train == 0]
y_minority = y_train[y_train == 1]
y_majority = y_train[y_train == 0]

# 1. 引入生成式 AI 增强少数类
print("\n1. 使用VAE生成少数类合成样本...")
# 训练VAE生成少数类样本
vae_generator = VAEFeatureGenerator(latent_dim=10, epochs=100, batch_size=16, random_state=SEED)
vae_generator.fit(X_minority)

# 计算需要生成的样本数量（目标：1:3的比例）
target_ratio = 3
n_samples_needed = min(count_0 // target_ratio - count_1, count_1 * 2)  # 最多生成2倍于原始少数类的样本
n_samples_needed = max(0, n_samples_needed)  # 确保非负

# 生成符合业务逻辑的少数类样本（高负债+低信用分等特征）
synthetic_samples = vae_generator.generate_samples(X_minority, n_samples_needed)
print(f"生成了 {n_samples_needed} 个少数类合成样本")

# 2. 结合业务规则的定向采样多数类
print("\n2. 基于业务规则的多数类分层下采样...")


def stratified_majority_sampling(X_majority, feature_names, core_features, sample_size):
    """
    基于核心业务特征对多数类进行分层下采样，保留高风险倾向样本
    """
    # 转换为DataFrame以便处理
    majority_df = pd.DataFrame(X_majority, columns=feature_names)

    # 对核心业务特征进行分箱，识别高风险倾向样本
    risk_bins = {}
    for feature in core_features:
        if feature in majority_df.columns:
            # 对贷款负担率等特征，高分段是高风险
            if feature in ['loan_burden_ratio', 'overdue_risk_index']:
                # 分为3箱：低、中、高风险
                majority_df[f'{feature}_bin'] = pd.qcut(
                    majority_df[feature], q=3, labels=['low', 'medium', 'high']
                )
                risk_bins[feature] = 'high'  # 高风险区间
            # 对信用相关特征，低分段是高风险
            elif feature in ['credit_score', 'income_debt_ratio']:
                majority_df[f'{feature}_bin'] = pd.qcut(
                    majority_df[feature], q=3, labels=['high', 'medium', 'low']
                )
                risk_bins[feature] = 'high'  # 高风险区间

    # 识别高风险倾向样本（满足任一核心特征的高风险条件）
    high_risk_mask = pd.Series([False] * len(majority_df), index=majority_df.index)
    for feature in core_features:
        if f'{feature}_bin' in majority_df.columns:
            high_risk_mask |= (majority_df[f'{feature}_bin'] == risk_bins[feature])

    high_risk_samples = majority_df[high_risk_mask]
    low_risk_samples = majority_df[~high_risk_mask]

    # 计算高风险样本应保留的比例（高于其在总体中的比例）
    high_risk_ratio = len(high_risk_samples) / len(majority_df)
    target_high_risk_ratio = min(high_risk_ratio + 0.2, 0.8)  # 提高20%，但不超过80%

    # 计算各层应保留的样本数
    n_high_risk = int(sample_size * target_high_risk_ratio)
    n_low_risk = sample_size - n_high_risk

    # 确保不超过实际样本数
    n_high_risk = min(n_high_risk, len(high_risk_samples))
    n_low_risk = min(n_low_risk, len(low_risk_samples))

    # 采样
    high_risk_sampled = high_risk_samples.sample(n_high_risk, random_state=SEED)
    low_risk_sampled = low_risk_samples.sample(n_low_risk, random_state=SEED)

    # 合并并返回
    sampled_majority = pd.concat([high_risk_sampled, low_risk_sampled])
    print(f"多数类采样：高风险倾向样本 {n_high_risk} 个，普通样本 {n_low_risk} 个")

    return sampled_majority.drop(columns=[col for col in sampled_majority.columns if '_bin' in col]).values


# 计算需要保留的多数类样本数量
n_majority_needed = len(synthetic_samples) + count_1 * target_ratio
n_majority_needed = min(n_majority_needed, count_0)  # 不超过原始多数类数量

# 对多数类进行分层下采样
X_majority_sampled = stratified_majority_sampling(
    X_majority,
    filtered_feature_names,
    core_business_features,
    n_majority_needed
)

# 3. 混合采样策略：合并原始少数类、合成少数类和采样后的多数类
print("\n3. 执行混合采样策略...")
# 合并原始少数类和合成样本
X_minority_combined = np.vstack([X_minority, synthetic_samples])
y_minority_combined = np.hstack([y_minority, np.ones(n_samples_needed)])

# 合并所有样本
X_combined = np.vstack([X_minority_combined, X_majority_sampled])
y_combined = np.hstack([y_minority_combined, np.zeros(len(X_majority_sampled))])

# 输出采样策略和处理后类别分布
print("\n===== 样本不平衡修正采样策略 =====")
print(f"1. 使用VAE生成少数类合成样本: {n_samples_needed}个")
print(f"3. 合并后总样本数: {len(X_combined)}个")

# 计算处理后的类别分布
new_count_1 = sum(y_combined)
new_count_0 = len(y_combined) - new_count_1
new_ratio = new_count_0 / new_count_1
print(f"\n处理后类别分布: {int(new_count_0)}:{int(new_count_1)} (比例 {new_ratio:.2f}:1)")

# 4. 分布一致性校验
print("\n4. 进行分布一致性检验...")


def check_distribution_consistency(original, sampled, feature_names, core_features, threshold=0.15):
    """检查采样前后的分布一致性"""
    original_df = pd.DataFrame(original, columns=feature_names)
    sampled_df = pd.DataFrame(sampled, columns=feature_names)

    # 计算核心特征的分布差异
    dist_results = {}
    for feature in core_features:
        if feature in original_df.columns:
            # 假设都是数值型特征
            ks_stat, p_value = ks_2samp(original_df[feature], sampled_df[feature])
            dist_results[feature] = {
                'ks_statistic': ks_stat,
                'p_value': p_value,
                'consistent': ks_stat < threshold
            }

    # 打印结果
    print("\n核心特征分布一致性检验结果:")
    for feature, result in dist_results.items():
        status = "一致" if result['consistent'] else "不一致"
        print(f"{feature}: KS统计量 = {result['ks_statistic']:.4f}, p值 = {result['p_value']:.4f} ({status})")

    # 可视化核心特征分布
    plt.figure(figsize=(15, 10))
    n_features = len(core_features)
    for i, feature in enumerate([f for f in core_features if f in original_df.columns]):
        plt.subplot((n_features + 1) // 2, 2, i + 1)
        sns.kdeplot(original_df[feature], label='原始数据', fill=True)
        sns.kdeplot(sampled_df[feature], label='采样后数据', fill=True)
        plt.title(f'{feature} 分布对比')
        plt.legend()
    plt.tight_layout()
    plt.show()

    # 检查是否所有核心特征都通过一致性检验
    all_consistent = all(result['consistent'] for result in dist_results.values())
    if not all_consistent:
        print("\n警告: 部分核心特征分布差异较大，可能需要调整采样策略")

    return all_consistent


# 检查与原始训练集的分布一致性
check_distribution_consistency(
    X_train_filtered,
    X_combined,
    filtered_feature_names,
    core_business_features
)

# 检查与测试集的分布一致性
check_distribution_consistency(
    X_test_filtered,
    X_combined,
    filtered_feature_names,
    core_business_features
)

# 6.模型选择与训练
print("\n===== 模型选择与训练 =====")
base_models = {
    'Logistic Regression': LogisticRegression(
        class_weight='balanced',
        max_iter=1000,
        C=0.1,
        random_state=SEED
    ),
    'Decision Tree': DecisionTreeClassifier(
        class_weight='balanced',
        max_depth=8,
        min_samples_leaf=5,
        random_state=SEED
    ),
    'Random Forest': RandomForestClassifier(
        class_weight='balanced',
        n_estimators=100,
        max_depth=15,
        min_samples_leaf=5,
        random_state=SEED
    ),
    'Gradient Boosting': GradientBoostingClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        random_state=SEED
    )
}


def evaluate_model_cv(model, X, y, model_name, cv=5):
    """使用标准交叉验证评估模型"""
    cv_strategy = StratifiedKFold(n_splits=cv, shuffle=True, random_state=SEED)
    scores = cross_val_score(
        model, X, y,
        cv=cv_strategy,
        scoring='average_precision'
    )
    mean_score = np.mean(scores)
    print(f"{model_name} 交叉验证PR-AUC: {mean_score:.4f} (±{np.std(scores):.4f})")
    return mean_score


cv_results = {}
for name, model in base_models.items():
    cv_results[name] = evaluate_model_cv(model, X_combined, y_combined, name)

sorted_models = sorted(cv_results.items(), key=lambda x: x[1], reverse=True)
top_models = [name for name, _ in sorted_models[:3]]
print(f"\n选择表现较好的模型进行优化: {top_models}")

# 7.模型优化（调参）
print("\n===== 模型优化（调参） =====")
tuned_models = {}

if 'Logistic Regression' in top_models:
    print("\n逻辑回归调参中...")
    lr = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=SEED)
    param_grid_lr = {
        'C': [0.01, 0.1, 1],
        'penalty': ['l1', 'l2'],
        'solver': ['liblinear']
    }
    grid_search_lr = GridSearchCV(estimator=lr, param_grid=param_grid_lr,
                                  cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                                  scoring='average_precision',
                                  n_jobs=-1, verbose=1)
    grid_search_lr.fit(X_combined, y_combined)
    print("逻辑回归最佳参数:", grid_search_lr.best_params_)
    tuned_models['Logistic Regression (Tuned)'] = grid_search_lr.best_estimator_

if 'Decision Tree' in top_models:
    print("\n决策树调参中...")
    dt = DecisionTreeClassifier(class_weight='balanced', random_state=SEED)
    param_grid_dt = {
        'max_depth': [5, 8, 10],
        'min_samples_split': [10, 20, 30],
        'min_samples_leaf': [5, 10],
        'max_features': ['sqrt']
    }
    grid_search_dt = GridSearchCV(estimator=dt, param_grid=param_grid_dt,
                                  cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                                  scoring='average_precision',
                                  n_jobs=-1, verbose=1)
    grid_search_dt.fit(X_combined, y_combined)
    print("决策树最佳参数:", grid_search_dt.best_params_)
    tuned_models['Decision Tree (Tuned)'] = grid_search_dt.best_estimator_

if 'Random Forest' in top_models:
    print("\n随机森林调参中...")
    rf = RandomForestClassifier(class_weight='balanced', random_state=SEED)
    param_grid_rf = {
        'n_estimators': [50, 100],
        'max_depth': [10, 15, 20],
        'min_samples_split': [10, 20],
        'min_samples_leaf': [5, 10]
    }
    grid_search_rf = GridSearchCV(estimator=rf, param_grid=param_grid_rf,
                                  cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                                  scoring='average_precision',
                                  n_jobs=-1, verbose=1)
    grid_search_rf.fit(X_combined, y_combined)
    print("随机森林最佳参数:", grid_search_rf.best_params_)
    tuned_models['Random Forest (Tuned)'] = grid_search_rf.best_estimator_

if 'Gradient Boosting' in top_models:
    print("\n梯度提升树调参中...")
    gbt = GradientBoostingClassifier(random_state=SEED)
    param_grid_gbt = {
        'n_estimators': [50, 100],
        'learning_rate': [0.05, 0.1],
        'max_depth': [3, 5],
        'min_samples_split': [10, 20]
    }
    grid_search_gbt = GridSearchCV(estimator=gbt, param_grid=param_grid_gbt,
                                   cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                                   scoring='average_precision',
                                   n_jobs=-1, verbose=1)
    grid_search_gbt.fit(X_combined, y_combined)
    print("梯度提升树最佳参数:", grid_search_gbt.best_params_)
    tuned_models['Gradient Boosting (Tuned)'] = grid_search_gbt.best_estimator_

if len(tuned_models) >= 2:
    voting_clf = VotingClassifier(
        estimators=[(name.split()[0].lower(), model) for name, model in tuned_models.items()],
        voting='soft'
    )
    voting_clf.fit(X_combined, y_combined)
    tuned_models['Voting Classifier'] = voting_clf

# 8.选择最佳模型
cv_tuned_results = {}
for name, model in tuned_models.items():
    cv_score = evaluate_model_cv(model, X_combined, y_combined, name)
    cv_tuned_results[name] = cv_score

best_model_name = max(cv_tuned_results, key=lambda x: cv_tuned_results[x])
best_model = tuned_models[best_model_name]
print(f"\n最佳模型: {best_model_name}")
print(f"交叉验证PR-AUC: {cv_tuned_results[best_model_name]:.4f}")

# 9.预测并输出结果
best_model.fit(X_combined, y_combined)
y_test_pred = best_model.predict(X_test_filtered)

result_df = pd.DataFrame({
    "id": test_df.get('id', test_df.index),
    "target": y_test_pred
})

result_df.to_csv(r'C:\Users\Lenovo\Desktop\测试集预测结果10.29（样本不平衡）.csv', index=False)
print("\n测试集预测结果已保存到 '测试集预测结果10.29.csv'")
print("预测结果分布:", pd.Series(y_test_pred).value_counts())