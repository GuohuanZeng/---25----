import pandas as pd
import numpy as np
import random
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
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


# 3.特征工程（增强业务特征，优化生成逻辑）
class VAEFeatureGenerator:
    """变分自编码器用于生成潜在特征（优化稳定性）"""

    def __init__(self, latent_dim=5, epochs=100, batch_size=64, random_state=SEED):
        self.latent_dim = latent_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.encoder = None
        self.decoder = None
        self.model = None
        self.scaler = MinMaxScaler()  # VAE对数据范围敏感，使用0-1缩放
        self.random_state = random_state
        tf.random.set_seed(random_state)

    def sampling(self, args):
        z_mean, z_log_var = args
        epsilon = K.random_normal(shape=K.shape(z_mean), seed=self.random_state)
        return z_mean + K.exp(0.5 * z_log_var) * epsilon

    class KLLossLayer(Layer):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)

        def call(self, inputs):
            z_mean, z_log_var = inputs
            kl_loss = -0.5 * K.sum(1 + z_log_var - K.square(z_mean) - K.exp(z_log_var), axis=-1)
            self.add_loss(K.mean(kl_loss))
            return z_mean

    class ReconstructionLossLayer(Layer):
        def __init__(self, input_dim, **kwargs):
            self.input_dim = input_dim
            super().__init__(**kwargs)

        def call(self, inputs):
            input_layer, output = inputs
            reconstruction_loss = mse(input_layer, output)
            reconstruction_loss *= self.input_dim
            self.add_loss(K.mean(reconstruction_loss))
            return output

    def build_model(self, input_dim):
        # 编码器
        input_layer = Input(shape=(input_dim,), name='encoder_input')
        x = Dense(128, activation='relu',
                  kernel_initializer=tf.keras.initializers.GlorotUniform(seed=self.random_state))(input_layer)
        x = Dense(64, activation='relu',
                  kernel_initializer=tf.keras.initializers.GlorotUniform(seed=self.random_state))(x)
        z_mean = Dense(self.latent_dim, name='z_mean',
                       kernel_initializer=tf.keras.initializers.GlorotUniform(seed=self.random_state))(x)
        z_log_var = Dense(self.latent_dim, name='z_log_var',
                          kernel_initializer=tf.keras.initializers.GlorotUniform(seed=self.random_state))(x)
        z_mean_with_loss = self.KLLossLayer()([z_mean, z_log_var])
        z = Lambda(self.sampling, output_shape=(self.latent_dim,), name='z')([z_mean, z_log_var])
        self.encoder = Model(input_layer, [z_mean, z_log_var, z], name='encoder')

        # 解码器
        latent_input = Input(shape=(self.latent_dim,), name='z_sampling')
        x = Dense(64, activation='relu',
                  kernel_initializer=tf.keras.initializers.GlorotUniform(seed=self.random_state))(latent_input)
        x = Dense(128, activation='relu',
                  kernel_initializer=tf.keras.initializers.GlorotUniform(seed=self.random_state))(x)
        output_layer = Dense(input_dim, activation='sigmoid',
                             kernel_initializer=tf.keras.initializers.GlorotUniform(seed=self.random_state))(x)
        self.decoder = Model(latent_input, output_layer, name='decoder')

        # 完整VAE模型
        z = self.encoder(input_layer)[2]
        reconstruction_output = self.decoder(z)
        final_output = self.ReconstructionLossLayer(input_dim)([input_layer, reconstruction_output])
        self.model = Model(input_layer, final_output, name='vae')
        self.model.compile(optimizer='adam')

    def fit(self, X):
        X_scaled = self.scaler.fit_transform(X)
        self.build_model(X_scaled.shape[1])
        # 早停防止过拟合
        early_stop = tf.keras.callbacks.EarlyStopping(monitor='loss', patience=10, restore_best_weights=True)
        self.model.fit(X_scaled, epochs=self.epochs, batch_size=self.batch_size, verbose=0, shuffle=True,
                       callbacks=[early_stop])
        return self

    def transform(self, X):
        X_scaled = self.scaler.transform(X)
        z_mean, _, _ = self.encoder.predict(X_scaled, verbose=0)
        return z_mean

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)


def create_time_series_features(df):
    """生成时间序列特征（新增信贷时序指标）"""
    df_new = df.copy()
    new_features = []
    time_cols = [col for col in df.columns if 'date' in col.lower() or 'time' in col.lower()]

    # 逾期频率与趋势特征
    if 'recent_overdue_dates' in df.columns:
        df_new['overdue_freq_3m'] = df_new['recent_overdue_dates'].apply(
            lambda x: sum(1 for d in x if pd.Timestamp(d) >= pd.Timestamp.now() - pd.DateOffset(months=3))
            if isinstance(x, list) else 0
        )
        new_features.append('overdue_freq_3m')

        def calculate_trend(dates):
            if not isinstance(dates, list) or len(dates) < 2:
                return 0
            sorted_dates = sorted(pd.to_datetime(dates))
            months = [(d.year - sorted_dates[0].year) * 12 + (d.month - sorted_dates[0].month)
                      for d in sorted_dates]
            return np.polyfit(months, [1] * len(months), 1)[0]

        df_new['overdue_trend'] = df_new['recent_overdue_dates'].apply(calculate_trend)
        new_features.append('overdue_trend')

    # 账户活跃度特征
    if 'account_open_date' in df.columns:
        df_new['account_age_months'] = (pd.Timestamp.now() - pd.to_datetime(df_new['account_open_date'])).dt.days // 30
        new_features.append('account_age_months')

        if 'transaction_counts_6m' in df.columns:
            df_new['activity_change_rate'] = df_new['transaction_counts_6m'] / (df_new['account_age_months'] + 1)
            new_features.append('activity_change_rate')

    # 贷款申请密度（新增）
    if 'current_application_date' in df.columns and 'account_open_date' in df.columns:
        df_new['application_density'] = (
                pd.to_datetime(df_new['current_application_date']) - pd.to_datetime(df_new['account_open_date'])
        ).dt.days.apply(lambda x: 1 / x if x > 0 else 0)
        new_features.append('application_density')

    return df_new, new_features


def create_interaction_features(df):
    """生成交互特征（强化信贷业务交互）"""
    df_new = df.copy()
    new_features = []

    # 贷款类型与金额的交互
    if 'loan_type' in df.columns and 'amount' in df.columns:
        top_loan_types = df['loan_type'].value_counts().head(3).index
        for loan_type in top_loan_types:
            feat_name = f'is_{loan_type}_high_amount'
            df_new[feat_name] = ((df_new['loan_type'] == loan_type) &
                                 (df_new['amount'] > df_new['amount'].median())).astype(int)
            new_features.append(feat_name)

    # 收入-信用分-逾期交互（优化）
    if 'income' in df.columns and 'credit_score' in df.columns and 'overdue_times' in df.columns:
        df_new['risk_income_ratio'] = (df_new['overdue_times'] + 1) / (
                (df_new['income'] + 1) / (df_new['credit_score'] + 1)
        )
        new_features.append('risk_income_ratio')

    # 信用利用率与逾期交互（新增）
    if 'credict_used_amount' in df.columns and 'credict_limit' in df.columns and 'overdue_times' in df.columns:
        df_new['credit_util_overdue'] = (df_new['credict_used_amount'] / (df_new['credict_limit'] + 1)) * (
                    df_new['overdue_times'] + 1)
        new_features.append('credit_util_overdue')

    # 贷款期限与收入交互（优化）
    if 'income' in df.columns and 'loan_term' in df.columns:
        df_new['monthly_repayment_burden'] = df_new['amount'] / (df_new['loan_term'] * (df_new['income'] + 1))
        new_features.append('monthly_repayment_burden')

    return df_new, new_features


def create_blackbox_features(df, numeric_cols):
    """生成黑箱特征（控制特征维度）"""
    df_new = df.copy()
    new_features = []
    num_df = df[numeric_cols].copy()

    # 多项式交互特征（限制 degree=2，减少冗余）
    poly = PolynomialFeatures(degree=2, include_bias=False, interaction_only=True)
    poly_features = poly.fit_transform(num_df.fillna(num_df.median()))
    poly_feature_names = poly.get_feature_names_out(num_df.columns)
    poly_feature_names = [name.replace(' ', '_x_').replace('^', '_pow_') for name in poly_feature_names]
    poly_df = pd.DataFrame(poly_features, columns=poly_feature_names, index=df.index)
    new_features.extend(poly_feature_names)

    # 聚类特征（优化聚类数）
    kmeans = KMeans(n_clusters=4, random_state=SEED)
    df_new['cluster_label'] = kmeans.fit_predict(num_df.fillna(num_df.median()))
    new_features.append('cluster_label')

    # 业务分箱统计（新增信贷核心字段）
    for col in ['income', 'credit_score', 'credict_used_amount'] if all(
            c in numeric_cols for c in ['income', 'credit_score', 'credict_used_amount']) else []:
        bin_feat = f'{col}_bin'
        df_new[bin_feat] = pd.qcut(df_new[col], 5, labels=False, duplicates='drop', random_state=SEED)
        new_features.append(bin_feat)
        for target_col in ['amount', 'overdue_times'] if all(
                c in df.columns for c in ['amount', 'overdue_times']) else []:
            stat_feat = f'{col}_bin_{target_col}_mean'
            df_new[stat_feat] = df_new.groupby(bin_feat)[target_col].transform('mean')
            new_features.append(stat_feat)

    df_new = pd.concat([df_new, poly_df], axis=1)
    return df_new, new_features


def create_business_features(df):
    """扩展业务特征工程（新增信贷核心指标）"""
    df_new = df.copy()
    new_features = []

    # 原有业务特征
    if 'amount' in df.columns and 'income' in df.columns:
        df_new['loan_burden_ratio'] = df_new['amount'] / (df_new['income'] + 1)
        new_features.append('loan_burden_ratio')

    if 'overdue_times' in df.columns and 'loan_history' in df.columns:
        df_new['overdue_risk_index'] = df_new['overdue_times'] / (df_new['loan_history'] + 1)
        new_features.append('overdue_risk_index')

    # 新增信贷核心特征
    if 'total_balance' in df.columns and 'income' in df.columns:
        df_new['debt_income_ratio'] = df_new['total_balance'] / (df_new['income'] + 1)  # 债务收入比
        new_features.append('debt_income_ratio')

    if 'credict_used_amount' in df.columns and 'credict_limit' in df.columns:
        df_new['credit_utilization'] = df_new['credict_used_amount'] / (df_new['credict_limit'] + 1)  # 信用利用率
        new_features.append('credit_utilization')

    if 'inquire_times' in df.columns and 'recent_account_months' in df.columns:
        df_new['inquire_intensity'] = df_new['inquire_times'] / (df_new['recent_account_months'] + 1)  # 查询强度
        new_features.append('inquire_intensity')

    # 时间序列特征
    df_new, time_feats = create_time_series_features(df_new)
    new_features.extend(time_feats)

    # 交互特征
    df_new, interaction_feats = create_interaction_features(df_new)
    new_features.extend(interaction_feats)

    return df_new, new_features


def enhance_features_with_vae(X_train, X_test, numeric_cols, latent_dim=5):
    """结合VAE生成新特征（优化去重逻辑）"""
    X_train_blackbox, blackbox_feats = create_blackbox_features(X_train, numeric_cols)
    X_test_blackbox, _ = create_blackbox_features(X_test, numeric_cols)

    # 更新数值列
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
    vae = VAEFeatureGenerator(latent_dim=latent_dim, epochs=100, batch_size=64, random_state=SEED)
    train_vae_features = vae.fit_transform(train_num_imputed)
    test_vae_features = vae.transform(test_num_imputed)

    # 合并特征（强制去重）
    vae_feature_names = [f'vae_feature_{i + 1}' for i in range(latent_dim)]
    train_vae_df = pd.DataFrame(train_vae_features, columns=vae_feature_names, index=X_train.index)
    test_vae_df = pd.DataFrame(test_vae_features, columns=vae_feature_names, index=X_test.index)

    X_train_enhanced = pd.concat([X_train_blackbox, train_vae_df], axis=1)
    X_test_enhanced = pd.concat([X_test_blackbox, test_vae_df], axis=1)

    # 彻底去重（保留首次出现列）
    X_train_enhanced = X_train_enhanced.loc[:, ~X_train_enhanced.columns.duplicated()]
    X_test_enhanced = X_test_enhanced.loc[:, ~X_test_enhanced.columns.duplicated()]

    all_new_features = list(dict.fromkeys(blackbox_feats + vae_feature_names))
    updated_numeric_unique = list(dict.fromkeys(updated_numeric + vae_feature_names))
    return X_train_enhanced, X_test_enhanced, all_new_features, updated_numeric_unique


# 执行特征增强
X_train_business, business_feats = create_business_features(X_train_clean)
X_test_business, _ = create_business_features(X_test_clean)

# 更新特征列表
updated_numeric_features = X_train_business.select_dtypes(include=['int64', 'float64']).columns.tolist()
updated_numeric_features = [col for col in updated_numeric_features if col not in id_cols]
updated_categorical_features = X_train_business.select_dtypes(include=['object', 'category']).columns.tolist()
updated_categorical_features = [col for col in updated_categorical_features if col not in id_cols]
print("业务特征工程后数值型特征:", updated_numeric_features)
print("业务特征工程后类别型特征:", updated_categorical_features)
print("新增业务特征:", business_feats)

# 增强特征
X_train_enhanced, X_test_enhanced, new_feats, enhanced_numeric_features = enhance_features_with_vae(
    X_train_business, X_test_business, updated_numeric_features, latent_dim=5
)

# 最终特征分类
new_numeric_features = list(dict.fromkeys(enhanced_numeric_features))
new_categorical_features = X_train_enhanced.select_dtypes(include=['object', 'category']).columns.tolist()
new_categorical_features = [col for col in new_categorical_features if col not in id_cols]
print("增强后的数值型特征（含VAE和黑箱特征）:", new_numeric_features)
print("增强后的类别型特征:", new_categorical_features)
print("新增增强特征总数:", len(new_feats))

# 预处理管道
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

X_train_preprocessed_new = preprocessor_new.fit_transform(X_train_enhanced)
X_test_preprocessed_new = preprocessor_new.transform(X_test_enhanced)

# 生成完整特征名列表
new_cat_feature_names = list(
    preprocessor_new.named_transformers_['cat']['onehot'].get_feature_names_out(new_categorical_features))
all_feature_names_new = new_numeric_features + new_cat_feature_names
print("特征增强后总特征数量:", len(all_feature_names_new))


# 4.优化版特征筛选（结合业务优先级）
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
                               core_business_features, business_weights,
                               corr_threshold=0.85, var_threshold=0.01, dist_threshold=0.2):
    """
    优化特征筛选：
    1. 引入业务特征权重
    2. 动态调整分布阈值
    3. 保留高价值核心特征
    """
    train_df = pd.DataFrame(X_train, columns=feature_names)
    test_df = pd.DataFrame(X_test, columns=feature_names)

    # 1. 低方差筛选
    var_selector = VarianceThreshold(threshold=var_threshold)
    X_var = var_selector.fit_transform(train_df)
    selected_vars = train_df.columns[var_selector.get_support()].tolist()
    train_df = train_df[selected_vars]
    test_df = test_df[selected_vars]
    print(f"低方差筛选后保留 {len(selected_vars)} 个特征")

    # 2. 高相关性筛选（优先保留核心业务特征）
    corr_matrix = train_df.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = []
    for col in upper.columns:
        if col in to_drop:
            continue
        correlated_cols = [c for c in upper.index if upper.loc[c, col] > corr_threshold and c not in to_drop]
        if correlated_cols:
            all_candidates = [col] + correlated_cols
            # 核心业务特征优先保留
            core_candidates = [c for c in all_candidates if c in core_business_features]
            if core_candidates:
                to_drop.extend([c for c in all_candidates if c != core_candidates[0]])
            else:
                # 非核心特征按分布差异筛选
                dists = {c: calculate_distribution_distance(train_df[c], test_df[c],
                                                            'numeric' if c in new_numeric_features else 'categorical')
                         for c in all_candidates}
                best_candidate = min(dists, key=dists.get)
                to_drop.extend([c for c in all_candidates if c != best_candidate])
    train_df = train_df.drop(to_drop, axis=1)
    test_df = test_df.drop(to_drop, axis=1)
    print(f"高相关性筛选后保留 {train_df.shape[1]} 个特征")

    # 3. 特征重要性评估（加入业务权重）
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
    # 加入业务权重
    importance_df['business_weight'] = importance_df.index.map(lambda x: business_weights.get(x, 1.0))
    importance_df['weighted_importance'] = importance_df['mean_importance'] * importance_df['business_weight']
    importance_df = importance_df.sort_values('weighted_importance', ascending=False)

    # 计算分布差异
    importance_df['dist_score'] = [calculate_distribution_distance(
        train_df[feat], test_df[feat], 'numeric' if feat in new_numeric_features else 'categorical'
    ) for feat in importance_df.index]
    print("\n特征重要性与分布差异（前20）:")
    print(importance_df[['weighted_importance', 'dist_score']].head(20))

    # 4. 最终筛选（动态阈值）
    importance_threshold = importance_df['weighted_importance'].median()
    print(f"动态重要性基础阈值: {importance_threshold:.4f}")
    selected_features = []
    for feat in importance_df.index:
        is_core = feat in core_business_features
        weighted_importance = importance_df.loc[feat, 'weighted_importance']
        dist = importance_df.loc[feat, 'dist_score']

        # 核心业务特征宽松阈值
        if is_core:
            if weighted_importance > importance_threshold * 0.4 and dist < dist_threshold * 1.2:
                selected_features.append(feat)
        # 非核心特征严格阈值
        else:
            if weighted_importance > importance_threshold and dist < dist_threshold:
                selected_features.append(feat)

    train_df = train_df[selected_features]
    test_df = test_df[selected_features]
    print(f"综合筛选后保留 {len(selected_features)} 个特征")
    print(f"保留的核心业务特征: {[f for f in selected_features if f in core_business_features]}")
    return train_df.values, test_df.values, selected_features


# 核心业务特征及权重（基于信贷业务优先级）
core_business_features = [
    'loan_burden_ratio',  # 贷款负担比
    'overdue_risk_index',  # 逾期风险指数
    'debt_income_ratio',  # 债务收入比
    'credit_utilization',  # 信用利用率
    'overdue_freq_3m',  # 近3个月逾期频率
    'risk_income_ratio',  # 风险收入比
    'monthly_repayment_burden'  # 月还款负担
]
# 业务特征权重（核心特征权重提升）
business_weights = {
    'loan_burden_ratio': 1.5,
    'overdue_risk_index': 1.5,
    'debt_income_ratio': 1.4,
    'credit_utilization': 1.4,
    'overdue_freq_3m': 1.3,
    'risk_income_ratio': 1.3,
    'monthly_repayment_burden': 1.2
}

# 执行特征筛选
X_train_filtered, X_test_filtered, filtered_feature_names = advanced_feature_selection(
    X_train_preprocessed_new,
    X_test_preprocessed_new,
    all_feature_names_new,
    y_train,
    core_business_features=core_business_features,
    business_weights=business_weights,
    corr_threshold=0.85,
    var_threshold=0.01,
    dist_threshold=0.2
)
print("最终筛选后特征数量:", len(filtered_feature_names))
print("最终筛选后特征列表:", filtered_feature_names)

# 5.类别不平衡处理
print("\n处理前类别分布:", np.bincount(y_train) / len(y_train))
count_0, count_1 = np.bincount(y_train)
imbalance_ratio = count_0 / count_1
print(f"类别不平衡比例 (0:1): {imbalance_ratio:.2f}:1")


def get_sampling_strategy(y, max_ratio=5):
    count_0, count_1 = np.bincount(y)
    new_majority = min(count_0, count_1 * max_ratio)
    return {0: new_majority, 1: count_1}


sampling_strategy = get_sampling_strategy(y_train, max_ratio=5)
print(f"修正后的采样策略: {sampling_strategy}")
resampling = RandomUnderSampler(sampling_strategy=sampling_strategy, random_state=SEED)
X_train_full_resampled, y_train_full_resampled = resampling.fit_resample(X_train_filtered, y_train)
new_count_0, new_count_1 = np.bincount(y_train_full_resampled)
new_ratio = new_count_0 / new_count_1
print(f"处理后类别分布: {new_count_0}:{new_count_1} (比例 {new_ratio:.2f}:1)")

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
sns.countplot(x=y_train)
plt.title('原始类别分布')
plt.subplot(1, 2, 2)
sns.countplot(x=y_train_full_resampled)
plt.title('重采样后类别分布')
plt.tight_layout()
plt.show()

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


def evaluate_model_cv(model, X, y, model_name):
    cv_scores = cross_val_score(model, X, y, cv=5, scoring='average_precision')
    print(f"{model_name} 交叉验证PR-AUC: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
    return cv_scores.mean()


cv_results = {}
for name, model in base_models.items():
    cv_results[name] = evaluate_model_cv(model, X_train_full_resampled, y_train_full_resampled, name)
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
                                  cv=5, scoring='average_precision',
                                  n_jobs=-1, verbose=1)
    grid_search_lr.fit(X_train_full_resampled, y_train_full_resampled)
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
                                  cv=5, scoring='average_precision',
                                  n_jobs=-1, verbose=1)
    grid_search_dt.fit(X_train_full_resampled, y_train_full_resampled)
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
                                  cv=5, scoring='average_precision',
                                  n_jobs=-1, verbose=1)
    grid_search_rf.fit(X_train_full_resampled, y_train_full_resampled)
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
                                   cv=5, scoring='average_precision',
                                   n_jobs=-1, verbose=1)
    grid_search_gbt.fit(X_train_full_resampled, y_train_full_resampled)
    print("梯度提升树最佳参数:", grid_search_gbt.best_params_)
    tuned_models['Gradient Boosting (Tuned)'] = grid_search_gbt.best_estimator_

if len(tuned_models) >= 2:
    voting_clf = VotingClassifier(
        estimators=[(name.split()[0].lower(), model) for name, model in tuned_models.items()],
        voting='soft'
    )
    voting_clf.fit(X_train_full_resampled, y_train_full_resampled)
    tuned_models['Voting Classifier'] = voting_clf

# 8.选择最佳模型
cv_tuned_results = {}
for name, model in tuned_models.items():
    cv_score = cross_val_score(model, X_train_full_resampled, y_train_full_resampled, cv=5,
                               scoring='average_precision').mean()
    cv_tuned_results[name] = cv_score
best_model_name = max(cv_tuned_results, key=lambda x: cv_tuned_results[x])
best_model = tuned_models[best_model_name]
print(f"\n最佳模型: {best_model_name}")
print(f"交叉验证PR-AUC: {cv_tuned_results[best_model_name]:.4f}")

# 9.预测并输出结果
best_model.fit(X_train_full_resampled, y_train_full_resampled)
y_test_pred = best_model.predict(X_test_filtered)
result_df = pd.DataFrame({
    "id": test_df.get('id', test_df.index),
    "target": y_test_pred
})
result_df.to_csv(r'C:\Users\Lenovo\Desktop\测试集预测结果10.31.csv', index=False)
print("\n测试集预测结果已保存到 '测试集预测结果10.31.csv'")
print("预测结果分布:", pd.Series(y_test_pred).value_counts())