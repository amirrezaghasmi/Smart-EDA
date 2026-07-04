import pandas as pd 
import numpy as np 
import seaborn as sns 
import matplotlib.pyplot as plt 
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.feature_selection import mutual_info_regression, mutual_info_classif
from statsmodels.stats.outliers_influence import variance_inflation_factor
import dateparser

# ==========================================
# 1. CORRELATION & COLLINEARITY (همبستگی و هم‌خطی)
# ==========================================

def plot_correlation_heatmap(df):
    """رسم ماتریس همبستگی برای ویژگی‌های عددی"""
    df_numeric = df.select_dtypes(include='number')
    corr = df_numeric.corr()
    
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, cmap='coolwarm', vmin=-1, vmax=1, ax=ax, fmt=".2f")
    plt.title('Correlation Heatmap')
    plt.show()
    return ax

def get_high_corr_dict(df, threshold=0.8):
    """یافتن جفت ویژگی‌هایی که همبستگی خطی بالایی دارند"""
    corr_matrix = df.select_dtypes(include='number').corr().abs()
    upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    
    corr_dict = {}
    for col in upper_tri.columns:
        high_corr = upper_tri.index[upper_tri[col] > threshold].tolist()
        if high_corr:
            corr_dict[col] = high_corr
    return corr_dict

def calculate_vif(df):
    """
    محاسبه فاکتور تورم واریانس (VIF) برای یافتن هم‌خطی چندگانه.
    مقادیر بالای 5 یا 10 نشان‌دهنده افزونگی داده‌ها هستند.
    """
    # حذف مقادیر گمشده برای محاسبه دقیق VIF
    df_numeric = df.select_dtypes(include='number').dropna()
    if df_numeric.empty:
        return pd.DataFrame()
        
    vif_data = pd.DataFrame()
    vif_data["Feature"] = df_numeric.columns
    vif_data["VIF_Score"] = [variance_inflation_factor(df_numeric.values, i) 
                             for i in range(len(df_numeric.columns))]
    return vif_data.sort_values(by="VIF_Score", ascending=False).reset_index(drop=True)

# ==========================================
# 2. OUTLIER DETECTION (تشخیص داده‌های پرت)
# ==========================================

def iqr_outliers(df, column):
    """شناسایی داده‌های پرت تک‌بعدی با روش IQR"""
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - (1.5 * IQR)
    upper_bound = Q3 + (1.5 * IQR)
    
    outlier = df[(df[column] < lower_bound) | (df[column] > upper_bound)]
    return outlier.reset_index(drop=True)

def detect_outliers_zscore(df, column_name=None, threshold=3):
    """
    شناسایی داده‌های پرت با روش Z-Score
    - اگر نام ستون (column_name) مشخص شود، فقط روی همان ستون بررسی می‌شود.
    - اگر نام ستون مشخص نشود، روی تمام ستون‌های عددی بررسی می‌شود.
    """
    # 1. مشخص کردن اینکه روی چه ستون‌هایی باید کار کنیم
    if column_name:
        if column_name not in df.columns:
            raise ValueError(f"ستون '{column_name}' در دیتافریم وجود ندارد!")
        df_target = df[[column_name]] # بررسی فقط یک ستون
    else:
        df_target = df.select_dtypes(include='number') # بررسی کل ستون‌های عددی
        
    # 2. مدیریت داده‌های از دست رفته (Missing Values) با میانه
    df_imputed = df_target.fillna(df_target.median())
    
    # 3. محاسبه Z-Score برای مقادیر
    zscores = np.abs(stats.zscore(df_imputed))
    
    # 4. پیدا کردن سطرهایی که در آن‌ها (حداقل در یک ستون) مقدار Z-score از آستانه بیشتر است
    # any(axis=1) یعنی اگر در هر کدام از ستون‌های یک سطر، داده‌ای بزرگتر از 3 بود، آن سطر را علامت بزن
    outliers_mask = (zscores > threshold).any(axis=1)
    
    # 5. برگرداندن سطرهای پرت از دیتافریم *اصلی* (برای اینکه ستون‌های متنی و تاریخ هم حفظ شوند)
    return df[outliers_mask].reset_index(drop=True)

def detect_multivariate_outliers(df, contamination=0.05):
    """
    شناسایی داده‌های پرت چندمتغیره با استفاده از Isolation Forest.
    این تابع الگوهای غیرعادی در ترکیب چندین ستون را پیدا می‌کند.
    """
    df_numeric = df.select_dtypes(include='number').dropna()
    if df_numeric.empty:
        return pd.DataFrame()
        
    iso_forest = IsolationForest(contamination=contamination, random_state=42)
    outlier_labels = iso_forest.fit_predict(df_numeric)
    
    # برچسب -1 یعنی داده پرت
    outlier_indices = df_numeric[outlier_labels == -1].index
    return df.loc[outlier_indices].reset_index(drop=True)

# ==========================================
# 3. MISSING VALUE ANALYSIS (تحلیل داده‌های گمشده)
# ==========================================

def ploting_on_heatmap_null(df):
    """نمایش گرافیکی توزیع مقادیر گمشده"""
    print("Missing Values per column:\n", df.isna().sum()[df.isna().sum() > 0])
    
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(df.isnull(), yticklabels=False, cbar=False, cmap='viridis', ax=ax)
    plt.title('Missing Value Distribution')
    plt.show()
    return ax

def clean_hidden_missing_values(df, blacklist=None):
    """جایگزینی مقادیر گمشده پنهان (مثل ? یا خط تیره) با NaN استاندارد"""
    if blacklist is None:
        blacklist = ['?', '-', '--', 'NA', 'N/A', 'n/a', 'na', '', ' ', 'null', 'Null', 'NULL']
        
    return df.replace(blacklist, np.nan)

def categorize_missingness(df, threshold=80):
    """دسته‌بندی ستون‌ها بر اساس درصد داده‌های گمشده"""
    missing_percentages = 100 * df.isnull().sum() / len(df)

    return {
        "no_missing": missing_percentages[missing_percentages == 0].index.tolist(),
        "low_missing": missing_percentages[(missing_percentages > 0) & (missing_percentages <= threshold)].index.tolist(),
        "high_missing": missing_percentages[missing_percentages > threshold].index.tolist()
    }

# ==========================================
# 4. FEATURE IMPORTANCE (اهمیت ویژگی‌ها)
# ==========================================

def get_feature_importances_rf(df, target):
    """محاسبه اهمیت ویژگی‌های عددی با استفاده از Random Forest"""
    df_cleaned = df.dropna(subset=[target])
    y = df_cleaned[target]
    X = df_cleaned.drop(columns=[target]).select_dtypes(include='number')
    
    if X.empty:
        raise ValueError("No numeric columns found for feature importance.")
    
    imputer = SimpleImputer(strategy='median')
    X_impute = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)
    
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_impute, y)
    
    return pd.DataFrame({
        'Feature': X.columns,
        'RF_Importance': rf.feature_importances_
    }).sort_values(by='RF_Importance', ascending=False).reset_index(drop=True)

def get_mutual_information(df, target, task_type='classification'):
    """
    محاسبه میزان اطلاعات متقابل (Mutual Information).
    وابستگی‌های خطی و غیرخطی ویژگی‌ها به متغیر هدف را بدون سوگیری مدل ارزیابی می‌کند.
    """
    df_clean = df.dropna()
    y = df_clean[target]
    X = df_clean.drop(columns=[target]).select_dtypes(include='number')
    
    if X.empty:
        return pd.DataFrame()
        
    if task_type == 'classification':
        mi_scores = mutual_info_classif(X, y, random_state=42)
    else:
        mi_scores = mutual_info_regression(X, y, random_state=42)
        
    return pd.DataFrame({
        'Feature': X.columns,
        'MI_Score': mi_scores
    }).sort_values(by='MI_Score', ascending=False).reset_index(drop=True)

# ==========================================
# 5. DATA ENGINEERING & CLEANING (مهندسی متغیرها و پاکسازی)
# ==========================================

def detect_mixed_types(df):
    """تشخیص ستون‌هایی که شامل انواع داده‌های مختلف (مثلا هم متن هم عدد) هستند"""
    mixed_types = {}
    for column in df.columns:
        types = df[column].dropna().apply(lambda v: type(v).__name__).value_counts()
        if len(types) > 1:
            mixed_types[column] = types.to_dict()
    return mixed_types

def clean_numeric_column(series):
    """تبدیل اجباری ستون به عدد و گزارش دیتای از دست رفته"""
    numeric_series = pd.to_numeric(series, errors="coerce")
    total_valid = series.dropna().size
    percent_lost = ((total_valid - numeric_series.count()) / series.size * 100) if total_valid > 0 else 0
    
    print(f"Percentage of data lost during numeric conversion: {percent_lost:.2f}%")
    return numeric_series

def clean_categorical_column(df, column_name, mapping_dict=None):
    """استانداردسازی ستون‌های متنی و تبدیل به نوع Category"""
    df_cleaned = df.copy()
    if mapping_dict:
        df_cleaned[column_name] = df_cleaned[column_name].replace(mapping_dict)
    df_cleaned[column_name] = df_cleaned[column_name].astype('category')
    return df_cleaned

def expand_date_features(df, date_column):
    """
    پارس کردن هوشمند تاریخ و استخراج ویژگی‌های تحلیلی ریزبافت 
    (سال، ماه، روز، روز هفته، تعطیلات)
    """
    df_out = df.copy()
    
    # استفاده از dateparser برای فهمیدن فرمت‌های مختلف تاریخ
    def parse_smart_date(d):
        if pd.isna(d) or str(d).strip() in ['None', 'nan', 'NaN']: return pd.NaT
        parsed = dateparser.parse(str(d))
        return pd.to_datetime(parsed) if parsed else pd.NaT

    # تبدیل به datetime
    df_out[date_column] = df_out[date_column].apply(parse_smart_date)
    
    # استخراج ویژگی‌ها
    df_out[f'{date_column}_year'] = df_out[date_column].dt.year
    df_out[f'{date_column}_month'] = df_out[date_column].dt.month
    df_out[f'{date_column}_day'] = df_out[date_column].dt.day
    df_out[f'{date_column}_dayofweek'] = df_out[date_column].dt.dayofweek
    df_out[f'{date_column}_is_weekend'] = df_out[date_column].dt.dayofweek >= 5
    
    return df_out

# ==========================================
# TEST BLOCK (بلوک تست)
# ==========================================
if __name__ == '__main__':
    print("کتابخانه Smart EDA با موفقیت بارگذاری شد.")
    # test_df = sns.load_dataset('titanic')
    # print(calculate_vif(test_df))