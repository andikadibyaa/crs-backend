import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
import joblib

def main():
    print("Starting model training pipeline...")
    
    # 1. Load dataset
    data_path = os.path.join(os.path.dirname(__file__), 'Masterdatasett.csv')
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}")
        
    df = pd.read_csv(data_path)
    df.drop_duplicates(inplace=True)

    # 2. Impute missing values (matching crs.ipynb logic)
    df['sisa_bayar_kredi'] = df.groupby('jenis_kredit')['sisa_bayar_kredi'].transform(lambda x: x.fillna(x.median()))
    df['skor_kredit_sebe'] = df.groupby(['jenis_pekerjaan', 'pendidikan', 'jenis_kredit'])['skor_kredit_sebe'].transform(lambda x: x.fillna(x.median()))
    df['pendapatan_per_b'] = df.groupby('jenis_pekerjaan')['pendapatan_per_b'].transform(lambda x: x.fillna(x.median()))
    
    # Handle non-positive incomes and clip DTI ratio to 2.0 to eliminate extreme outliers
    median_income = df['pendapatan_per_b'].median()
    df['pendapatan_per_b'] = df['pendapatan_per_b'].apply(lambda x: median_income if x <= 0 or pd.isna(x) else x)
    df['rasio_utang_pend'] = df['cicilan_per_bula'] / df['pendapatan_per_b']
    df['rasio_utang_pend'] = df['rasio_utang_pend'].clip(upper=2.0)
    
    df['jumlah_tanggunga'] = df.groupby('status_pernikaha')['jumlah_tanggunga'].transform(lambda x: x.fillna(x.median()))
    df['lama_bekerja_tah'] = df.groupby(['jenis_pekerjaan', 'pendidikan'])['lama_bekerja_tah'].transform(lambda x: x.fillna(x.median()))
    df['total_kredit'] = df.groupby('jenis_kredit')['total_kredit'].transform(lambda x: x.fillna(x.median()))
    df['total_kredit'] = df['total_kredit'].fillna(df['total_kredit'].median())

    # 3. Define target and final features
    target = 'is_default'
    final_features_logreg = [
        'jenis_pekerjaan',
        'pendapatan_per_b',
        'rasio_utang_pend',
        'jumlah_tunggakan',
        'usia',
        'skor_kredit_sebe'
    ]

    df_logreg = df[final_features_logreg + [target]].copy()
    df_logreg = df_logreg.dropna()

    X = df_logreg[final_features_logreg]
    y = df_logreg[target].astype(int)

    # 4. Split data (80:20 train-test ratio, stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    numeric_features_logreg = [
        'pendapatan_per_b',
        'rasio_utang_pend',
        'jumlah_tunggakan',
        'usia',
        'skor_kredit_sebe'
    ]
    categorical_features_logreg = [
        'jenis_pekerjaan'
    ]

    # 5. Build preprocessing and modeling pipeline
    preprocessor_logreg = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features_logreg),
            ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_features_logreg)
        ]
    )

    logreg_model = LogisticRegression(
        class_weight='balanced',
        max_iter=1000,
        random_state=42
    )

    logreg_pipeline = Pipeline(
        steps=[
            ('preprocessor', preprocessor_logreg),
            ('model', logreg_model)
        ]
    )

    # 6. Fit the pipeline
    logreg_pipeline.fit(X_train, y_train)
    print("Model training complete.")

    # 7. Create model directory if not exists
    model_dir = os.path.join(os.path.dirname(__file__), 'model')
    os.makedirs(model_dir, exist_ok=True)

    # 8. Save model pipeline using joblib
    model_path = os.path.join(model_dir, 'model.joblib')
    joblib.dump(logreg_pipeline, model_path)
    print(f"Pipeline saved to: {model_path}")

    # 9. Extract and save model parameters for pure Javascript inference
    scaler = logreg_pipeline.named_steps['preprocessor'].named_transformers_['num']
    means = scaler.mean_
    stds = np.sqrt(scaler.var_)

    ohe = logreg_pipeline.named_steps['preprocessor'].named_transformers_['cat']
    categories = ohe.categories_[0].tolist()

    model_estimator = logreg_pipeline.named_steps['model']
    coef = model_estimator.coef_[0].tolist()
    intercept = model_estimator.intercept_[0]
    feature_names = logreg_pipeline.named_steps['preprocessor'].get_feature_names_out().tolist()

    params = {
        "MEANS": list(means),
        "STDS": list(stds),
        "CATEGORIES": categories,
        "COEF": coef,
        "INTERCEPT": intercept,
        "FEATURE_NAMES": feature_names
    }

    params_path = os.path.join(model_dir, 'model_params.json')
    with open(params_path, 'w') as f:
        json.dump(params, f, indent=2)
    print(f"JavaScript inference parameters saved to: {params_path}")

if __name__ == '__main__':
    main()
