import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
import joblib
import json

try:
    df = pd.read_csv(r'c:\Users\andik\OneDrive\Documents\Deploy CRS\Masterdatasett.csv')
    df.drop_duplicates(inplace=True)

    # Missing value imputation
    df['sisa_bayar_kredi'] = df.groupby('jenis_kredit')['sisa_bayar_kredi'].transform(lambda x: x.fillna(x.median()))
    df['skor_kredit_sebe'] = df.groupby(['jenis_pekerjaan', 'pendidikan', 'jenis_kredit'])['skor_kredit_sebe'].transform(lambda x: x.fillna(x.median()))
    df['pendapatan_per_b'] = df.groupby('jenis_pekerjaan')['pendapatan_per_b'].transform(lambda x: x.fillna(x.median()))
    df['rasio_utang_pend'] = df['cicilan_per_bula'] / df['pendapatan_per_b']
    df['jumlah_tanggunga'] = df.groupby('status_pernikaha')['jumlah_tanggunga'].transform(lambda x: x.fillna(x.median()))
    df['lama_bekerja_tah'] = df.groupby(['jenis_pekerjaan', 'pendidikan'])['lama_bekerja_tah'].transform(lambda x: x.fillna(x.median()))
    df['total_kredit'] = df.groupby('jenis_kredit')['total_kredit'].transform(lambda x: x.fillna(x.median()))
    df['total_kredit'] = df['total_kredit'].fillna(df['total_kredit'].median())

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

    logreg_pipeline.fit(X_train, y_train)

    # Print parameters for embedded JS logic
    scaler = logreg_pipeline.named_steps['preprocessor'].named_transformers_['num']
    means = scaler.mean_
    stds = np.sqrt(scaler.var_)

    ohe = logreg_pipeline.named_steps['preprocessor'].named_transformers_['cat']
    categories = ohe.categories_[0].tolist()

    model = logreg_pipeline.named_steps['model']
    coef = model.coef_[0].tolist()
    intercept = model.intercept_[0]
    feature_names = logreg_pipeline.named_steps['preprocessor'].get_feature_names_out().tolist()

    output_data = {
        "MEANS": list(means),
        "STDS": list(stds),
        "CATEGORIES": categories,
        "COEF": coef,
        "INTERCEPT": intercept,
        "FEATURE_NAMES": feature_names
    }
    print("SUCCESS")
    print(json.dumps(output_data, indent=2))
except Exception as e:
    print("ERROR:", str(e))
