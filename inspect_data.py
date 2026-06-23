import pandas as pd
import numpy as np

df = pd.read_csv("../../Deploy CRS/backend/Masterdatasett.csv")
print("Dataset columns:", df.columns)
print("Income stats:")
print(df['pendapatan_per_b'].describe())

print("\nInstallment stats:")
print(df['cicilan_per_bula'].describe())

df['rasio_utang_pend'] = df['cicilan_per_bula'] / df['pendapatan_per_b']
print("\nCalculated DTI (rasio_utang_pend) stats:")
print(df['rasio_utang_pend'].describe())

print("\nNumber of rows with DTI > 2:")
print((df['rasio_utang_pend'] > 2).sum())

print("\nAre there zero or negative values in income?")
print("Zero income count:", (df['pendapatan_per_b'] == 0).sum())
print("Negative income count:", (df['pendapatan_per_b'] < 0).sum())
print("Null income count:", df['pendapatan_per_b'].isnull().sum())
