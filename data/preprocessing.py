import pandas as pd
import os
from config import COLUMNS_TO_CONVERT

class DataPreprocessor:
    def __init__(self, raw_data_path):
        self.raw_data_path = raw_data_path

    def load_and_preprocess(self):
        """Loads data from CSV and encodes categorical columns."""
        if not os.path.exists(self.raw_data_path):
            raise FileNotFoundError(f"Data file not found: {self.raw_data_path}")

        df_raw = pd.read_csv(self.raw_data_path)
        df_prep = pd.DataFrame()
        
        # We only try to encode columns that exist in the dataframe
        cols_to_convert = [col for col in COLUMNS_TO_CONVERT if col in df_raw.columns]

        # Convert character columns to numeric by converting them to category and then to their codes
        for column in cols_to_convert:
            df_prep[column + '_n'] = df_raw[column].astype('category').cat.codes

        # Re-attach target variable if it originally existed without _n
        if 'Seve' in df_raw.columns:
            df_prep['Seve'] = df_raw['Seve']
        
        if 'Seve_n' in df_prep.columns:
            df_prep = df_prep.drop(['Seve_n'], axis=1)

        return df_prep

    def save_data(self, df, save_path):
        """Saves dataframe back to CSV"""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        df.to_csv(save_path, index=False)
        print(f"Data saved to {save_path}")

    @staticmethod
    def get_features_and_labels(df, target_col='Seve'):
        x = df.drop([target_col], axis=1)
        y = df[target_col]
        return x, y
