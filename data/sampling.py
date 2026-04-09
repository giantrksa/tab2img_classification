import pandas as pd
from collections import Counter
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import SMOTE
from ctgan import CTGAN
import warnings

warnings.simplefilter(action='ignore', category=FutureWarning)

class Sampler:
    @staticmethod
    def undersampling(x, y, sampling_total):
        undersample = RandomUnderSampler(sampling_strategy={'BC': sampling_total, 'O': sampling_total})
        x_final, y_final = undersample.fit_resample(x, y)
        print("After Under Sampling: ", Counter(y_final))
        data_balance = pd.concat([y_final, x_final], axis=1).sample(frac=1, random_state=200).reset_index(drop=True)
        return data_balance

    @staticmethod
    def oversampling(x, y, sampling_total):
        smote_strategy = SMOTE(sampling_strategy={'BC': sampling_total, 'KA': sampling_total})
        x_final, y_final = smote_strategy.fit_resample(x, y)
        print("After Over Sampling (SMOTE): ", Counter(y_final))
        data_balance = pd.concat([y_final, x_final], axis=1).sample(frac=1, random_state=200).reset_index(drop=True)
        return data_balance

    @staticmethod
    def over_under_sampling(x, y, sampling_total):
        smote_strategy = SMOTE(sampling_strategy={'BC': sampling_total, 'KA': sampling_total})
        x_SMOTE, y_SMOTE = smote_strategy.fit_resample(x, y)
        undersample = RandomUnderSampler(sampling_strategy={'O': sampling_total}) 
        x_final, y_final = undersample.fit_resample(x_SMOTE, y_SMOTE)
        print("After Over + Under Sampling: ", Counter(y_final))
        data_balance = pd.concat([y_final, x_final], axis=1).sample(frac=1, random_state=200).reset_index(drop=True)
        return data_balance

    @staticmethod
    def gan_sampling(df, epochs, sampling_total, target_col='Seve'):
        ctgan = CTGAN(epochs=epochs)
        ctgan.fit(df, list(df.columns))
        synthetic_data = ctgan.sample(sampling_total)
        print("After GAN Generation: ", Counter(synthetic_data[target_col]))
        data_balance = synthetic_data.sample(frac=1, random_state=200).reset_index(drop=True)
        return data_balance
