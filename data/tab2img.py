import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.manifold import TSNE
from pyDeepInsight import ImageTransformer

class Tab2ImgConverter:
    def __init__(self, distance_metric='cosine', perplexity=23, learning_rate='auto', pixel_size=(299, 299)):
        self.pixel_size = pixel_size
        self.reducer = TSNE(
            n_components=2,
            metric=distance_metric,
            perplexity=perplexity,
            init='random',
            learning_rate=learning_rate,
            n_jobs=-1
        )
        self.scaler = MinMaxScaler()
        self.it = ImageTransformer(feature_extractor=self.reducer, pixels=self.pixel_size)

    def process(self, x, y, save_dir, plot_density=True):
        print(f"Normalizing input data of shape {x.shape}...")
        x_norm = self.scaler.fit_transform(x)
        
        print("Fitting Image Transformer (t-SNE)...")
        if plot_density:
            plt.figure(figsize=(5, 5))
            self.it.fit(x_norm, plot=True)
            plt.show()
            
            # Plot density matrix
            fdm = self.it.feature_density_matrix()
            fdm[fdm == 0] = np.nan
            plt.figure(figsize=(10, 7))
            sns.heatmap(fdm, cmap="viridis", linewidths=0.01, linecolor="lightgrey", square=True)
            plt.title("Feature Density Matrix")
            plt.show()
        else:
            self.it.fit(x_norm)

        print("Transforming tabular data to images...")
        mat_all = self.it.transform(x_norm)

        print(f"Saving images to {save_dir}...")
        self._save_images(mat_all, y, save_dir)

    def _save_images(self, mat_all, y, base_dir):
        for i in range(len(y)):
            label = y[i]
            img = mat_all[i] * 255  # Scale
            img = img.astype(np.uint8)

            label_dir = os.path.join(base_dir, str(label))
            if not os.path.exists(label_dir):
                os.makedirs(label_dir)

            file_path = os.path.join(label_dir, f'{label}_{i}.png')
            cv2.imwrite(file_path, img)

        print("Images saved successfully.")
