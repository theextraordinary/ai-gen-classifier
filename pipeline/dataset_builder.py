import numpy as np
import pandas as pd
from tqdm import tqdm
from PIL import Image
import io
import glob
import sys
import os
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from features.feature_scores import compute_feature_vector

IMG_SIZE = 256


def preprocess_image(pil_img):

    img = pil_img.convert("L")  # grayscale
    img = img.resize((IMG_SIZE, IMG_SIZE))

    img = np.array(img).astype(np.float32) / 255.0

    return img


def load_parquet_dataset(parquet_folder):

    files = glob.glob(os.path.join(parquet_folder, "*.parquet"))

    dfs = []

    print("Loading parquet files...")

    for f in files:
        df = pd.read_parquet(f)
        dfs.append(df)

    dataset = pd.concat(dfs, ignore_index=True)

    print("Total samples:", len(dataset))

    return dataset


def build_dataset_from_parquet(parquet_folder, save_csv=True, max_samples=None):

    dataset = load_parquet_dataset(parquet_folder)

    if max_samples:
        dataset = dataset.iloc[:max_samples]

    X = []
    y = []

    print("Processing dataset")

    for _, sample in tqdm(dataset.iterrows(), total=len(dataset)):

        img_bytes = sample["image"]["bytes"]
        label = sample["label"]
        # print(dataset.head())
        # print(dataset["label"].unique())
        # print(dataset["label"].value_counts())
        # return None

        pil_img = Image.open(io.BytesIO(img_bytes))

        img = preprocess_image(pil_img)

        features = compute_feature_vector(img)

        X.append(features)
        y.append(label)

    X = np.array(X)
    y = np.array(y)

    columns = [

        "gradient_score",
        "frequency_slope",
        "periodic_peak_strength",
        "cfa_score",
        "sensor_noise_score",
        "prnu_score",
        "jpeg_score",
        "patch_periodicity",
        "noise_residual_score",
        "noise_intensity_score",
        "color_corr_score",
        "wavelet_score",
        "multiscale_entropy",
        "patch_stat_variance",
        "spectral_regularization",
        "diffusion_reconstruction_error",
        "hessian_score",
        "gradient_entropy",
        "patch_dimensionality",
        "perturbation_stability",
        "gradient_to_noise_ratio",
        "wavelet_to_gradient_ratio",
        "entropy_to_variance_ratio",
        "spectral_to_periodic_ratio",
        "hessian_to_gradient_ratio",
        "patch_corr_to_periodicity",
        "noise_residual_to_intensity_ratio",
        "diffusion_to_prnu_ratio",
        "gradient_entropy_to_score_ratio",
        "wavelet_to_spectral_ratio"

    ]

    df = pd.DataFrame(X, columns=columns)
    df["label"] = y

    if save_csv:
        df.to_csv("dataset_features.csv", index=False)

    return df


if __name__ == "__main__":

    df = build_dataset_from_parquet(

        parquet_folder="data",   # folder where parquet files are stored

    )

    print(df.head())