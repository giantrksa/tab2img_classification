import os

# Base paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data_files")
RAW_DATA_PATH = os.path.join(DATA_DIR, "Barrier02_data.csv")
ENCODED_DATA_PATH = os.path.join(DATA_DIR, "original_encoded_data.csv")
SAMPLED_DATA_PATH = os.path.join(DATA_DIR, "sampled_data.csv")
IMAGES_DIR = os.path.join(DATA_DIR, "images")
MODELS_DIR = os.path.join(BASE_DIR, "saved_models")

# Categorical columns to be encoded
COLUMNS_TO_CONVERT = [
    'UnitType', 'RoadFunctionalCalss', 'CrashSpeedLimit', 'PopGroup', 'DayofWeek',
    'NumberofLane', 'WeatherCondition', 'LightingCondition', 'RoadAlgn', 'SurfaceCond', 
    'TCD', 'IntersectonType', 'CollisionType', 'OtherFactors', 'RoadPartAdj', 
    'VehicleType', 'DriverContribution', 'CrashSeverityType', 'Seve'
]

# Sampling Configurations
CTGAN_EPOCHS = 100
UNDER_SAMPLING_TOTAL = 10017
OVER_SAMPLING_TOTAL = 61807
OVER_UNDER_SAMPLING_TOTAL = 45000
GAN_SAMPLING_TOTAL = 100000

# Tab2Img Configurations
IMAGE_SIZE = (299, 299)
DISTANCE_METRIC = 'cosine'
TSNE_PERPLEXITY = 23
TSNE_LEARNING_RATE = 'auto'
TSNE_N_ITER = 1000

# Model Training Configurations
BATCH_SIZE = 512
NUM_EPOCHS = 100
LEARNING_RATE = 0.001
MOMENTUM = 0.9
PRETRAINED = True
MODEL_NAME = 'xception'
DEVICE = 'cuda:0'
