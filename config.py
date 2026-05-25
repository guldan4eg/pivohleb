# config.py

ORIGINAL_DATA_DIR = "dataset"
BASE_DIR = "dataset_split"

IMG_SIZE = 384
BATCH_SIZE = 32

TRAIN_RATIO = 0.8
VAL_RATIO = 0.1

MAX_IMAGES_PER_CLASS = 1000

NUM_CLASSES = 10

SELECTED_CLASSES = [
    'Abstract_Expressionism',
    'Color_Field_Painting',
    'Cubism',
    'Early_Renaissance',
    'High_Renaissance',
    'Mannerism_Late_Renaissance',
    'Minimalism',
    'Naive_Art_Primitivism',
    'Pop_Art',
    'Rococo'
]