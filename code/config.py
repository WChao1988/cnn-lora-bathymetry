"""Shared configuration for the global-pretrain / regional-LoRA bathymetry pipeline.

All Ocean3 access is read-only interface calls; nothing inside D:\\OceanSimple\\Ocean3
is modified (the Products interface writes its own crop cache by design).
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.path.join(ROOT, "work")
DATA = os.path.join(ROOT, "data")
MODELS = os.path.join(ROOT, "models")
RESULTS = os.path.join(ROOT, "results")
OCEAN3_PARENT = r"D:\OceanSimple"

REGIONS = {
    "Emperor_Seamounts": (36.0, 33.0, 170.0, 173.0),
    "Philippine_Sea": (18.0, 15.0, 135.0, 138.0),
    "Mariana_Trench": (15.0, 12.0, 146.0, 149.0),
}
REGION_LABELS = {
    "Emperor_Seamounts": "Emperor Seamount Chain",
    "Philippine_Sea": "Philippine Sea Seamounts",
    "Mariana_Trench": "Mariana Trench",
}
REGION_SHORT = {
    "Emperor_Seamounts": "Emperor",
    "Philippine_Sea": "Philippine Sea",
    "Mariana_Trench": "Mariana",
}

GRID = 180                 # 3 deg x 3 deg at 1 arc-min
TILE_DEG = 3.0
PRETRAIN_LAT = (-66.0, 66.0)   # aligned 3-deg tiles inside the requested +/-67 deg band
PRETRAIN_LON = (-180.0, 180.0)
MIN_MB_CELLS = 200         # minimum multibeam-labelled cells for a pretraining tile
MIN_OCEAN_FRAC = 0.30

CHANNELS = ["faa", "faa_bp", "vgg_bp", "rho_c", "sed", "longwave"]
ABLATIONS = {
    "G3": ["faa", "faa_bp", "vgg_bp"],
    "G5": ["faa", "faa_bp", "vgg_bp", "rho_c", "sed"],
    "G6": CHANNELS,
}
BP_HALF_GAIN_KM = (15.0, 160.0)   # band-pass half-gain wavelengths (Golden Set band)
LONGWAVE_L_KM = 25.0              # Sandwell-type low-pass, half-gain ~135 km

SEEDS = [1234, 42, 7, 2025, 314]
BLOCK = 18                   # 10x10 spatial blocks of 18x18 cells
TEST_FRACTION = 0.2

LORA_RANK = 4
LORA_ALPHA = 8
LORA_DROPOUT = 0.03
FINETUNE_EPOCHS = 200
FINETUNE_LR = 3e-4
PRETRAIN_EPOCHS = 200
PRETRAIN_LR = 1e-3
PRETRAIN_BATCH = 24
BASELINE_NROUND = 2000

METHODS = ["GGM", "EGGM", "SAS", "ParkerO", "PDNN", "SandwellDNN", "CNN", "CNN-LoRA"]


def region_bbox(name):
    return REGIONS[name]


def tile_origin(lat_up, lon_left):
    return (lat_up, lat_up - TILE_DEG, lon_left, lon_left + TILE_DEG)


def ensure_dirs():
    for d in (DATA, MODELS, RESULTS,
              os.path.join(DATA, "blocks"), os.path.join(DATA, "tiles"),
              os.path.join(DATA, "regions"), os.path.join(RESULTS, "metrics"),
              os.path.join(RESULTS, "pred"), os.path.join(RESULTS, "figures")):
        os.makedirs(d, exist_ok=True)