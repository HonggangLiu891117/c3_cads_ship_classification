"""
CADS 模型配置
"""
import os

# ===== 路径配置 =====
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# 使用用户提供的数据集
AIS_DATA_PATH_BALANCED = os.path.join(BASE_DIR, 'dataset1_all_types_600.csv')
AIS_DATA_PATH_IMBALANCED = os.path.join(BASE_DIR, 'dataset2_custom.csv')
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')
CKPT_DIR = os.path.join(OUTPUT_DIR, 'checkpoints')
DATA_CACHE_DIR = os.path.join(OUTPUT_DIR, 'data_cache')
FIGURE_DIR = os.path.join(OUTPUT_DIR, 'figures')

# ===== 数据配置 =====
SHIP_TYPE_NAMES = ['cargo', 'fishing', 'tanker', 'pleasure']
SHIP_TYPE_NAMES_CN = ['货船', '渔船', '油轮', '快艇']
NUM_CLASSES = 4

# 序列配置
SEQ_LEN = 240
SLIDE_STEP = 30
HIDDEN_DIM = 128

# ===== 模型配置 =====
NUM_HEADS = 8
DROPOUT = 0.1
DFSE_KERNEL_SIZE = 5
DFSE_NUM_KERNELS = 4
CLASSIFIER_HIDDEN = 256
NUM_ENCODER_LAYERS = 2

# CADS alpha 参数
ALPHA = 0.5

# ===== 训练配置 =====
BATCH_SIZE = 64
LEARNING_RATE = 5e-4
WEIGHT_DECAY = 1e-4
NUM_EPOCHS = 80
PATIENCE = 15

# ===== 数据集配置 =====
TRAIN_RATIO = 0.7
VAL_RATIO = 0.1
TEST_RATIO = 0.2
