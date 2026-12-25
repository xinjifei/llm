"""主程序入口"""

# 导入函数+=~-~=+#+=~-~=+#+=~-~=+#+=~-~=+#+=~-~=+#+=~-~=+#+=~-~=+#+=~-~=+
from pathlib import Path

from init import init
from step import step

# 全局配置
CONTENXT_WINDOW_SIZE = 3
DIMENSION = 16
TRAIN_WINDOW_SIZE = 32

# 1 文本与样本
CORPUS_PATH = Path(__file__).resolve().parent / "data" / "corpus.txt"
TRAIN_PROPORTION = 0.8

# 2 embedding
EMBEDDING_INIT = {
    "random_seed":1,
    "stantard_deviation":0.1,
    "mean":0}

# 3 神经网络
HIDDEN_LAYERRS_NEURAL_NUM = [32] # 可以多层，多层就写多个int，一个代表一层隐藏层神经元数量
NEURAL_INIT = {
    "random_seed":1,
    "stantard_deviation":0.1,
    "mean":0}

# 5 梯度下降
LEARNING_RATE = 1

# 初始化+=~-~=+#+=~-~=+#+=~-~=+#+=~-~=+#+=~-~=+#+=~-~=+#+=~-~=+#+=~-~=+


# 合法性检查
assert type(CONTENXT_WINDOW_SIZE) is int and CONTENXT_WINDOW_SIZE > 0, "上下文长度必须是正整数"
assert type(DIMENSION) is int and DIMENSION > 0, "向量维度必须是正整数"
assert type(TRAIN_WINDOW_SIZE) is int and TRAIN_WINDOW_SIZE > 0, "批次大小必须是正整数"
assert 0 < TRAIN_PROPORTION < 1, "训练集占比必须在 0 和 1 之间"
assert all(type(n) is int and n > 0 for n in HIDDEN_LAYERRS_NEURAL_NUM), "各隐藏层神经元数量必须是正整数"
assert LEARNING_RATE >= 0, "学习率需要大于等于零"

text_prepare_output, init_E, init_matrices, init_biases = init(
    CORPUS_PATH, TRAIN_PROPORTION, CONTENXT_WINDOW_SIZE,
    DIMENSION, EMBEDDING_INIT, HIDDEN_LAYERRS_NEURAL_NUM, NEURAL_INIT
)


# 训练+=~-~=+#+=~-~=+#+=~-~=+#+=~-~=+#+=~-~=+#+=~-~=+#+=~-~=+#+=~-~=+
