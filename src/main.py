"""主程序入口"""

from pathlib import Path
import numpy as np

#1 文本与样本
from Atext_prepare.text_main import text_prepare
#2 embedding
from Bembedding.embedding_main import embedding

# 1文本与样本
CORPUS_PATH = Path("./src/data/corpus.txt")
CONTENXT_WINDOW_SIZE = 3
TRAIN_PROPORTION = 0.6

# 2embedding
EMBEDDING_INIT = {
    "random_seed":1,
    "stantard_deviation":0.1,
    "mean":0}
DIMENSION = 16


# 1 准备文本与样本
text_prepare_output = text_prepare(CORPUS_PATH,TRAIN_PROPORTION,CONTENXT_WINDOW_SIZE)

# 2 embedding（初始化）
embedding_output = embedding(
    EMBEDDING_INIT,
    text_prepare_output["code_to_text"],
    DIMENSION,
    text_prepare_output["train_x"],
    text_prepare_output["test_x"]
)

# 3 神经网络(初始化)
