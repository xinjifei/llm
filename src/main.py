"""主程序入口"""

from pathlib import Path
import numpy as np

#1 文本与样本
from text_prepare.text_main import text_prepare

CORPUS_PATH = Path("./src/data/corpus.txt")
CONTENXT_WINDOW_SIZE = 3
TRAIN_PROPORTION = 0.6

# 1 准备文本与样本
text_prepare_output = text_prepare(CORPUS_PATH,TRAIN_PROPORTION,CONTENXT_WINDOW_SIZE)

