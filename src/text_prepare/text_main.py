"""
01:文本与样本
把原始文本变为可供学习的结构
"""
from pathlib import Path
import numpy as np

from text_split import split

def text_prepare(source_path:Path, train_proportion:float, context_window_size:int
                    ) -> dict[str, np.ndarray | list[str] | dict]:
    """
    输出内容：
    dict = {
        "train_X": train_X,
        "train_y": train_y,
        "val_X": val_X,
        "val_y": val_y,
        "vocab": vocab,
        "metadata": metadata
        }
    """

    # 1.1 分割文本
    splited_data = split(train_proportion, source_path, context_window_size)



if __name__ == "__main__":
    path = Path(__file__).resolve().parent.parent / "data" / "corpus.txt"
    train_proportion = 0.6

    text_prepare(path, train_proportion, 3)