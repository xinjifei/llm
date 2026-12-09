"""
01:文本与样本
把原始文本变为可供学习的结构
"""
from pathlib import Path
import numpy as np

from .text_split import split
from .text_encode import encode
from .text_data_pair import data_pair

def text_prepare(source_path:Path, train_proportion:float, context_window_size:int
                    ) -> dict[str, np.ndarray | list[str] | dict]:
    """
    输出内容：
    dict = {
        "train_X": train_X,
        "train_y": train_y,
        "test_X": test_X,
        "test_y": test_y,
        "code_to_text": code_to_text,
        "metadata": metadata
        }
    """

    print("[1]文本与样本")

    # 1.1 分割文本
    splited_data = split(train_proportion, source_path, context_window_size)
    

    #1.2 编码文本
    encoded_data = encode(splited_data["train_text"],splited_data["test_text"])

    #1.3 数据对
    pair_of_data = data_pair(encoded_data["train_code"], encoded_data["test_code"], context_window_size)

    # 组装输出字典
    text_prepare_output = {
        "train_x": pair_of_data["train_x"],
        "train_y": pair_of_data["train_y"],
        "test_x": pair_of_data["test_x"],
        "test_y": pair_of_data["test_y"],
        "code_to_text": encoded_data["code_to_text"],
        "metadata": {
            "corpus_source":source_path,
            "corpus_length":splited_data["corpus_length"],
            "split_point":splited_data["split_point"],
            "corpus_hash":splited_data["hash"]
            }
        }

    return text_prepare_output



if __name__ == "__main__":
    path = Path(__file__).resolve().parent.parent / "data" / "corpus.txt"
    train_proportion = 0.6

    text_prepare(path, train_proportion, 3)
