"""2 embedding主程序"""
from .embedding_create import create
from .embedding_CodeToVector import CodeToVector

import numpy as np

# 现在先实现前向部分，反向的后面按照数据流动顺序再改写/加写
def embedding(embedding_init:dict, vocab:list, dimension:int,
              train_tokens:np.ndarray, test_tokens:np.ndarray) -> dict[str, np.ndarray]:

    print("[2]embedding")

    # 初始化表
    E =  create(len(vocab), dimension, embedding_init)

    # 训练和验证窗口共用同一张表
    train_vector = CodeToVector(E, train_tokens)
    test_vector = CodeToVector(E, test_tokens)

    embedding_output = {
        "E": E,
        "train_vector": train_vector,
        "test_vector": test_vector
    }

    return embedding_output
    
