"""2 embedding主程序"""
from .embedding_create import create

import numpy as np

# 现在先实现前向部分，反向的后面按照数据流动顺序再改写/加写
def embedding(embedding_init:dict, vocab:list ,dimension:int, input_tokens:np.array) -> np.array:

    # 初始化表
    E =  create(len(vocab), dimension, embedding_init)
    