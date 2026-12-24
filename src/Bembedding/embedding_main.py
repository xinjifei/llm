"""2 embedding主程序"""
from .embedding_create import create as embedding_create
from .embedding_CodeToVector import CodeToVector

import numpy as np

# 现在先实现前向部分，反向的后面按照数据流动顺序再改写/加写
def embedding_embedding(E:np.ndarray, train_tokens:np.ndarray,
              test_tokens:np.ndarray) -> dict[str, np.ndarray]:

    # 训练和验证窗口共用同一张表
    train_vector = CodeToVector(E, train_tokens)
    test_vector = CodeToVector(E, test_tokens)

    embedding_output = {
        "E": E,
        "train_vector": train_vector,
        "test_vector": test_vector
    }

    return embedding_output

# 2.3 Loss对embedding表的梯度
def G_Loss_Enbedding(G_outputLayers_activations:np.ndarray, trainX_index:np.ndarray, code_to_text:list) -> np.ndarray:
    batch = G_outputLayers_activations.shape[0]
    context_window_size = trainX_index.shape[1]
    dimension = G_outputLayers_activations.shape[1] // context_window_size
    
    # 变形
    G_activations = G_outputLayers_activations.reshape(
        batch, context_window_size, dimension
    )
    # 全零矩阵(默认导数是0)
    G_e_shape = tuple([len(code_to_text), G_activations.shape[2]])
    G_e = np.zeros(G_e_shape, float)
    # 叠加
    np.add.at(G_e, trainX_index, G_activations)

    print("\n  [2.3 字符向量梯度累加]")
    print(f"    网络输入梯度：{G_outputLayers_activations.shape} → 各字符位置梯度：{G_activations.shape}")
    print(f"    字符位置数：{trainX_index.size} | 涉及词表行数：{np.unique(trainX_index).size}")
    print(f"    向量表梯度 dE：{G_e.shape}")

    return G_e
        
