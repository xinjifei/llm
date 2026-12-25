"""前向计算与损失评价"""
import numpy as np

from Bembedding.embedding_CodeToVector import CodeToVector
from Cneural_network.neural_main import neural_network_calculate
from Dprobability_and_loss.ProbabilityAndLoss_main import ProbabilityLoss


def forward(train_code:np.ndarray, train_y_code:np.ndarray,
            matrices:list[np.ndarray], biases:list[np.ndarray], E:np.ndarray
            ) -> tuple[float, np.ndarray, np.ndarray, list[np.ndarray]]:
    # 2embedding(检索)
    train_vectors = CodeToVector(E, train_code)

    # 3 神经网络（计算；前向部分，所以不涉及训练循环）
    print("\n  [3.2]神经网络计算")
    input_vectors = []
    for sample in train_vectors:
        input_vectors.append(sample.flatten()) # 输入形状为：（样本数，窗口大小，词向量维度）所以要铺平
    input_vectors = np.array(input_vectors)
    logits ,activations= neural_network_calculate(input_vectors, matrices, biases, False)

    cun = 0
    for i in activations:
        print(f"    第{cun}层激活值：{i.shape}")
        cun += 1
    print(f"    样本数量 = {input_vectors.shape[0]}")

    # 4 交叉熵、loss对分数的梯度
    print("\n" + "-" * 50 + "\n")
    print("[4]交叉熵、loss对分数的梯度")
    # 交叉熵、one-hot矩阵、softmax
    loss, Y, probs = ProbabilityLoss(logits,train_y_code)

    return loss, Y, probs, activations
