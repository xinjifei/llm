"""单步训练"""
import numpy as np

from forward import forward
from Bembedding.embedding_main import G_Loss_Enbedding
from Cneural_network.neural_main import G_Loss_neurals
from Dprobability_and_loss.ProbabilityAndLoss_main import G_Loss_Logits
from Edescent.descent_single_step import singleStep_descent


# 单步下降函数
def step(train_code:np.ndarray,
         train_y_code:np.ndarray,

         matrices:list[np.ndarray],
         biases:list[np.ndarray],
         E:np.ndarray,

         code_len:int ,# 用来建立新E矩阵
         learning_rate:float
         ) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray], float]:
    loss, Y, probs, activations = forward(train_code, train_y_code, matrices, biases, E)

    #梯度
    g_loss_logits = G_Loss_Logits(probs, Y)

    # 3.3 神经网络梯度（从dL/ds到dL/dA_inputLayer）
    print("\n" + "-" * 50 + "\n")
    print("[3] 神经网络反向传播")
    g_Loss_weights, g_Loss_biases, D = \
    G_Loss_neurals(g_loss_logits, matrices, activations)

    # 2.3 embedding梯度
    print("\n" + "-" * 50 + "\n")
    print("[2] Embedding 反向传播")
    g_loss_embedding = G_Loss_Enbedding(D, train_code, code_len)

    # 梯度下降
    new_E, new_matrices, new_biases = singleStep_descent(g_loss_embedding, g_Loss_weights, g_Loss_biases,
                                            E, matrices, biases,
                                            learning_rate)

    return new_E, new_matrices, new_biases, loss

