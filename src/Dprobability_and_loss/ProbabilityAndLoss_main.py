"""4 概率、损失，与梯度"""
from .probbability import probability
from .G_Loss_Logits import G_loss_logits

import numpy as np

def ProbabilityLoss(logits:np.ndarray,y:np.ndarray) -> tuple[float,np.ndarray,np.ndarray]:
    # 算概率列表
    log_probs, probs = probability(logits)
    # onehot矩阵
    B = logits.shape[0]
    N = logits.shape[1]
    ## 建全零矩阵
    Y = np.zeros((B,N))
    ## 高级索引填数值
    rows = np.arange(B)
    Y[rows,y] = 1.0
    ## 高级索引算损失
    losses = -log_probs[rows,y]
    loss = float(np.mean(losses))

    print("\n  [4.2 平均交叉熵损失]")
    print(f"    目标数量：{y.size} | 标签矩阵形状：{Y.shape}")
    print(f"    平均损失：{loss:.6f}")

    return loss, Y, probs

def G_Loss_Logits(
        probability:np.ndarray,
        Y:np.ndarray)->np.ndarray:
    g_loss_logits = G_loss_logits(probability,Y)
    return g_loss_logits

if __name__ == "__main__":
    
    logits = np.array([
        [0.1,0.3,2.1],
        [1.1,4.3,0.1]
    ])
    y = np.array([0,1])

    ProbabilityLoss(logits,y)
