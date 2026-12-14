"""4 概率、损失，与梯度"""
from .probbability import probability

import numpy as np

def ProbabilityLoss(logits:np.ndarray,y:np.ndarray) -> tuple[float,np.ndarray]:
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

    print(loss,Y)

    return loss, Y

if __name__ == "__main__":
    
    logits = np.array([
        [0.1,0.3,2.1],
        [1.1,4.3,0.1]
    ])
    y = np.array([0,1])

    ProbabilityLoss(logits,y)

"""ProbabilityLoss()输出
1.1585553772244095
[[1. 0. 0.]
 [0. 1. 0.]]
"""