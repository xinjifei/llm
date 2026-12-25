"""5.1 单步梯度下降"""
import numpy as np

def singleStep_descent(G_E:np.ndarray, G_w:list[np.ndarray], G_b:list[np.ndarray],
                       E:np.ndarray, W:list[np.ndarray], B:list[np.ndarray],
                       learning_rate:float) \
                        -> tuple[np.ndarray,list[np.ndarray],list[np.ndarray]]:
    # 依次更新embedding表、权重、偏置
    new_E = E - learning_rate*G_E
    new_W = []
    for w, gw in zip(W, G_w):
        new_W.append(w-learning_rate*gw)
    new_b = []
    for b, gb in zip(B, G_b):
        new_b.append(b-learning_rate*gb)

    return new_E, new_W, new_b