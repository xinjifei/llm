"""3.3 loss 对输出层参数以及隐藏层激活值梯度"""
import numpy as np

def G_Loss_parameter(D:np.ndarray, 
                       w:np.ndarray, 
                       a:np.ndarray) -> tuple[np.ndarray,np.ndarray,np.ndarray]:
    g_loss_w = a.T @ D
    g_loss_bias =D.sum(axis=0)
    g_loss_A = D @ w.T
    return g_loss_w, g_loss_bias, g_loss_A
    