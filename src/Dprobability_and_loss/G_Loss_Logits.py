"""4.3 平均损失对各个样本logits梯度"""
import numpy as np

def G_loss_logits(probability:np.ndarray,Y:np.ndarray) -> np.ndarray:
    # 数学参考*/Users/lyuchanghe/stu/llm/note/反向传播/r3/微信图片_20261220193147_12_6.jpg*
    g_loss_logits = (probability - Y) / Y.shape[0]

    print("\n  [4.3 损失对候选分数的梯度]")
    print(f"    样本数量,候选数量：{g_loss_logits.shape}")
    print(f"    梯度范围：{g_loss_logits.min():.6f} ~ {g_loss_logits.max():.6f}")

    return g_loss_logits

"""
输出解析：
shape = (train_window_size, len(code_to_text))
G_ij = dL/dS_ij
"""
