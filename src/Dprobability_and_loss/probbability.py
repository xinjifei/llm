"""4.1 概率"""
import numpy as np

def probability(logits:np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    probs = []
    log_probs = []
    for logit in logits:
        # 往下平移以免溢出
        shifted = logit - np.max(logit)
        # 计算指数
        exp_value = np.exp(shifted)
        # 求和
        exp_sum = np.sum(exp_value)
        # 取总权重自然对数
        log_sum = np.log(exp_sum)
        # 得对数概率
        log_prob = shifted - log_sum
        # 恢复普通概率
        prob = np.exp(log_prob)

        log_probs.append(log_prob)
        probs.append(prob)

    log_probs = np.array(log_probs)
    probs = np.array(probs)

    print("\n  [4.1 概率与对数概率]")
    print(f"    样本数量,候选数量：{probs.shape}")
    print(f"    每行概率和范围：{probs.sum(axis=1).min():.6f} ~ {probs.sum(axis=1).max():.6f}")

    return log_probs, probs


if __name__ == "__main__":
    logits = np.array([
    [1000, 1001, 999],
    [2,    1,    -1]
    ], dtype=np.float64)
    
    log_probs, probs = probability(logits)
        

