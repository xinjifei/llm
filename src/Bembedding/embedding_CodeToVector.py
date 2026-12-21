"""2.2 token转向量"""
import numpy as np

def CodeToVector(E:np.ndarray, tokens:np.ndarray) -> np.ndarray:

    # 转向量
    vector_list = []
    for row in tokens:
        vector_row = []
        for i in row:
            vector = E[i]
            vector_row.append(vector)
        vector_list.append(vector_row)

    vector_arr = np.array(vector_list)

    print("\n  [2.2 token转向量]")
    print(f"    数量,上下文窗口,维度：{vector_arr.shape}")

    return vector_arr

if __name__ == "__main__":
    from embedding_create import create
    init = {
        "random_seed":1,
        "stantard_deviation":0.1,
        "mean":0
    }
    E = create(20,16,init)

    tokens = np.array([[1, 2, 1],
                    [2, 1, 3]])

    CodeToVector(E, tokens)