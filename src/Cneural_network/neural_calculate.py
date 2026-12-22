"""3.2 神经网络计算"""
import numpy as np


def calculate(input_vectors:np.ndarray,
              matrices:list,
              biases:list,
              show_details:bool=True) -> tuple[np.ndarray,list[np.ndarray]]:

    if show_details:
        print("\n  [3.2 网络前向计算]")
        print(f"    窗口输入形状：{input_vectors.shape}")

    coun = 1
    input_vecs = input_vectors
    activations = [input_vectors]
    for matrix, bias in zip(matrices,biases):
        # 输出层不加激活函数
        if coun == len(biases):
            input_vecs = (input_vecs @ matrix + bias)
            # 保存激活值
            activations.append(input_vecs)
            if show_details:
                print(f"    输出层：x @ W_{coun} + b_{coun} → {input_vecs.shape}")
        else:
            input_vecs = np.tanh(input_vecs @ matrix + bias)
            # 保存激活值
            activations.append(input_vecs)
            if show_details:
                print(f"    隐藏层 {coun}：tanh(x @ W_{coun} + b_{coun}) → {input_vecs.shape}")
        coun += 1
    result_vectors = input_vecs

    return result_vectors, activations

if __name__ == "__main__":
    from neural_init import init
    
    init_config = {
            "hidden_layers_neural_num":[8,4],
            "input_dimension":3,
            "output_demension":8,
            "random_config":{
                "random_seed":2,
                "stantard_deviation":0.1,
                "mean":0
            }
        }

    matrices, biases = init(init_config)

    test_input_vector = np.array([0.4,2,-1])

    calculate(test_input_vector,matrices,biases)
