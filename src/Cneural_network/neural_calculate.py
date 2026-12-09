"""3.2 神经网络计算"""
import numpy as np


def calculate(input_vector:np.ndarray,matrices:list,biases:list) -> np.ndarray:

    print(f"  [3.2] 神经网络计算")

    coun = 1
    input_vec = input_vector
    for matrix, bias in zip(matrices,biases):
        # 输出层不加激活函数
        if coun == len(biases):
            input_vec = input_vec @ matrix + bias
            print(f"    x @ W_{coun} + b_{coun}")
        else:
            input_vec = np.tanh(input_vec @ matrix + bias)
            print(f"    tanh(x @ W_{coun} + b_{coun})")
        coun += 1
    result_vector = input_vec

    return result_vector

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