"""3 神经网络"""
from .neural_init import init
from .neural_calculate import calculate

import numpy as np

def neural_network_init(init_config:dict,) -> tuple[list[np.ndarray], list[np.ndarray]]:
    # 初始化神经网络
    matrices, biases = init(init_config)
    return matrices, biases

def neural_network_calculate(input_vector:np.ndarray,matrices:list[np.ndarray],biases:list[np.ndarray],show_details:bool=True) -> np.ndarray:
    # 计算
    output_vector = calculate(input_vector,matrices,biases,show_details)
    return output_vector


if __name__ == "__main__":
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

    matrices, biases = neural_network_init(init_config)
    test_input_vector = np.array([0.4,2,-1])
    calculate(test_input_vector,matrices,biases)

