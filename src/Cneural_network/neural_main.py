"""3 神经网络"""
from .neural_init import init

import numpy as np

def neural_network(input_vector:np.ndarray,init_config:dict|None=None,) -> np.ndarray:
    if init_config is not None:
        # 初始化网络矩阵列表
        matrices, biases = init(init_config)


if __name__ == "__main__":
    init_config = {
        "hidden_layer_num":1,
        "hidden_layers_neural_num":[8],
        "input_dimension":16,
        "output_demension":8,
        "random_config":{
            "random_seed":2,
            "stantard_deviation":0.1,
            "mean":0
        }
    }
