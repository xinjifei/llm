"""3 神经网络"""
from .neural_init import init
from .neural_calculate import calculate
from .neural_G_Loss_OutputLayer import G_Loss_OutputLayer

import numpy as np

def neural_network_init(init_config:dict,) -> tuple[list[np.ndarray], list[np.ndarray]]:
    # 初始化神经网络
    matrices, biases = init(init_config)
    return matrices, biases

def neural_network_calculate(input_vector:np.ndarray,
                             matrices:list[np.ndarray],
                             biases:list[np.ndarray],
                             show_details:bool=True) -> tuple[np.ndarray,list]:
    # 计算
    output_vectors, activations = calculate(input_vector,matrices,biases,show_details)
    return output_vectors, activations

# 输出层神经元的参数
def G_Loss_neural_parameter(D:np.ndarray, weights:list, activations:list):
    g_Loss_OutputLayers_w, g_Loss_OutputLayers_bias, g_Loss_OutputLayers_a = \
    G_Loss_OutputLayer(D, weights[-1], activations[-2])
    print(g_Loss_OutputLayers_w.shape, g_Loss_OutputLayers_bias.shape, g_Loss_OutputLayers_a.shape)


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

