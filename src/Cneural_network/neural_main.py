"""3 神经网络"""
from .neural_init import init
from .neural_calculate import calculate
from .neural_G_Loss_parameter import G_Loss_parameter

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

# 神经元梯度
def G_Loss_neurals(D:np.ndarray, weights:list, activations:list) -> tuple[list,list,np.ndarray]:
    # 权重和偏置梯度列表
    g_Loss_weights = []
    g_Loss_biases = []

    # 输出层参数梯度、最后一层隐藏层激活值（非线性激活后）
    g_Loss_OutputLayers_w, g_Loss_OutputLayers_bias, g_Loss_LastHiddenLayers_a = \
    G_Loss_parameter(D, weights[-1], activations[-2])
    g_Loss_weights.append(g_Loss_OutputLayers_w)
    g_Loss_biases.append(g_Loss_OutputLayers_bias)
    
    output_layer = len(weights)
    print("\n  [3.3 输出层反向传播]")
    print(f"    权重梯度 dW{output_layer}：{g_Loss_OutputLayers_w.shape}")
    print(f"    偏置梯度 db{output_layer}：{g_Loss_OutputLayers_bias.shape}")
    print(f"    隐藏层激活值梯度 dA{output_layer - 1}：{g_Loss_LastHiddenLayers_a.shape}")
    
    # 隐藏层参数梯度、输入层激活值梯度
    def g_tanh(A, D):
        A_sqr = A ** 2
        g_z = D * (1-A_sqr)
        return g_z

    # 截掉刚才已经算过的输出层
    hidden_weights = list(reversed(weights[:-1]))
    current_activations = list(reversed(activations[1:-1]))
    previous_activations = list(reversed(activations[:-2]))
    d = g_Loss_LastHiddenLayers_a
    print("\n  [3.4 隐藏层反向传播]")
    for weight, current_a, previous_a in zip(hidden_weights, current_activations, previous_activations):
        g_Loss_w, g_Loss_bias, d = G_Loss_parameter(g_tanh(current_a, d), weight, previous_a)
        g_Loss_weights.append(g_Loss_w)
        g_Loss_biases.append(g_Loss_bias)
        layer = output_layer - len(g_Loss_weights) + 1
        print(f"    隐藏层 {layer}：")
        print(f"      权重梯度 dW{layer}：{g_Loss_w.shape}")
        print(f"      偏置梯度 db{layer}：{g_Loss_bias.shape}")
        print(f"      上一层输入梯度 dA{layer - 1}：{d.shape}")

    # 写返回值，接入主程序，然后测试改错
    return g_Loss_weights[::-1] ,g_Loss_biases[::-1], d
        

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

