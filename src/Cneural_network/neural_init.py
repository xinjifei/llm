"""3.1初始化"""
import numpy as np

def init(init_config:dict) -> tuple[list[np.ndarray], list[np.ndarray]]:
    # 初始化参数
    hidden_layers_neural_num = init_config["hidden_layers_neural_num"]
    input_dimension = init_config["input_dimension"]
    output_dimension = init_config["output_demension"]
    random_config = init_config["random_config"]

    random_seed = random_config["random_seed"]
    stantard_deviation = random_config["stantard_deviation"]
    mean = random_config["mean"]

    rng = np.random.default_rng(random_seed)
    
    print("  [3.1 创建隐藏层矩阵]")
    print(f"  初始化参数：标准差：{stantard_deviation} | 均值：{mean} | 随机种子：{random_seed}")
    print(f"             输入维度：{input_dimension}|输出维度：{output_dimension}|隐藏层数量：{len(hidden_layers_neural_num)}")
    
    # 创建单层矩阵
    def create_matrix(input_dim, output_dim):
        random_seed = random_config["random_seed"]
        stantard_deviation = random_config["stantard_deviation"]
        mean = random_config["mean"]
        
        W = rng.normal(loc=mean,scale=stantard_deviation,size=(input_dim,output_dim))

        print(f"      输入向量维度,神经元数量：{W.shape}")

        return W

    # 建隐藏层矩阵
    matrices = []
    biases = []
    input_dim = input_dimension
    coun = 1
    for neural_num in hidden_layers_neural_num:
        print(f"    第 {coun} 隐藏层矩阵")
        W = create_matrix(input_dim, neural_num)
        bias = np.zeros(neural_num)
        biases.append(bias)
        matrices.append(W)
        input_dim = W.shape[1]
        coun += 1

    # 建输出层矩阵
    print(f"    输出层矩阵")
    output_layer_matrix = create_matrix(input_dim, output_dimension)
    matrices.append(output_layer_matrix)
    biases.append(np.zeros(output_dimension))

    return matrices, biases

if __name__ == "__main__":
    init_config = {
        "hidden_layers_neural_num":[8,32,64],
        "input_dimension":16,
        "output_demension":8,
        "random_config":{
            "random_seed":2,
            "stantard_deviation":0.1,
            "mean":0
        }
    }
    init(init_config)
