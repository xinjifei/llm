"""2.1 创建向量表E"""
import numpy as np

def create(vocab_size:int,dimension:int, init_value:dict) -> np.ndarray:
    # 初始化参数
    random_seed = init_value["random_seed"]
    stantard_deviation = init_value["stantard_deviation"]
    mean = init_value["mean"]

    # 初始化表
    rng = np.random.default_rng(random_seed)
    E = rng.normal(loc=mean,scale=stantard_deviation,size=(vocab_size,dimension))
    
    print("\n  [2.1 创建向量表]")
    print(f"  初始化参数：标准差：{stantard_deviation} | 均值：{mean} | 随机种子：{random_seed}")
    print(f"             维度：{dimension}|数量：{vocab_size}")

    return E


if __name__ == "__main__":
    # 测试
    init = {
        "random_seed":1,
        "stantard_deviation":0.1,
        "mean":0
    }
    create(20,16,init)
