"""主程序入口"""

from pathlib import Path
import numpy as np

#1 文本与样本
from Atext_prepare.text_main import text_prepare
#2 embedding
from Bembedding.embedding_main import embedding_embedding
from Bembedding.embedding_main import embedding_create
from Bembedding.embedding_main import G_Loss_Enbedding
#3 神经网络
from Cneural_network.neural_main import neural_network_init
from Cneural_network.neural_main import neural_network_calculate
from Cneural_network.neural_main import G_Loss_neurals
# 4交叉熵、梯度
from Dprobability_and_loss.ProbabilityAndLoss_main import ProbabilityLoss
from Dprobability_and_loss.ProbabilityAndLoss_main import G_Loss_Logits

# 全局配置
CONTENXT_WINDOW_SIZE = 3
DIMENSION = 16
TRAIN_WINDOW_SIZE = 32

# 1 文本与样本
CORPUS_PATH = Path("./src/data/corpus.txt")
TRAIN_PROPORTION = 0.8

# 2 embedding
EMBEDDING_INIT = {
    "random_seed":1,
    "stantard_deviation":0.1,
    "mean":0}

# 3 神经网络
HIDDEN_LAYERRS_NEURAL_NUM = [32] # 可以多层，多层就写多个int，一个代表一层隐藏层神经元数量
NEURAL_INIT = {
    "random_seed":1,
    "stantard_deviation":0.1,
    "mean":0}

#+=~-~=+#+=~-~=+#+=~-~=+#+=~-~=+#+=~-~=+#+=~-~=+#+=~-~=+#+=~-~=+

# 1 准备文本与样本
print("[1]文本与样本")
text_prepare_output = text_prepare(CORPUS_PATH,TRAIN_PROPORTION,CONTENXT_WINDOW_SIZE)

# 2 embedding（初始化）
print("\n" + "-" * 50 + "\n")
print("[2]embedding")
E = embedding_create(
    len(text_prepare_output["code_to_text"]),
    DIMENSION,
    EMBEDDING_INIT
)
# 2 embedding（检索）
embedding_output = embedding_embedding(
    E,
    text_prepare_output["train_x"],
    text_prepare_output["test_x"]
)

# 3 神经网络(初始化)
print("\n" + "-" * 50 + "\n")
print("[3]神经网络")
neural_input_dimension = CONTENXT_WINDOW_SIZE * DIMENSION
neural_output_dimension = len(text_prepare_output["code_to_text"])
neural_init_config = {
        "hidden_layers_neural_num":HIDDEN_LAYERRS_NEURAL_NUM,
        "input_dimension":neural_input_dimension,
        "output_demension":neural_output_dimension,
        "random_config":NEURAL_INIT
    }

matrices, biases = neural_network_init(neural_init_config)

# 3 神经网络（计算；前向部分，所以不涉及训练循环）
print("\n  [3.2]神经网络计算")
input_vectors = []
for sample in embedding_output["train_vector"][:TRAIN_WINDOW_SIZE]:
    input_vectors.append(sample.flatten())
input_vectors = np.array(input_vectors)
logits ,activations= neural_network_calculate(input_vectors, matrices, biases, False)

cun = 0
for i in activations:
    print(f"    第{cun}层激活值：{i.shape}")
    cun += 1
print(f"    样本数量 = {TRAIN_WINDOW_SIZE}")

# 4 交叉熵、loss对分数的梯度
print("\n" + "-" * 50 + "\n")
print("[4]交叉熵、loss对分数的梯度")
# 交叉熵、one-hot矩阵、softmax
loss, Y, probs = ProbabilityLoss(logits,text_prepare_output["train_y"][:TRAIN_WINDOW_SIZE])
#梯度
g_loss_logits = G_Loss_Logits(probs, Y)

# 3.3 神经网络梯度（从dL/ds到dL/dA_inputLayer）
print("\n" + "-" * 50 + "\n")
print("[3] 神经网络反向传播")
g_Loss_weights, g_Loss_biases, D = \
G_Loss_neurals(g_loss_logits, matrices, activations)

# 2.3 embedding梯度
print("\n" + "-" * 50 + "\n")
print("[2] Embedding 反向传播")
train_token_index = text_prepare_output["train_x"][:TRAIN_WINDOW_SIZE]
code_to_text = text_prepare_output["code_to_text"]
g_loss_embedding = G_Loss_Enbedding(D, train_token_index, code_to_text)


