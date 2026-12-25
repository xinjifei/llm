"""数据准备与模型初始化"""
from pathlib import Path
import numpy as np

from Atext_prepare.text_main import text_prepare
from Bembedding.embedding_main import embedding_create
from Cneural_network.neural_main import neural_network_init


def init(corpus_path:Path, train_proportion:float, context_window_size:int,
         dimension:int, embedding_init:dict,
         hidden_layers_neural_num:list[int], neural_init:dict
         ) -> tuple[dict, np.ndarray, list[np.ndarray], list[np.ndarray]]:
    # 1 准备文本与样本
    print("[1]文本与样本")
    text_prepare_output = text_prepare(corpus_path,train_proportion,context_window_size)

    # 2 embedding（初始化）
    print("\n" + "-" * 50 + "\n")
    print("[2]embedding")
    E = embedding_create(
        len(text_prepare_output["code_to_text"]),
        dimension,
        embedding_init
    )

    # 3 神经网络(初始化)
    print("\n" + "-" * 50 + "\n")
    print("[3]神经网络")
    neural_input_dimension = context_window_size * dimension
    neural_output_dimension = len(text_prepare_output["code_to_text"])
    neural_init_config = {
            "hidden_layers_neural_num":hidden_layers_neural_num,
            "input_dimension":neural_input_dimension,
            "output_demension":neural_output_dimension,
            "random_config":neural_init
        }

    matrices, biases = neural_network_init(neural_init_config)

    return text_prepare_output, E, matrices, biases
