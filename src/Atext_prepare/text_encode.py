"""1.2建立编码表"""
import numpy as np

def encode(train_text:str, test_text:str)-> dict[str, list[str] | dict[str, int] | np.ndarray]:
    # 去重排列；编号到字符
    code_to_text = ["<UNK>"]
    for c in list(train_text):
        if c not in code_to_text:
            code_to_text.append(c)

    # 字符到编号
    text_to_code = {}
    coun = 0
    for c in code_to_text:
        text_to_code[c] = coun
        coun += 1

    # 数据集编码
    def code(text):
        list = []
        for c in text:
            # 如果不再训练集就给0（<UNK>）
            if c not in code_to_text:
                list.append(0)
            else:
                list.append(text_to_code[c])
        return list
    train_code = np.array(code(train_text), dtype=np.int64)
    test_code = np.array(code(test_text), dtype=np.int64)
            
    print("\n  [1.2 字符编码]")
    print(f"    词表：{len(code_to_text):,} 项（含 <UNK>）| 编号类型：{train_code.dtype}")
    print(f"    训练：{train_code.size:,} 个编号 | 验证：{test_code.size:,} | 验证未知字符：{np.count_nonzero(test_code == 0):,}")
    print(f"    词表示例（前 8 项）：{code_to_text[:8]}")
    print(f"    训练编码（前 10 项）：{train_code[:10].tolist()}")
    print(f"    验证编码（前 10 项）：{test_code[:10].tolist()}")

    dict = {
        "code_to_text":code_to_text,
        "text_to_code":text_to_code,
        "train_code":train_code,
        "test_code":test_code
    }
    
    return dict


if __name__ == "__main__":
    train_text = "我爱猫我爱狗"
    test_text = "我爱鸟"

    encode(train_text, test_text)
