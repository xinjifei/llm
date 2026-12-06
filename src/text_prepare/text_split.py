"""1.1分割训练集以及测试集"""
from pathlib import Path
import hashlib


def split(train_proportion:float,source_file:Path, context_win_size:int) -> dict:
    source_text = source_file.read_text(encoding="utf-8")

    # 哈希值
    corpus_hash = hashlib.sha256(
        source_text.encode("utf-8")
    ).hexdigest()

    # 分割
    split_point = round(len(source_text) * train_proportion)
    train_text = source_text[:split_point]
    test_text = source_text[split_point:]

    # 以免切分后不足最小可训练长度
    minimum_len = context_win_size + 1
    if len(train_text) < minimum_len or len(test_text) < minimum_len:
        raise ValueError("切分后两段文本都必须至少包含：上下文长度 + 1 个字符。当前的长度不对！")

    corpus_length = len(source_text)

    dict = {
        "corpus":source_file,
        "split_point":split_point,
        "train_text":train_text,
        "test_text":test_text,
        "corpus_length":corpus_length,
        "split_point":split_point,
        "hash":corpus_hash
    }
    print("  [1.1 文本切分]")
    print(f"    原文：{len(corpus_length):,} 字符 | 训练：{len(train_text):,} | 验证：{len(test_text):,}")
    print(f"    训练占比：{train_proportion:.0%} | 上下文长度：{context_win_size} | 切分位置：{split_point:,}")
    print(f"    原文哈希：{corpus_hash[:12]}…")

    return dict

if __name__ == "__main__":
    path = Path(__file__).resolve().parent.parent / "data" / "corpus.txt"
    train_proportion = 0.6
    split(train_proportion, path, 3)
