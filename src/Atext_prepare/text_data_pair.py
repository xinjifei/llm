"""1.3训练数据对截取"""
import numpy as np

def data_pair(train_data:np.ndarray, test_data:np.ndarray, context_window_size:int) -> dict[str,np.ndarray]:
    # 滑动截取函数
    def slide(data, context_window_size):
        n = len(data) - context_window_size
        x_list = []
        y_list = []
        for start in range(n):
            window = data[start:start+context_window_size+1]
            x = window[:-1]
            y = window[-1]
            x_list.append(x)
            y_list.append(y)

        x_arr = np.array(x_list)
        y_arr = np.array(y_list)

        return x_arr, y_arr

    # 滑动划分
    train_x, train_y = slide(train_data, context_window_size)
    test_x, test_y = slide(test_data, context_window_size)

    print(f"\n  [1.3] 数据对")
    print(f"    训练集上下文示例(前8项)：\n{train_x[0:8]}")
    print(f"    训练集目标示例(前8项)：\n{train_y[0:8]}")

    dict = {
        "train_x":train_x,
        "train_y":train_y,
        "test_x":test_x,
        "test_y":test_y,
    }

    return dict

if __name__ == "__main__":
    train_data = np.array([1, 2, 1, 3, 2, 4, 5])
    test_data = np.array([1, 2, 1, 3, 2, 4, 5])
    data_pair(train_data, test_data, 3)
        