# -*- coding: utf-8 -*-
"""
第 3 关：完整参考版 —— 用纯 Python + NumPy 从零实现 2-2-1 神经网络
运行方式：python step3_solution.py
"""

import numpy as np


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    """Sigmoid 激活函数：f(x) = 1 / (1 + e^(-x))。"""
    return 1.0 / (1.0 + np.exp(-x))


def deriv_sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    """Sigmoid 导数：f'(x) = f(x) * (1 - f(x))。"""
    fx = sigmoid(x)
    return fx * (1.0 - fx)


def mse_loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """均方误差（Mean Squared Error）。"""
    return float(np.mean((y_true - y_pred) ** 2))


class OurNeuralNetwork:
    """包含 2 个输入、2 个隐藏神经元、1 个输出神经元的神经网络。"""

    def __init__(self, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        # 随机初始化 6 个连接权重
        self.w1 = float(rng.normal())
        self.w2 = float(rng.normal())
        self.w3 = float(rng.normal())
        self.w4 = float(rng.normal())
        self.w5 = float(rng.normal())
        self.w6 = float(rng.normal())

        # 随机初始化 3 个偏置项
        self.b1 = float(rng.normal())
        self.b2 = float(rng.normal())
        self.b3 = float(rng.normal())

    def feedforward(self, x: np.ndarray) -> float:
        """前向传播计算最终预测概率。"""
        h1 = float(sigmoid(self.w1 * x[0] + self.w2 * x[1] + self.b1))
        h2 = float(sigmoid(self.w3 * x[0] + self.w4 * x[1] + self.b2))
        o1 = float(sigmoid(self.w5 * h1 + self.w6 * h2 + self.b3))
        return o1

    def train(
        self,
        data: np.ndarray,
        all_y_trues: np.ndarray,
        learn_rate: float = 0.1,
        epochs: int = 1000,
    ) -> None:
        """使用随机梯度下降（逐样本更新）训练神经网络。"""
        for epoch in range(epochs):
            for x, y_true in zip(data, all_y_trues):
                # 1. 前向传播（保留线性加权结果 sum_*，供后面求导使用）
                sum_h1 = self.w1 * x[0] + self.w2 * x[1] + self.b1
                h1 = float(sigmoid(sum_h1))

                sum_h2 = self.w3 * x[0] + self.w4 * x[1] + self.b2
                h2 = float(sigmoid(sum_h2))

                sum_o1 = self.w5 * h1 + self.w6 * h2 + self.b3
                o1 = float(sigmoid(sum_o1))
                y_pred = o1

                # 2. 反向传播（利用链式法则计算每个参数对误差的影响）
                d_l_d_ypred = -2.0 * (y_true - y_pred)

                # 输出神经元 o1
                d_ypred_d_w5 = h1 * float(deriv_sigmoid(sum_o1))
                d_ypred_d_w6 = h2 * float(deriv_sigmoid(sum_o1))
                d_ypred_d_b3 = float(deriv_sigmoid(sum_o1))

                d_ypred_d_h1 = self.w5 * float(deriv_sigmoid(sum_o1))
                d_ypred_d_h2 = self.w6 * float(deriv_sigmoid(sum_o1))

                # 隐藏神经元 h1
                d_h1_d_w1 = x[0] * float(deriv_sigmoid(sum_h1))
                d_h1_d_w2 = x[1] * float(deriv_sigmoid(sum_h1))
                d_h1_d_b1 = float(deriv_sigmoid(sum_h1))

                # 隐藏神经元 h2
                d_h2_d_w3 = x[0] * float(deriv_sigmoid(sum_h2))
                d_h2_d_w4 = x[1] * float(deriv_sigmoid(sum_h2))
                d_h2_d_b2 = float(deriv_sigmoid(sum_h2))

                # 3. 沿着负梯度方向微调权重和偏置
                self.w1 -= learn_rate * d_l_d_ypred * d_ypred_d_h1 * d_h1_d_w1
                self.w2 -= learn_rate * d_l_d_ypred * d_ypred_d_h1 * d_h1_d_w2
                self.b1 -= learn_rate * d_l_d_ypred * d_ypred_d_h1 * d_h1_d_b1

                self.w3 -= learn_rate * d_l_d_ypred * d_ypred_d_h2 * d_h2_d_w3
                self.w4 -= learn_rate * d_l_d_ypred * d_ypred_d_h2 * d_h2_d_w4
                self.b2 -= learn_rate * d_l_d_ypred * d_ypred_d_h2 * d_h2_d_b2

                self.w5 -= learn_rate * d_l_d_ypred * d_ypred_d_w5
                self.w6 -= learn_rate * d_l_d_ypred * d_ypred_d_w6
                self.b3 -= learn_rate * d_l_d_ypred * d_ypred_d_b3

            if epoch % 100 == 0:
                y_preds = np.apply_along_axis(self.feedforward, 1, data)
                loss = mse_loss(all_y_trues, y_preds)
                print(f"第 {epoch:4d} 轮 | 均方误差 Loss = {loss:.4f}")


if __name__ == "__main__":
    # 特征已减去均值中心化：[体重 - 135(磅), 身高 - 66(英寸)]
    # 标签：1 代表男生，0 代表女生
    data = np.array([
        [-2, -1],   # Alice
        [25, 6],    # Bob
        [17, 4],    # Charlie
        [-15, -6],  # Diana
    ], dtype=float)
    all_y_trues = np.array([0, 1, 1, 0], dtype=float)

    network = OurNeuralNetwork()
    print("开始训练 2-2-1 神经网络…")
    network.train(data, all_y_trues)

    # 拿两个没出现在训练集里的新样本做测试
    emily = np.array([-7.0, -3.0])  # 128 磅, 63 英寸（女生）
    frank = np.array([20.0, 2.0])   # 155 磅, 68 英寸（男生）
    print("\n预测结果（越接近 0 越像女生，越接近 1 越像男生）：")
    print(f"  Emily: {network.feedforward(emily):.4f}")
    print(f"  Frank: {network.feedforward(frank):.4f}")
