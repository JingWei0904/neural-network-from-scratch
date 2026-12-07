# -*- coding: utf-8 -*-
"""
第 1 关：认识神经网络的最小积木 —— 单个神经元
运行方式：python step1_neuron.py
"""

import numpy as np


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    """Sigmoid 激活函数：把任意实数压缩到 (0, 1) 之间，常用来表示概率。"""
    return 1.0 / (1.0 + np.exp(-x))


class Neuron:
    """一个最简单的神经元：计算 y = sigmoid(w · x + b)。"""

    def __init__(self, weights: np.ndarray, bias: float) -> None:
        self.weights = weights
        self.bias = bias

    def feedforward(self, inputs: np.ndarray) -> float:
        """前向传播：把输入和权重做点积，加上偏置，再过激活函数。"""
        total = float(np.dot(self.weights, inputs) + self.bias)
        return float(sigmoid(total))


if __name__ == "__main__":
    # 假设权重为 [0, 1]，偏置为 4
    weights = np.array([0.0, 1.0])
    bias = 4.0
    n = Neuron(weights, bias)

    x = np.array([2.0, 3.0])
    output = n.feedforward(x)

    print("输入向量 x:", x)
    print("神经元计算：sigmoid(0*2 + 1*3 + 4) = sigmoid(7)")
    print(f"神经元输出: {output:.6f}")
    print("\n小实验：试着把 bias 改成 -5.0 再运行一次，看看输出会怎么变！")
