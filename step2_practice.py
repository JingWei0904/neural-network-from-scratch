# -*- coding: utf-8 -*-
"""
第 2 关：动手实战练习 —— 补全 3 处 TODO，跑通你自己的神经网络！
运行方式：python step2_practice.py
"""

import numpy as np


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    """Sigmoid 激活函数：f(x) = 1 / (1 + e^(-x))。"""
    return 1.0 / (1.0 + np.exp(-x))


def deriv_sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    """
    TODO 1：请补全 Sigmoid 函数的导数！
    数学提示：若 fx = sigmoid(x)，那么它的导数正好等于 fx * (1 - fx)。
    """
    fx = sigmoid(x)
    # 请把下面这一行改成正确的返回表达式，完成后删掉 pass
    return 0.0  # <-- 在这里修改！


def mse_loss(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    TODO 2：请补全均方误差（MSE）损失函数！
    数学提示：先算 (y_true - y_pred) 的平方，再用 np.mean(...) 求平均值。
    """
    # 请把下面这一行改成正确的返回表达式
    return 0.0  # <-- 在这里修改！


class PracticeNeuralNetwork:
    """2 输入 -> 2 隐藏神经元 -> 1 输出神经元的迷你网络。"""

    def __init__(self, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.w1 = float(rng.normal())
        self.w2 = float(rng.normal())
        self.w3 = float(rng.normal())
        self.w4 = float(rng.normal())
        self.w5 = float(rng.normal())
        self.w6 = float(rng.normal())

        self.b1 = float(rng.normal())
        self.b2 = float(rng.normal())
        self.b3 = float(rng.normal())

    def feedforward(self, x: np.ndarray) -> float:
        h1 = float(sigmoid(self.w1 * x[0] + self.w2 * x[1] + self.b1))
        h2 = float(sigmoid(self.w3 * x[0] + self.w4 * x[1] + self.b2))
        o1 = float(sigmoid(self.w5 * h1 + self.w6 * h2 + self.b3))
        return o1

    def train(self, data: np.ndarray, all_y_trues: np.ndarray) -> None:
        learn_rate = 0.1
        epochs = 1000

        for epoch in range(epochs):
            for x, y_true in zip(data, all_y_trues):
                # --- 前向传播 ---
                sum_h1 = self.w1 * x[0] + self.w2 * x[1] + self.b1
                h1 = float(sigmoid(sum_h1))

                sum_h2 = self.w3 * x[0] + self.w4 * x[1] + self.b2
                h2 = float(sigmoid(sum_h2))

                sum_o1 = self.w5 * h1 + self.w6 * h2 + self.b3
                o1 = float(sigmoid(sum_o1))
                y_pred = o1

                # --- 反向传播（链式法则求偏导） ---
                d_l_d_ypred = -2.0 * (y_true - y_pred)

                # 输出神经元 o1 的偏导
                d_ypred_d_w5 = h1 * float(deriv_sigmoid(sum_o1))
                d_ypred_d_w6 = h2 * float(deriv_sigmoid(sum_o1))
                d_ypred_d_b3 = float(deriv_sigmoid(sum_o1))

                d_ypred_d_h1 = self.w5 * float(deriv_sigmoid(sum_o1))
                d_ypred_d_h2 = self.w6 * float(deriv_sigmoid(sum_o1))

                # 隐藏神经元 h1 的偏导
                d_h1_d_w1 = x[0] * float(deriv_sigmoid(sum_h1))
                d_h1_d_w2 = x[1] * float(deriv_sigmoid(sum_h1))
                d_h1_d_b1 = float(deriv_sigmoid(sum_h1))

                # 隐藏神经元 h2 的偏导
                d_h2_d_w3 = x[0] * float(deriv_sigmoid(sum_h2))
                d_h2_d_w4 = x[1] * float(deriv_sigmoid(sum_h2))
                d_h2_d_b2 = float(deriv_sigmoid(sum_h2))

                # --- 梯度下降更新参数 ---
                # 隐藏层 h1
                self.w1 -= learn_rate * d_l_d_ypred * d_ypred_d_h1 * d_h1_d_w1
                self.w2 -= learn_rate * d_l_d_ypred * d_ypred_d_h1 * d_h1_d_w2
                self.b1 -= learn_rate * d_l_d_ypred * d_ypred_d_h1 * d_h1_d_b1

                # 隐藏层 h2
                self.w3 -= learn_rate * d_l_d_ypred * d_ypred_d_h2 * d_h2_d_w3
                self.w4 -= learn_rate * d_l_d_ypred * d_ypred_d_h2 * d_h2_d_w4
                self.b2 -= learn_rate * d_l_d_ypred * d_ypred_d_h2 * d_h2_d_b2

                # 输出层 o1
                # TODO 3：请仿照下面 w6 的写法，补全 w5 的梯度下降更新语句！
                # 提示：self.w5 -= learn_rate * d_l_d_ypred * ...
                self.w5 -= 0.0  # <-- 在这里修改！
                self.w6 -= learn_rate * d_l_d_ypred * d_ypred_d_w6
                self.b3 -= learn_rate * d_l_d_ypred * d_ypred_d_b3

            if epoch % 200 == 0:
                y_preds = np.apply_along_axis(self.feedforward, 1, data)
                loss = mse_loss(all_y_trues, y_preds)
                print(f"第 {epoch:4d} 轮 | 均方误差 Loss = {loss:.4f}")


def verify_todos() -> bool:
    """自动检查 3 处 TODO 是否填写正确。"""
    ok = True
    if abs(float(deriv_sigmoid(0.0)) - 0.25) > 1e-6:
        print("[提示] TODO 1 还没填对哦：deriv_sigmoid(0) 应该等于 0.25。")
        ok = False
    test_loss = mse_loss(np.array([1.0, 0.0]), np.array([0.0, 0.0]))
    if abs(float(test_loss) - 0.5) > 1e-6:
        print("[提示] TODO 2 还没填对哦：mse_loss([1, 0], [0, 0]) 应该等于 0.5。")
        ok = False
    return ok


if __name__ == "__main__":
    if not verify_todos():
        print("\n先去改好上面的 TODO，再运行一次试试看～（卡住了也可对照 step3_solution.py）")
        raise SystemExit(1)

    # 样本特征：[体重 - 135(磅), 身高 - 66(英寸)]；标签：1 表示男，0 表示女
    data = np.array([
        [-2, -1],   # 样本 A
        [25, 6],    # 样本 B
        [17, 4],    # 样本 C
        [-15, -6],  # 样本 D
    ], dtype=float)
    all_y_trues = np.array([0, 1, 1, 0], dtype=float)

    net = PracticeNeuralNetwork()
    net.train(data, all_y_trues)

    sample_female = np.array([-7.0, -3.0])
    sample_male = np.array([20.0, 2.0])
    p_f = net.feedforward(sample_female)
    p_m = net.feedforward(sample_male)
    print(f"\n训练完成！测试结果：")
    print(f"  女生测试样本预测值（越接近 0 越好）: {p_f:.4f}")
    print(f"  男生测试样本预测值（越接近 1 越好）: {p_m:.4f}")
    if p_f < 0.2 and p_m > 0.8:
        print("\n恭喜！3 处 TODO 全部通过，你已经亲手搓出一个会学习的神经网络啦！")
    else:
        print("\n[提示] 预测效果还没收敛，检查一下 TODO 3 的 w5 更新公式是不是忘了改哦～")
