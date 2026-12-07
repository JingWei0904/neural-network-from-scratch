# 从零手搓一个神经网络（Python + NumPy 实战练习）

本项目参考 GitHub 榜首仓库 `codecrafters-io/build-your-own-x` 收录的经典教程《Implement a Neural Network from Scratch》，专门为 Python 初学进阶设计为 **3 个循序渐进的关卡**，不到 100 行代码带你彻底看懂神经网络的“前向传播”和“反向传播”。

## 原理图解（一图看懂单个神经元）

![单个神经元前向传播原理图](./neuron_diagram.png)

> 可运行 `python make_diagram.py` 重新生成该图解。

## 环境要求

- Python 3.8+（本机已就绪：Python 3.12）
- `numpy`（本机已就绪）

## 闯关顺序

### 第 1 关：认识单个神经元（[step1_neuron.py](./step1_neuron.py)）
运行命令：
```powershell
python step1_neuron.py
```
你会看到一个只有 10 多行的神经元如何把两个输入（比如身高、体重）乘上权重、加上偏置，再通过 Sigmoid 函数变成 `0 ~ 1` 之间的概率值。

### 第 2 关：动手补全核心训练逻辑（[step2_practice.py](./step2_practice.py)）
打开文件，根据里面的中文注释和提示，自己动手补全 **3 处核心 `TODO`**：
1. 实现 Sigmoid 导数 `deriv_sigmoid(x)`；
2. 实现均方误差损失函数 `mse_loss(y_true, y_pred)`；
3. 补全输出层权重 `w5` 的梯度下降更新公式。

填好后运行检查：
```powershell
python step2_practice.py
```
内置自动检查会告诉你每一步是否算对，全部通过后就能看到自己亲手训练出来的神经网络预测结果！

### 第 3 关：对照完整参考版（[step3_solution.py](./step3_solution.py)）
如果第 2 关暂时卡住了，可以先运行或对照完整版代码：
```powershell
python step3_solution.py
```
你会亲眼看到训练损失（Loss）从一开始的 `0.2+` 一路降到接近 `0.003`，原本随机乱猜的网络慢慢学会准确区分样本。

## 进阶小挑战（可选）
跑通第 3 关后，可以试着在 `step3_solution.py` 里改改看：
1. 把学习率 `learn_rate` 从 `0.1` 改成 `0.01` 或 `1.0`，观察 Loss 下降速度有什么变化；
2. 把训练轮数 `epochs` 从 `1000` 改成 `200` 或 `3000`，看看预测概率会更准还是差不多；
3. 再自己编两组新样本加到 `data` 里，重新训练测试效果。
