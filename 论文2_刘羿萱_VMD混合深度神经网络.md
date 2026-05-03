# 论文2：基于变分模态分解和混合深度神经网络的短期电价预测
**作者**: 刘羿萱 | **核心**: VMD分解 + CNN-LSTM-Attention混合架构

---

## 核心方法论

### 整体框架："分解-预测-集成"

```
原始电价信号 → VMD分解 → 多个IMF分量 → 分别预测 → 集成输出
```

**关键步骤：**
1. **VMD (变分模态分解)** - 将复杂电价信号分解为多个本征模态函数(IMF)
2. **分别建模** - 对每个IMF分量使用深度神经网络单独预测
3. **集成输出** - 将各分量预测结果加权求和得到最终预测

### VMD分解原理
VMD是一种**非递归的信号分解方法**，可以将信号分解为K个具有不同中心频率的本征模态分量。

**优势相比EMD：**
- 更好的噪声鲁棒性
- 避免模态混叠问题
- 理论基础更完善

---

## 关键公式

### VMD变分问题构建
$$\min_{\{u_k\}, \{\omega_k\}} \left\{ \sum_k \left\| \partial_t \left[ \left( \delta(t) + \frac{j}{\pi t} \right) * u_k(t) \right] e^{-j\omega_k t} \right\|_2^2 \right\} \quad \text{s.t.} \sum_k u_k = f(t)$$

其中：
- $u_k$ = 第k个IMF分量
- $\omega_k$ = 第k个中心频率
- $f(t)$ = 原始信号（电价）

### 拉格朗日乘数法求解
$$\mathcal{L}(\{u_k\}, \{\omega_k\}, \lambda) = \alpha \sum_k \left\| \partial_t u_k^+ \cdot e^{-j\omega_k t} \right\|_2^2 + \langle f(t) - \sum_k u_k(t), \lambda(t) \rangle + \frac{\alpha}{2} \left\| f(t) - \sum_k u_k(t) \right\|_2^2$$

### 频域更新公式
$$u_k^{n+1}(\omega) = \frac{f(\omega) - \sum_{i \neq k} u_i(\omega) + \frac{\lambda(\omega)}{2}}{1 + 2\alpha(\omega - \omega_k)^2}$$

$$\omega_k^{n+1} = \frac{\int_0^\infty \omega |u_k(\omega)|^2 d\omega}{\int_0^\infty |u_k(\omega)|^2 d\omega}$$

---

## 混合深度神经网络架构

| 层级 | 功能 | 作用 |
|------|------|------|
| **CNN卷积层** | 局部特征提取 | 捕捉空间局部相关性 |
| **LSTM层** | 时序建模 | 捕捉长期依赖关系 |
| **Attention层** | 特征加权 | 聚焦重要特征/时间点 |
| **全连接层** | 输出映射 | 产生最终预测值 |

### 模型输入特征（与比赛匹配）
```python
features = [
    'system_load_forecast',   # 系统负荷预测
    'wind_power_forecast',    # 风电预测
    'solar_power_forecast',   # 光伏预测
    'tie_line_forecast',      # 联络线预测
    'historical_price',       # 历史电价
    'hour',                  # 小时标识 (0-23)
    'day_of_week',           # 星期标识 (0-6)
]
```

---

## 比赛可借鉴要点

| 技术 | 论文建议 | 比赛应用建议 |
|------|----------|--------------|
| **信号分解** | VMD分解电价序列 | 可尝试VMD/EMD/小波分解 |
| **分而治之** | 每个IMF单独建模 | 对不同频率成分分开预测 |
| **混合网络** | CNN+LSTM+Attention | 捕捉空间+时序+注意力模式 |
| **特征工程** | 气象+负荷+价格组合 | 用足所有给定特征 |

### 推荐模型配置
```python
model_config = {
    'vmd_k': 5,                    # IMF分量数（5-7）
    'cnn_filters': 64,             # CNN滤波器数
    'lstm_units': 128,             # LSTM单元数
    'attention_units': 64,         # Attention维度
    'window_size': 96,             # 滑动窗口（24小时）
    'batch_size': 32,
    'epochs': 100,
    'learning_rate': 0.001
}
```

---

## 论文创新点

1. **VMD信号分解** - 有效捕捉电价的多频率特性
2. **混合深度架构** - 融合CNN空间特征、LSTM时序依赖、Attention动态权重
3. **分而治之策略** - 分解后分别预测，提高精度和鲁棒性
4. **端到端学习** - 从原始特征到预测值的全自动流程