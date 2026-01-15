# 德州扑克强化学习智能体

一个基于强化学习的德州扑克分析系统，能够分析复盘数据并识别最优策略。

## 功能特点

- 复盘数据分析
- 诈唬时机识别
- 胜率计算
- 策略优化建议

## 安装依赖

```bash
pip install -r requirements.txt
```

## 使用方法

```python
from poker_rl_agent.analyzer import PokerAnalyzer

analyzer = PokerAnalyzer()
analyzer.load_hand_history("sample_hands.json")
analysis = analyzer.analyze()
```

## 项目结构

```
poker_rl_agent/
├── src/
│   ├── core/           # 核心游戏逻辑
│   ├── features/       # 特征提取
│   ├── models/         # RL模型
│   ├── analysis/       # 分析工具
│   └── utils/          # 工具函数
├── data/               # 数据文件
├── configs/            # 配置文件
└── tests/              # 测试文件
```