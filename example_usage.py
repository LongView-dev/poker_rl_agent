#!/usr/bin/env python3
"""
德州扑克RL智能体使用示例
展示如何使用各个组件进行训练和分析
"""

import json
from pathlib import Path

# 导入核心组件
from src.core.card import Card, Rank, Suit
from src.core.game_state import GameState, Player, PlayerAction, Position, Action, GamePhase
from src.core.poker_simulator import PokerSimulator
from src.features.feature_extractor import FeatureExtractor
from src.analysis.equity_calculator import EquityCalculator
from src.analysis.bluff_detector import BluffDetector
from src.analysis.poker_analyzer import PokerAnalyzer, PokerVisualizer
from src.models.rl_agent import AgentFactory
from src.utils.trainer import PokerTrainer, create_default_training_config

def example_basic_usage():
    """基础使用示例"""
    print("=== 基础使用示例 ===")
    
    # 1. 创建扑克牌
    print("\n1. 创建扑克牌:")
    hole_cards = [
        Card(Rank.ACE, Suit.SPADES),    # As
        Card(Rank.KING, Suit.HEARTS)    # Kh
    ]
    community_cards = [
        Card(Rank.ACE, Suit.DIAMONDS),  # Ad
        Card(Rank.KING, Suit.CLUBS),    # Kc
        Card(Rank.QUEEN, Suit.SPADES)   # Qs
    ]
    
    print(f"底牌: {[str(card) for card in hole_cards]}")
    print(f"公共牌: {[str(card) for card in community_cards]}")
    
    # 2. 计算胜率
    print("\n2. 计算胜率:")
    equity_calc = EquityCalculator()
    equity_result = equity_calc.calculate_equity(hole_cards, community_cards, num_opponents=2)
    print(f"胜率: {equity_result['equity']:.2%}")
    print(f"获胜概率: {equity_result['win_rate']:.2%}")
    
    # 3. 特征提取
    print("\n3. 特征提取:")
    # 创建简单的游戏状态
    players = [
        Player(0, Position.BUTTON, 100.0, hole_cards),
        Player(1, Position.SMALL_BLIND, 95.0),
        Player(2, Position.BIG_BLIND, 90.0)
    ]
    
    game_state = GameState(
        hand_id="example_hand",
        small_blind=1.0,
        big_blind=2.0,
        players=players,
        community_cards=community_cards,
        pot_size=10.0,
        current_phase=GamePhase.FLOP
    )
    
    feature_extractor = FeatureExtractor()
    features = feature_extractor.extract_features(game_state, player_id=0)
    print(f"特征向量维度: {len(features)}")
    print(f"前10个特征: {features[:10]}")

def example_bluff_detection():
    """诈唬检测示例"""
    print("\n=== 诈唬检测示例 ===")
    
    # 创建一个可能的诈唬场景
    players = [
        Player(0, Position.BUTTON, 80.0, [Card(Rank.SEVEN, Suit.HEARTS), Card(Rank.TWO, Suit.CLUBS)]),
        Player(1, Position.BIG_BLIND, 95.0)
    ]
    
    community_cards = [
        Card(Rank.ACE, Suit.SPADES),
        Card(Rank.KING, Suit.DIAMONDS),
        Card(Rank.QUEEN, Suit.HEARTS)
    ]
    
    # 大额下注行动
    bluff_action = PlayerAction(
        player_id=0,
        action=Action.BET,
        amount=30.0,  # 3倍底池下注
        position=Position.BUTTON
    )
    
    game_state = GameState(
        hand_id="bluff_example",
        small_blind=1.0,
        big_blind=2.0,
        players=players,
        community_cards=community_cards,
        pot_size=10.0,
        current_phase=GamePhase.FLOP,
        action_history=[bluff_action]
    )
    
    # 分析诈唬
    bluff_detector = BluffDetector()
    bluff_analysis = bluff_detector.analyze_action_for_bluff(game_state, bluff_action)
    
    print(f"诈唬概率: {bluff_analysis.bluff_probability:.2%}")
    print(f"分析推理: {bluff_analysis.reasoning}")
    print("\n主要指标:")
    for indicator in bluff_analysis.indicators:
        if indicator.score > 0.2:  # 只显示重要指标
            print(f"  {indicator.indicator_name}: {indicator.score:.2f} (置信度: {indicator.confidence:.2f})")

def example_simulation():
    """模拟游戏示例"""
    print("\n=== 游戏模拟示例 ===")
    
    simulator = PokerSimulator(num_players=4)
    
    # 模拟单局游戏
    initial_stacks = [100.0, 100.0, 100.0, 100.0]
    game_state = simulator.simulate_hand(initial_stacks)
    
    print(f"手牌ID: {game_state.hand_id}")
    print(f"底池大小: {game_state.pot_size}")
    print(f"游戏阶段: {game_state.current_phase.value}")
    print(f"行动历史: {len(game_state.action_history)} 个行动")
    
    # 显示活跃玩家
    active_players = game_state.get_active_players()
    print(f"活跃玩家: {len(active_players)}")
    for player in active_players:
        print(f"  玩家{player.player_id}: {player.stack_size:.1f} 筹码, 位置: {player.position.value}")

def example_agent_training():
    """智能体训练示例"""
    print("\n=== 智能体训练示例 ===")
    
    # 创建训练配置
    config = {
        'num_episodes': 50,  # 演示用较少回合
        'save_freq': 25,
        'eval_freq': 10,
        'save_dir': 'demo_checkpoints',
        'num_opponents': 3,
        'initial_stack_size': 100,
        
        'agent': {
            'type': 'ppo',
            'network': {
                'input_dim': 50,
                'hidden_dims': [128, 64],  # 演示用较小网络
                'action_dim': 6
            },
            'learning_rate': 1e-3,
            'gamma': 0.99
        },
        
        'simulator': {
            'num_players': 4,
            'small_blind': 1.0,
            'big_blind': 2.0
        }
    }
    
    print("开始训练...")
    trainer = PokerTrainer(config)
    
    # 运行几个训练回合作为演示
    print("训练中... (这是演示，实际训练需要更多回合)")
    
    # 这里我们不运行完整训练，只是展示如何设置
    print("训练配置已设置完成")
    print(f"智能体类型: {config['agent']['type']}")
    print(f"网络结构: {config['agent']['network']}")

def example_analysis():
    """复盘分析示例"""
    print("\n=== 复盘分析示例 ===")
    
    # 创建示例手牌数据
    from src.analysis.poker_analyzer import create_sample_data
    
    sample_data = create_sample_data()
    print(f"生成了 {len(sample_data)} 手示例数据")
    
    # 分析数据
    analyzer = PokerAnalyzer()
    analysis_report = analyzer.analyze_hand_history(sample_data)
    
    # 显示分析结果
    summary = analysis_report.get('summary', {})
    print(f"\n分析结果:")
    print(f"  总手数: {summary.get('total_hands', 0)}")
    print(f"  胜率: {summary.get('win_rate', 0):.2%}")
    print(f"  总盈利: {summary.get('total_profit', 0):.2f}")
    print(f"  平均每手盈利: {summary.get('average_profit_per_hand', 0):.2f}")
    print(f"  ROI: {summary.get('roi', 0):.2%}")
    
    # 位置分析
    if 'position_analysis' in analysis_report:
        print(f"\n位置表现:")
        pos_data = analysis_report['position_analysis']
        for position, data in pos_data.items():
            print(f"  {position}: 胜率 {data['win_rate']:.2%}, 盈利 {data['avg_profit']:.2f}")
    
    # 诈唬分析
    if 'bluff_analysis' in analysis_report:
        bluff_data = analysis_report['bluff_analysis']
        print(f"\n诈唬统计:")
        print(f"  诈唬频率: {bluff_data['overall_bluff_frequency']:.2%}")
        print(f"  成功率: {bluff_data['overall_success_rate']:.2%}")

def example_complete_workflow():
    """完整工作流程示例"""
    print("\n=== 完整工作流程示例 ===")
    
    # 1. 生成训练数据
    print("1. 生成训练数据...")
    simulator = PokerSimulator()
    training_data = simulator.generate_training_data(num_hands=20)
    
    # 保存数据
    data_file = "example_training_data.json"
    with open(data_file, 'w') as f:
        json.dump(training_data, f, indent=2)
    print(f"   保存了 {len(training_data)} 手训练数据到 {data_file}")
    
    # 2. 分析数据
    print("\n2. 分析训练数据...")
    analyzer = PokerAnalyzer()
    analysis_report = analyzer.analyze_hand_history(training_data)
    
    # 3. 可视化
    print("\n3. 生成可视化报告...")
    visualizer = PokerVisualizer()
    
    # 创建输出目录
    output_dir = Path("example_output")
    output_dir.mkdir(exist_ok=True)
    
    # 生成仪表板
    dashboard_file = output_dir / "dashboard.html"
    visualizer.create_comprehensive_dashboard(analysis_report, str(dashboard_file))
    print(f"   仪表板已保存到: {dashboard_file}")
    
    # 生成文字报告
    text_report = visualizer.create_summary_report(analysis_report)
    report_file = output_dir / "analysis_report.md"
    with open(report_file, 'w', encoding='utf-8') as f:
        f.write(text_report)
    print(f"   分析报告已保存到: {report_file}")
    
    print("\n✅ 完整工作流程演示完成!")

def main():
    """主函数 - 运行所有示例"""
    print("🎯 德州扑克RL智能体使用示例")
    print("=" * 60)
    
    try:
        example_basic_usage()
        example_bluff_detection()
        example_simulation()
        example_agent_training()
        example_analysis()
        example_complete_workflow()
        
        print("\n" + "=" * 60)
        print("🎉 所有示例运行完成!")
        print("\n📚 更多使用方法:")
        print("   python main.py demo          # 运行演示")
        print("   python main.py simulate      # 模拟游戏")
        print("   python main.py analyze       # 分析数据")
        print("   python main.py train         # 训练智能体")
        
    except Exception as e:
        print(f"❌ 示例运行出错: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()