#!/usr/bin/env python3
"""
德州扑克RL智能体主程序
提供训练、分析和可视化功能
"""

import argparse
import json
import sys
from pathlib import Path

from src.utils.trainer import PokerTrainer, create_default_training_config
from src.analysis.poker_analyzer import PokerAnalyzer, PokerVisualizer, create_sample_data
from src.core.poker_simulator import PokerSimulator
from src.models.rl_agent import AgentFactory

def train_agent(config_path: str = None):
    """训练智能体"""
    print("🎯 开始训练德州扑克RL智能体...")
    
    if config_path and Path(config_path).exists():
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
        print(f"✅ 已加载配置文件: {config_path}")
    else:
        config = create_default_training_config()
        print("ℹ️  使用默认配置")
    
    trainer = PokerTrainer(config)
    trainer.train()
    
    print("🎉 训练完成!")

def analyze_hands(data_path: str, output_dir: str = "analysis_output"):
    """分析手牌数据"""
    print(f"📊 开始分析手牌数据: {data_path}")
    
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    analyzer = PokerAnalyzer()
    visualizer = PokerVisualizer()
    
    # 加载数据
    if Path(data_path).exists():
        with open(data_path, 'r', encoding='utf-8') as f:
            hand_data = json.load(f)
    else:
        print("⚠️  数据文件不存在，使用示例数据")
        hand_data = create_sample_data()
    
    # 分析数据
    print("🔍 正在分析...")
    analysis_report = analyzer.analyze_hand_history(hand_data)
    
    # 保存分析报告
    report_path = output_path / "analysis_report.json"
    with open(report_path, 'w', encoding='utf-8') as f:
        json.dump(analysis_report, f, indent=2, ensure_ascii=False)
    
    # 生成可视化
    print("📈 生成可视化图表...")
    
    # 创建仪表板
    dashboard_path = output_path / "dashboard.html"
    visualizer.create_comprehensive_dashboard(analysis_report, str(dashboard_path))
    
    # 位置分析图
    if 'position_analysis' in analysis_report:
        visualizer.plot_position_analysis(
            analysis_report['position_analysis'],
            str(output_path / "position_analysis.png")
        )
    
    # 诈唬分析图
    if 'bluff_analysis' in analysis_report:
        visualizer.plot_bluff_analysis(
            analysis_report['bluff_analysis'],
            str(output_path / "bluff_analysis.png")
        )
    
    # 生成文字报告
    text_report = visualizer.create_summary_report(analysis_report)
    with open(output_path / "summary_report.md", 'w', encoding='utf-8') as f:
        f.write(text_report)
    
    print(f"✅ 分析完成! 结果保存在: {output_path}")
    print(f"📊 仪表板: {dashboard_path}")

def simulate_game(num_games: int = 10, output_path: str = "simulated_games.json"):
    """模拟游戏生成数据"""
    print(f"🎮 模拟 {num_games} 局游戏...")
    
    simulator = PokerSimulator()
    training_data = simulator.generate_training_data(num_games)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(training_data, f, indent=2, ensure_ascii=False)
    
    print(f"✅ 模拟完成! 数据保存在: {output_path}")

def demo():
    """运行演示"""
    print("🚀 德州扑克RL智能体演示")
    print("=" * 50)
    
    # 1. 生成示例数据
    print("\n1️⃣ 生成示例数据...")
    sample_data = create_sample_data()
    
    # 2. 分析数据
    print("\n2️⃣ 分析手牌数据...")
    analyzer = PokerAnalyzer()
    analysis_report = analyzer.analyze_hand_history(sample_data)
    
    # 3. 显示结果
    print("\n3️⃣ 分析结果:")
    summary = analysis_report.get('summary', {})
    print(f"   总手数: {summary.get('total_hands', 0)}")
    print(f"   胜率: {summary.get('win_rate', 0):.2%}")
    print(f"   总盈利: {summary.get('total_profit', 0):.2f}")
    print(f"   ROI: {summary.get('roi', 0):.2%}")
    
    # 4. 诈唬分析
    if 'bluff_analysis' in analysis_report:
        bluff_data = analysis_report['bluff_analysis']
        print(f"\n🎭 诈唬分析:")
        print(f"   诈唬频率: {bluff_data['overall_bluff_frequency']:.2%}")
        print(f"   成功率: {bluff_data['overall_success_rate']:.2%}")
    
    # 5. 位置分析
    if 'position_analysis' in analysis_report:
        print(f"\n📍 位置表现:")
        pos_data = analysis_report['position_analysis']
        for position, data in pos_data.items():
            print(f"   {position}: 胜率 {data['win_rate']:.2%}, 平均盈利 {data['avg_profit']:.2f}")
    
    print("\n🎉 演示完成!")

def main():
    parser = argparse.ArgumentParser(description="德州扑克RL智能体")
    subparsers = parser.add_subparsers(dest='command', help='可用命令')
    
    # 训练命令
    train_parser = subparsers.add_parser('train', help='训练智能体')
    train_parser.add_argument('--config', type=str, help='配置文件路径')
    
    # 分析命令
    analyze_parser = subparsers.add_parser('analyze', help='分析手牌数据')
    analyze_parser.add_argument('--data', type=str, required=True, help='手牌数据文件路径')
    analyze_parser.add_argument('--output', type=str, default='analysis_output', help='输出目录')
    
    # 模拟命令
    simulate_parser = subparsers.add_parser('simulate', help='模拟游戏生成数据')
    simulate_parser.add_argument('--num_games', type=int, default=10, help='模拟游戏数量')
    simulate_parser.add_argument('--output', type=str, default='simulated_games.json', help='输出文件路径')
    
    # 演示命令
    demo_parser = subparsers.add_parser('demo', help='运行演示')
    
    args = parser.parse_args()
    
    try:
        if args.command == 'train':
            train_agent(args.config)
        elif args.command == 'analyze':
            analyze_hands(args.data, args.output)
        elif args.command == 'simulate':
            simulate_game(args.num_games, args.output)
        elif args.command == 'demo':
            demo()
        else:
            parser.print_help()
    except KeyboardInterrupt:
        print("\n❌ 操作被用户中断")
        sys.exit(1)
    except Exception as e:
        print(f"❌ 错误: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()