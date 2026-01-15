import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
from dataclasses import dataclass
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from ..core.game_state import GameState, Action, GamePhase, Position
from ..core.card import Card
from .equity_calculator import EquityCalculator
from .bluff_detector import BluffDetector, BluffAnalysis
from ..features.hand_evaluator import HandEvaluator

@dataclass
class HandAnalysis:
    """单手牌分析结果"""
    hand_id: str
    player_id: int
    final_result: str  # 'win', 'loss', 'tie'
    profit_loss: float
    hand_strength: float
    position: str
    actions_taken: List[str]
    bluff_attempts: int
    successful_bluffs: int
    equity_at_showdown: float
    key_decisions: List[Dict[str, Any]]

class PokerAnalyzer:
    """德州扑克复盘分析器"""
    
    def __init__(self):
        self.equity_calculator = EquityCalculator()
        self.bluff_detector = BluffDetector()
        self.hand_evaluator = HandEvaluator()
        
    def analyze_hand_history(self, hand_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        分析手牌历史数据
        Args:
            hand_data: 手牌数据列表，每个元素为一手牌的完整信息
        Returns:
            分析结果字典
        """
        analyses = []
        
        for hand_dict in hand_data:
            try:
                game_state = GameState.from_dict(hand_dict)
                hand_analysis = self.analyze_single_hand(game_state)
                analyses.append(hand_analysis)
            except Exception as e:
                print(f"分析手牌 {hand_dict.get('hand_id', 'unknown')} 时出错: {e}")
                continue
        
        # 生成综合分析报告
        return self.generate_comprehensive_report(analyses)
    
    def analyze_single_hand(self, game_state: GameState, target_player_id: int = 0) -> HandAnalysis:
        """分析单手牌"""
        player = game_state.get_player_by_id(target_player_id)
        if not player:
            raise ValueError(f"找不到玩家 {target_player_id}")
        
        # 分析玩家行动
        player_actions = [a for a in game_state.action_history if a.player_id == target_player_id]
        actions_taken = [a.action.value for a in player_actions]
        
        # 计算盈亏
        initial_stack = 100  # 假设初始筹码
        profit_loss = player.stack_size - initial_stack
        
        # 确定结果
        if profit_loss > 0:
            result = 'win'
        elif profit_loss < 0:
            result = 'loss'
        else:
            result = 'tie'
        
        # 计算手牌强度
        hand_strength = 0.0
        if player.hole_cards and len(game_state.community_cards) >= 3:
            all_cards = player.hole_cards + game_state.community_cards
            hand_strength = self.hand_evaluator.get_hand_strength_normalized(all_cards)
        
        # 分析诈唬
        bluff_attempts = 0
        successful_bluffs = 0
        
        for action in player_actions:
            if action.action in [Action.BET, Action.RAISE]:
                bluff_analysis = self.bluff_detector.analyze_action_for_bluff(game_state, action)
                if bluff_analysis.bluff_probability > 0.6:
                    bluff_attempts += 1
                    # 简化的成功判断
                    if self._check_bluff_success(game_state, action):
                        successful_bluffs += 1
        
        # 计算胜率
        equity_at_showdown = 0.0
        if player.hole_cards:
            equity_result = self.equity_calculator.calculate_equity(
                player.hole_cards, 
                game_state.community_cards,
                num_opponents=len(game_state.get_active_players()) - 1
            )
            equity_at_showdown = equity_result.get('equity', 0.0)
        
        # 识别关键决策点
        key_decisions = self._identify_key_decisions(game_state, target_player_id)
        
        return HandAnalysis(
            hand_id=game_state.hand_id,
            player_id=target_player_id,
            final_result=result,
            profit_loss=profit_loss,
            hand_strength=hand_strength,
            position=player.position.value,
            actions_taken=actions_taken,
            bluff_attempts=bluff_attempts,
            successful_bluffs=successful_bluffs,
            equity_at_showdown=equity_at_showdown,
            key_decisions=key_decisions
        )
    
    def _check_bluff_success(self, game_state: GameState, action) -> bool:
        """检查诈唬是否成功（简化实现）"""
        # 简化逻辑：如果底池最终被赢得且没有摊牌，认为诈唬成功
        return len(game_state.get_active_players()) == 1
    
    def _identify_key_decisions(self, game_state: GameState, player_id: int) -> List[Dict[str, Any]]:
        """识别关键决策点"""
        key_decisions = []
        player_actions = [a for a in game_state.action_history if a.player_id == player_id]
        
        for action in player_actions:
            # 识别重要决策
            if action.action in [Action.BET, Action.RAISE, Action.FOLD]:
                if action.amount > game_state.big_blind * 3 or action.action == Action.FOLD:
                    decision = {
                        'phase': game_state.current_phase.value,
                        'action': action.action.value,
                        'amount': action.amount,
                        'pot_size': game_state.pot_size,
                        'position': action.position.value,
                        'decision_type': self._classify_decision(action, game_state)
                    }
                    key_decisions.append(decision)
        
        return key_decisions
    
    def _classify_decision(self, action, game_state: GameState) -> str:
        """分类决策类型"""
        if action.action == Action.FOLD:
            return 'fold_decision'
        elif action.amount > game_state.pot_size:
            return 'overbet'
        elif action.amount > game_state.pot_size * 0.8:
            return 'large_bet'
        elif action.amount < game_state.pot_size * 0.3:
            return 'small_bet'
        else:
            return 'standard_bet'
    
    def generate_comprehensive_report(self, analyses: List[HandAnalysis]) -> Dict[str, Any]:
        """生成综合分析报告"""
        if not analyses:
            return {"error": "没有可分析的数据"}
        
        # 基础统计
        total_hands = len(analyses)
        wins = len([a for a in analyses if a.final_result == 'win'])
        losses = len([a for a in analyses if a.final_result == 'loss'])
        
        total_profit = sum(a.profit_loss for a in analyses)
        win_rate = wins / total_hands if total_hands > 0 else 0
        
        # 位置分析
        position_stats = self._analyze_by_position(analyses)
        
        # 诈唬分析
        bluff_stats = self._analyze_bluffing_patterns(analyses)
        
        # 手牌强度分析
        hand_strength_stats = self._analyze_hand_strength_performance(analyses)
        
        # 决策质量分析
        decision_quality = self._analyze_decision_quality(analyses)
        
        return {
            'summary': {
                'total_hands': total_hands,
                'win_rate': win_rate,
                'total_profit': total_profit,
                'average_profit_per_hand': total_profit / total_hands,
                'roi': total_profit / (total_hands * 100),  # 假设初始筹码100
                'wins': wins,
                'losses': losses
            },
            'position_analysis': position_stats,
            'bluff_analysis': bluff_stats,
            'hand_strength_analysis': hand_strength_stats,
            'decision_quality': decision_quality,
            'detailed_hands': [vars(a) for a in analyses[:10]]  # 显示前10手详细信息
        }
    
    def _analyze_by_position(self, analyses: List[HandAnalysis]) -> Dict[str, Any]:
        """按位置分析"""
        position_data = {}
        
        for analysis in analyses:
            pos = analysis.position
            if pos not in position_data:
                position_data[pos] = {
                    'hands': 0,
                    'wins': 0,
                    'total_profit': 0.0,
                    'bluff_attempts': 0,
                    'successful_bluffs': 0
                }
            
            position_data[pos]['hands'] += 1
            if analysis.final_result == 'win':
                position_data[pos]['wins'] += 1
            position_data[pos]['total_profit'] += analysis.profit_loss
            position_data[pos]['bluff_attempts'] += analysis.bluff_attempts
            position_data[pos]['successful_bluffs'] += analysis.successful_bluffs
        
        # 计算统计指标
        for pos, data in position_data.items():
            data['win_rate'] = data['wins'] / data['hands'] if data['hands'] > 0 else 0
            data['avg_profit'] = data['total_profit'] / data['hands'] if data['hands'] > 0 else 0
            data['bluff_success_rate'] = (data['successful_bluffs'] / data['bluff_attempts'] 
                                        if data['bluff_attempts'] > 0 else 0)
        
        return position_data
    
    def _analyze_bluffing_patterns(self, analyses: List[HandAnalysis]) -> Dict[str, Any]:
        """分析诈唬模式"""
        total_bluff_attempts = sum(a.bluff_attempts for a in analyses)
        total_successful_bluffs = sum(a.successful_bluffs for a in analyses)
        
        bluff_frequency = total_bluff_attempts / len(analyses) if analyses else 0
        bluff_success_rate = (total_successful_bluffs / total_bluff_attempts 
                            if total_bluff_attempts > 0 else 0)
        
        # 按位置分析诈唬
        bluff_by_position = {}
        for analysis in analyses:
            pos = analysis.position
            if pos not in bluff_by_position:
                bluff_by_position[pos] = {'attempts': 0, 'successes': 0}
            
            bluff_by_position[pos]['attempts'] += analysis.bluff_attempts
            bluff_by_position[pos]['successes'] += analysis.successful_bluffs
        
        return {
            'overall_bluff_frequency': bluff_frequency,
            'overall_success_rate': bluff_success_rate,
            'total_attempts': total_bluff_attempts,
            'total_successes': total_successful_bluffs,
            'by_position': bluff_by_position
        }
    
    def _analyze_hand_strength_performance(self, analyses: List[HandAnalysis]) -> Dict[str, Any]:
        """分析不同手牌强度下的表现"""
        strength_buckets = {
            'weak': [],      # 0.0 - 0.3
            'medium': [],    # 0.3 - 0.6
            'strong': []     # 0.6 - 1.0
        }
        
        for analysis in analyses:
            strength = analysis.hand_strength
            if strength <= 0.3:
                bucket = 'weak'
            elif strength <= 0.6:
                bucket = 'medium'
            else:
                bucket = 'strong'
            
            strength_buckets[bucket].append(analysis)
        
        # 计算每个强度段的统计
        strength_stats = {}
        for bucket, bucket_analyses in strength_buckets.items():
            if bucket_analyses:
                wins = len([a for a in bucket_analyses if a.final_result == 'win'])
                total_profit = sum(a.profit_loss for a in bucket_analyses)
                
                strength_stats[bucket] = {
                    'hands': len(bucket_analyses),
                    'win_rate': wins / len(bucket_analyses),
                    'total_profit': total_profit,
                    'avg_profit': total_profit / len(bucket_analyses)
                }
            else:
                strength_stats[bucket] = {
                    'hands': 0,
                    'win_rate': 0,
                    'total_profit': 0,
                    'avg_profit': 0
                }
        
        return strength_stats
    
    def _analyze_decision_quality(self, analyses: List[HandAnalysis]) -> Dict[str, Any]:
        """分析决策质量"""
        all_decisions = []
        for analysis in analyses:
            all_decisions.extend(analysis.key_decisions)
        
        # 按决策类型统计
        decision_types = {}
        for decision in all_decisions:
            dec_type = decision['decision_type']
            if dec_type not in decision_types:
                decision_types[dec_type] = 0
            decision_types[dec_type] += 1
        
        # 计算各阶段决策分布
        phase_decisions = {}
        for decision in all_decisions:
            phase = decision['phase']
            if phase not in phase_decisions:
                phase_decisions[phase] = 0
            phase_decisions[phase] += 1
        
        return {
            'total_key_decisions': len(all_decisions),
            'decision_types': decision_types,
            'decisions_by_phase': phase_decisions,
            'avg_decisions_per_hand': len(all_decisions) / len(analyses) if analyses else 0
        }

class PokerVisualizer:
    """德州扑克数据可视化工具"""
    
    def __init__(self):
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
    
    def create_comprehensive_dashboard(self, analysis_report: Dict[str, Any], 
                                    save_path: Optional[str] = None) -> str:
        """创建综合分析仪表板"""
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=(
                '胜率趋势', '位置表现', 
                '诈唬分析', '手牌强度表现',
                '盈利分布', '决策质量'
            ),
            specs=[
                [{"type": "scatter"}, {"type": "bar"}],
                [{"type": "bar"}, {"type": "bar"}],
                [{"type": "histogram"}, {"type": "pie"}]
            ]
        )
        
        # 1. 位置表现
        if 'position_analysis' in analysis_report:
            pos_data = analysis_report['position_analysis']
            positions = list(pos_data.keys())
            win_rates = [pos_data[pos]['win_rate'] for pos in positions]
            
            fig.add_trace(
                go.Bar(x=positions, y=win_rates, name='胜率'),
                row=1, col=2
            )
        
        # 2. 诈唬分析
        if 'bluff_analysis' in analysis_report:
            bluff_data = analysis_report['bluff_analysis']
            
            fig.add_trace(
                go.Bar(
                    x=['诈唬频率', '成功率'],
                    y=[bluff_data['overall_bluff_frequency'], bluff_data['overall_success_rate']],
                    name='诈唬统计'
                ),
                row=2, col=1
            )
        
        # 3. 手牌强度表现
        if 'hand_strength_analysis' in analysis_report:
            strength_data = analysis_report['hand_strength_analysis']
            strengths = list(strength_data.keys())
            profits = [strength_data[s]['avg_profit'] for s in strengths]
            
            fig.add_trace(
                go.Bar(x=strengths, y=profits, name='平均盈利'),
                row=2, col=2
            )
        
        # 4. 决策质量饼图
        if 'decision_quality' in analysis_report:
            decision_data = analysis_report['decision_quality']
            decision_types = decision_data.get('decision_types', {})
            
            if decision_types:
                fig.add_trace(
                    go.Pie(
                        labels=list(decision_types.keys()),
                        values=list(decision_types.values()),
                        name="决策类型分布"
                    ),
                    row=3, col=2
                )
        
        # 更新布局
        fig.update_layout(
            height=1200,
            title_text="德州扑克复盘分析仪表板",
            showlegend=False
        )
        
        # 保存或返回HTML
        if save_path:
            fig.write_html(save_path)
            return save_path
        else:
            return fig.to_html()
    
    def plot_position_analysis(self, position_data: Dict[str, Any], 
                             save_path: Optional[str] = None):
        """绘制位置分析图"""
        positions = list(position_data.keys())
        win_rates = [position_data[pos]['win_rate'] for pos in positions]
        avg_profits = [position_data[pos]['avg_profit'] for pos in positions]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 胜率
        bars1 = ax1.bar(positions, win_rates, color='skyblue', alpha=0.8)
        ax1.set_title('各位置胜率', fontsize=14, fontweight='bold')
        ax1.set_ylabel('胜率')
        ax1.set_ylim(0, 1)
        
        # 添加数值标签
        for bar, rate in zip(bars1, win_rates):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{rate:.2%}', ha='center', va='bottom')
        
        # 平均盈利
        colors = ['red' if p < 0 else 'green' for p in avg_profits]
        bars2 = ax2.bar(positions, avg_profits, color=colors, alpha=0.8)
        ax2.set_title('各位置平均盈利', fontsize=14, fontweight='bold')
        ax2.set_ylabel('平均盈利')
        ax2.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        
        # 添加数值标签
        for bar, profit in zip(bars2, avg_profits):
            ax2.text(bar.get_x() + bar.get_width()/2, 
                    bar.get_height() + (0.5 if profit >= 0 else -1),
                    f'{profit:.1f}', ha='center', va='bottom' if profit >= 0 else 'top')
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_bluff_analysis(self, bluff_data: Dict[str, Any], 
                          save_path: Optional[str] = None):
        """绘制诈唬分析图"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # 总体诈唬统计
        metrics = ['诈唬频率', '成功率']
        values = [bluff_data['overall_bluff_frequency'], bluff_data['overall_success_rate']]
        
        bars = ax1.bar(metrics, values, color=['lightcoral', 'lightgreen'])
        ax1.set_title('总体诈唬统计', fontweight='bold')
        ax1.set_ylim(0, 1)
        
        for bar, value in zip(bars, values):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{value:.2%}', ha='center', va='bottom')
        
        # 按位置的诈唬分析
        if 'by_position' in bluff_data:
            pos_bluff = bluff_data['by_position']
            positions = list(pos_bluff.keys())
            attempts = [pos_bluff[pos]['attempts'] for pos in positions]
            successes = [pos_bluff[pos]['successes'] for pos in positions]
            
            x = np.arange(len(positions))
            width = 0.35
            
            ax2.bar(x - width/2, attempts, width, label='尝试次数', alpha=0.8)
            ax2.bar(x + width/2, successes, width, label='成功次数', alpha=0.8)
            ax2.set_title('各位置诈唬统计', fontweight='bold')
            ax2.set_xticks(x)
            ax2.set_xticklabels(positions, rotation=45)
            ax2.legend()
        
        # 诈唬成功率分布
        if positions:
            success_rates = []
            for pos in positions:
                attempts = pos_bluff[pos]['attempts']
                successes = pos_bluff[pos]['successes']
                rate = successes / attempts if attempts > 0 else 0
                success_rates.append(rate)
            
            ax3.bar(positions, success_rates, color='gold', alpha=0.8)
            ax3.set_title('各位置诈唬成功率', fontweight='bold')
            ax3.set_ylabel('成功率')
            ax3.set_ylim(0, 1)
            plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45)
        
        # 诈唬频率饼图
        if attempts:
            ax4.pie(attempts, labels=positions, autopct='%1.1f%%', startangle=90)
            ax4.set_title('诈唬尝试分布', fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_summary_report(self, analysis_report: Dict[str, Any]) -> str:
        """创建文字总结报告"""
        summary = analysis_report.get('summary', {})
        
        report = f"""
# 德州扑克复盘分析报告

## 基础统计
- 总手数: {summary.get('total_hands', 0)}
- 胜率: {summary.get('win_rate', 0):.2%}
- 总盈利: {summary.get('total_profit', 0):.2f}
- 平均每手盈利: {summary.get('average_profit_per_hand', 0):.2f}
- ROI: {summary.get('roi', 0):.2%}

## 位置分析
"""
        
        if 'position_analysis' in analysis_report:
            pos_data = analysis_report['position_analysis']
            for position, data in pos_data.items():
                report += f"""
### {position}
- 手数: {data['hands']}
- 胜率: {data['win_rate']:.2%}
- 平均盈利: {data['avg_profit']:.2f}
- 诈唬成功率: {data['bluff_success_rate']:.2%}
"""
        
        if 'bluff_analysis' in analysis_report:
            bluff_data = analysis_report['bluff_analysis']
            report += f"""
## 诈唬分析
- 诈唬频率: {bluff_data['overall_bluff_frequency']:.2%}
- 诈唬成功率: {bluff_data['overall_success_rate']:.2%}
- 总诈唬次数: {bluff_data['total_attempts']}
- 成功诈唬次数: {bluff_data['total_successes']}
"""
        
        return report

def create_sample_data() -> List[Dict[str, Any]]:
    """创建示例数据用于测试"""
    from ..core.game_state import GameState, Player, PlayerAction, Position, Action, GamePhase
    from ..core.card import Card, Rank, Suit
    
    sample_hands = []
    
    for i in range(10):
        # 创建示例游戏状态
        players = [
            Player(0, Position.BUTTON, 120.0, [Card(Rank.ACE, Suit.SPADES), Card(Rank.KING, Suit.HEARTS)]),
            Player(1, Position.SMALL_BLIND, 95.0, [Card(Rank.QUEEN, Suit.DIAMONDS), Card(Rank.JACK, Suit.CLUBS)]),
            Player(2, Position.BIG_BLIND, 80.0, [Card(Rank.TEN, Suit.SPADES), Card(Rank.NINE, Suit.HEARTS)])
        ]
        
        community_cards = [
            Card(Rank.ACE, Suit.DIAMONDS),
            Card(Rank.KING, Suit.CLUBS),
            Card(Rank.QUEEN, Suit.SPADES)
        ]
        
        actions = [
            PlayerAction(1, Action.BET, 2.0, Position.SMALL_BLIND),
            PlayerAction(2, Action.BET, 4.0, Position.BIG_BLIND),
            PlayerAction(0, Action.RAISE, 12.0, Position.BUTTON),
            PlayerAction(1, Action.FOLD, 0.0, Position.SMALL_BLIND),
            PlayerAction(2, Action.CALL, 8.0, Position.BIG_BLIND)
        ]
        
        game_state = GameState(
            hand_id=f"hand_{i+1}",
            small_blind=1.0,
            big_blind=2.0,
            players=players,
            community_cards=community_cards,
            pot_size=24.0,
            current_phase=GamePhase.FLOP,
            action_history=actions
        )
        
        sample_hands.append(game_state.to_dict())
    
    return sample_hands