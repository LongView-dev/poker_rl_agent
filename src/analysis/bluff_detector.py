import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass
from ..core.game_state import GameState, PlayerAction, Action, Position, GamePhase
from ..core.card import Card
from ..features.hand_evaluator import HandEvaluator
from .equity_calculator import EquityCalculator

@dataclass
class BluffIndicator:
    indicator_name: str
    score: float  # 0-1, 1表示最可能是诈唬
    confidence: float  # 0-1, 表示指标的可信度
    description: str

@dataclass
class BluffAnalysis:
    player_id: int
    hand_id: str
    phase: GamePhase
    action: PlayerAction
    bluff_probability: float
    indicators: List[BluffIndicator]
    reasoning: str

class BluffDetector:
    """诈唬检测分析器"""
    
    def __init__(self):
        self.equity_calculator = EquityCalculator()
        
    def analyze_action_for_bluff(self, game_state: GameState, action: PlayerAction, 
                                player_history: List[GameState] = None) -> BluffAnalysis:
        """
        分析特定行动是否为诈唬
        Args:
            game_state: 当前游戏状态
            action: 要分析的行动
            player_history: 玩家历史数据（可选）
        Returns:
            诈唬分析结果
        """
        indicators = []
        
        # 1. 分析下注模式
        betting_pattern_indicator = self._analyze_betting_pattern(game_state, action)
        indicators.append(betting_pattern_indicator)
        
        # 2. 分析位置优势
        position_indicator = self._analyze_position_advantage(game_state, action)
        indicators.append(position_indicator)
        
        # 3. 分析牌面结构
        board_texture_indicator = self._analyze_board_texture(game_state, action)
        indicators.append(board_texture_indicator)
        
        # 4. 分析下注大小
        bet_sizing_indicator = self._analyze_bet_sizing(game_state, action)
        indicators.append(bet_sizing_indicator)
        
        # 5. 分析时机选择
        timing_indicator = self._analyze_timing(game_state, action)
        indicators.append(timing_indicator)
        
        # 6. 分析对手数量
        opponent_count_indicator = self._analyze_opponent_count(game_state, action)
        indicators.append(opponent_count_indicator)
        
        # 7. 分析历史行为模式（如果有历史数据）
        if player_history:
            history_indicator = self._analyze_player_history(player_history, action)
            indicators.append(history_indicator)
        
        # 计算综合诈唬概率
        bluff_probability = self._calculate_bluff_probability(indicators)
        
        # 生成推理说明
        reasoning = self._generate_reasoning(indicators, bluff_probability)
        
        return BluffAnalysis(
            player_id=action.player_id,
            hand_id=game_state.hand_id,
            phase=game_state.current_phase,
            action=action,
            bluff_probability=bluff_probability,
            indicators=indicators,
            reasoning=reasoning
        )
    
    def _analyze_betting_pattern(self, game_state: GameState, action: PlayerAction) -> BluffIndicator:
        """分析下注模式"""
        player_actions = [a for a in game_state.action_history if a.player_id == action.player_id]
        
        # 检查是否为连续激进下注
        aggressive_actions = [a for a in player_actions if a.action in [Action.BET, Action.RAISE]]
        consecutive_aggression = len(aggressive_actions) >= 2
        
        # 检查下注频率
        total_actions = len(player_actions)
        bet_frequency = len(aggressive_actions) / max(total_actions, 1)
        
        # 分析下注变化
        bet_amounts = [a.amount for a in aggressive_actions if a.amount > 0]
        increasing_bets = len(bet_amounts) > 1 and all(bet_amounts[i] <= bet_amounts[i+1] 
                                                     for i in range(len(bet_amounts)-1))
        
        score = 0.0
        confidence = 0.7
        
        if consecutive_aggression:
            score += 0.3
        
        if bet_frequency > 0.6:  # 高频下注
            score += 0.2
        
        if increasing_bets:  # 递增下注可能是诈唬
            score += 0.3
        
        # 在后面位置的连续下注更可能是诈唬
        if action.position in [Position.CUTOFF, Position.BUTTON] and consecutive_aggression:
            score += 0.2
        
        return BluffIndicator(
            indicator_name="betting_pattern",
            score=min(score, 1.0),
            confidence=confidence,
            description=f"连续激进: {consecutive_aggression}, 下注频率: {bet_frequency:.2f}"
        )
    
    def _analyze_position_advantage(self, game_state: GameState, action: PlayerAction) -> BluffIndicator:
        """分析位置优势"""
        position_values = {
            Position.SMALL_BLIND: 0.1,
            Position.BIG_BLIND: 0.2,
            Position.UNDER_THE_GUN: 0.3,
            Position.MIDDLE_POSITION: 0.5,
            Position.CUTOFF: 0.8,
            Position.BUTTON: 1.0
        }
        
        position_strength = position_values.get(action.position, 0.5)
        
        # 后位置的激进行动更可能是诈唬
        score = 0.0
        confidence = 0.8
        
        if action.action in [Action.BET, Action.RAISE]:
            if position_strength >= 0.8:  # 后位置
                score = 0.4
            elif position_strength <= 0.3:  # 前位置，激进行动通常意味着强牌
                score = 0.1
            else:
                score = 0.2
        
        return BluffIndicator(
            indicator_name="position_advantage",
            score=score,
            confidence=confidence,
            description=f"位置强度: {position_strength:.2f}, 位置: {action.position.value}"
        )
    
    def _analyze_board_texture(self, game_state: GameState, action: PlayerAction) -> BluffIndicator:
        """分析牌面结构"""
        if len(game_state.community_cards) < 3:
            return BluffIndicator("board_texture", 0.0, 0.3, "翻前无法分析牌面")
        
        community_cards = game_state.community_cards
        suits = [card.suit for card in community_cards]
        ranks = [card.rank for card in community_cards]
        
        # 检查牌面特征
        suit_counts = {suit: suits.count(suit) for suit in set(suits)}
        rank_counts = {rank: ranks.count(rank) for rank in set(ranks)}
        
        # 同花面
        flush_board = max(suit_counts.values()) >= 3
        
        # 对子面
        paired_board = max(rank_counts.values()) >= 2
        
        # 连牌面
        sorted_ranks = sorted(set(ranks))
        straight_possible = len(sorted_ranks) >= 3 and (max(sorted_ranks) - min(sorted_ranks)) <= 4
        
        # 干燥牌面更适合诈唬
        dry_board = not (flush_board or paired_board or straight_possible)
        
        score = 0.0
        confidence = 0.6
        
        if action.action in [Action.BET, Action.RAISE]:
            if dry_board:
                score = 0.4  # 干燥牌面上的下注更可能是诈唬
            elif flush_board or straight_possible:
                score = 0.6  # 湿润牌面上的下注可能是半诈唬
            elif paired_board:
                score = 0.2  # 对子面较难诈唬
        
        texture_desc = []
        if flush_board:
            texture_desc.append("同花面")
        if paired_board:
            texture_desc.append("对子面")
        if straight_possible:
            texture_desc.append("顺子面")
        if dry_board:
            texture_desc.append("干燥面")
        
        return BluffIndicator(
            indicator_name="board_texture",
            score=score,
            confidence=confidence,
            description=f"牌面特征: {', '.join(texture_desc) if texture_desc else '普通'}"
        )
    
    def _analyze_bet_sizing(self, game_state: GameState, action: PlayerAction) -> BluffIndicator:
        """分析下注大小"""
        if action.amount <= 0:
            return BluffIndicator("bet_sizing", 0.0, 0.0, "无下注")
        
        pot_size = game_state.pot_size
        bet_to_pot_ratio = action.amount / max(pot_size, game_state.big_blind)
        
        score = 0.0
        confidence = 0.7
        
        # 分析下注大小模式
        if bet_to_pot_ratio < 0.3:  # 小注
            score = 0.3  # 小注可能是诈唬或诱导
        elif bet_to_pot_ratio > 1.0:  # 超池下注
            score = 0.6  # 超池下注常用于诈唬
        elif 0.5 <= bet_to_pot_ratio <= 0.8:  # 标准下注
            score = 0.2  # 标准下注通常表示价值
        else:
            score = 0.4
        
        # 考虑游戏阶段
        if game_state.current_phase == GamePhase.RIVER:
            if bet_to_pot_ratio > 0.8:
                score += 0.2  # 河牌大注更可能是诈唬
        
        return BluffIndicator(
            indicator_name="bet_sizing",
            score=min(score, 1.0),
            confidence=confidence,
            description=f"下注/底池比: {bet_to_pot_ratio:.2f}, 阶段: {game_state.current_phase.value}"
        )
    
    def _analyze_timing(self, game_state: GameState, action: PlayerAction) -> BluffIndicator:
        """分析时机选择"""
        score = 0.0
        confidence = 0.5
        
        # 分析在该阶段首次下注的时机
        phase_actions = [a for a in game_state.action_history 
                        if a.player_id == action.player_id]
        
        is_first_aggression = action.action in [Action.BET, Action.RAISE] and \
                             not any(a.action in [Action.BET, Action.RAISE] for a in phase_actions[:-1])
        
        # 在特定时机的首次攻击可能是诈唬
        if is_first_aggression:
            if game_state.current_phase == GamePhase.FLOP:
                score = 0.3  # 翻牌首次下注
            elif game_state.current_phase == GamePhase.TURN:
                score = 0.4  # 转牌首次下注
            elif game_state.current_phase == GamePhase.RIVER:
                score = 0.5  # 河牌首次下注最可能是诈唬
        
        return BluffIndicator(
            indicator_name="timing",
            score=score,
            confidence=confidence,
            description=f"首次激进: {is_first_aggression}, 阶段: {game_state.current_phase.value}"
        )
    
    def _analyze_opponent_count(self, game_state: GameState, action: PlayerAction) -> BluffIndicator:
        """分析对手数量"""
        active_opponents = len([p for p in game_state.get_active_players() 
                               if p.player_id != action.player_id])
        
        score = 0.0
        confidence = 0.6
        
        if action.action in [Action.BET, Action.RAISE]:
            if active_opponents == 1:
                score = 0.4  # 一对一更容易诈唬
            elif active_opponents == 2:
                score = 0.3
            elif active_opponents >= 3:
                score = 0.1  # 多人底池诈唬成功率低
        
        return BluffIndicator(
            indicator_name="opponent_count",
            score=score,
            confidence=confidence,
            description=f"活跃对手数: {active_opponents}"
        )
    
    def _analyze_player_history(self, player_history: List[GameState], 
                               action: PlayerAction) -> BluffIndicator:
        """分析玩家历史行为模式"""
        if not player_history:
            return BluffIndicator("player_history", 0.0, 0.0, "无历史数据")
        
        # 统计历史行为
        total_actions = 0
        aggressive_actions = 0
        bluff_like_actions = 0
        
        for past_game in player_history:
            player_actions = [a for a in past_game.action_history if a.player_id == action.player_id]
            total_actions += len(player_actions)
            
            for past_action in player_actions:
                if past_action.action in [Action.BET, Action.RAISE]:
                    aggressive_actions += 1
                    
                    # 简化的诈唬判断：大注且在不利位置
                    if (past_action.amount > past_game.pot_size and 
                        past_action.position in [Position.SMALL_BLIND, Position.BIG_BLIND]):
                        bluff_like_actions += 1
        
        aggression_frequency = aggressive_actions / max(total_actions, 1)
        bluff_frequency = bluff_like_actions / max(aggressive_actions, 1)
        
        score = 0.0
        confidence = min(total_actions / 50, 1.0)  # 数据越多置信度越高
        
        # 高攻击频率且历史诈唬频率高的玩家
        if aggression_frequency > 0.3 and bluff_frequency > 0.2:
            score = 0.6
        elif aggression_frequency > 0.5:
            score = 0.4
        elif bluff_frequency > 0.3:
            score = 0.5
        
        return BluffIndicator(
            indicator_name="player_history",
            score=score,
            confidence=confidence,
            description=f"攻击频率: {aggression_frequency:.2f}, 疑似诈唬频率: {bluff_frequency:.2f}"
        )
    
    def _calculate_bluff_probability(self, indicators: List[BluffIndicator]) -> float:
        """计算综合诈唬概率"""
        if not indicators:
            return 0.0
        
        # 加权平均，置信度作为权重
        weighted_sum = sum(indicator.score * indicator.confidence for indicator in indicators)
        total_confidence = sum(indicator.confidence for indicator in indicators)
        
        if total_confidence == 0:
            return 0.0
        
        base_probability = weighted_sum / total_confidence
        
        # 应用一些启发式调整
        high_confidence_indicators = [i for i in indicators if i.confidence >= 0.7]
        if len(high_confidence_indicators) >= 3:
            # 如果有多个高置信度指标，增加可信度
            base_probability = min(base_probability * 1.2, 1.0)
        
        return base_probability
    
    def _generate_reasoning(self, indicators: List[BluffIndicator], 
                          bluff_probability: float) -> str:
        """生成推理说明"""
        reasoning_parts = []
        
        # 按分数排序指标
        sorted_indicators = sorted(indicators, key=lambda x: x.score * x.confidence, reverse=True)
        
        if bluff_probability >= 0.7:
            reasoning_parts.append("高度疑似诈唬")
        elif bluff_probability >= 0.5:
            reasoning_parts.append("中等诈唬可能性")
        elif bluff_probability >= 0.3:
            reasoning_parts.append("轻微诈唬迹象")
        else:
            reasoning_parts.append("可能是价值下注")
        
        # 添加主要指标的说明
        top_indicators = sorted_indicators[:3]
        for indicator in top_indicators:
            if indicator.score > 0.3:
                reasoning_parts.append(f"{indicator.indicator_name}: {indicator.description}")
        
        return "; ".join(reasoning_parts)
    
    def detect_bluff_patterns_in_hand(self, game_state: GameState) -> Dict[int, List[BluffAnalysis]]:
        """检测整手牌中的诈唬模式"""
        player_analyses = {}
        
        for player in game_state.players:
            player_actions = [a for a in game_state.action_history if a.player_id == player.player_id]
            analyses = []
            
            for action in player_actions:
                if action.action in [Action.BET, Action.RAISE]:
                    analysis = self.analyze_action_for_bluff(game_state, action)
                    analyses.append(analysis)
            
            if analyses:
                player_analyses[player.player_id] = analyses
        
        return player_analyses
    
    def get_bluff_statistics(self, analyses: List[BluffAnalysis]) -> Dict[str, float]:
        """获取诈唬统计信息"""
        if not analyses:
            return {}
        
        bluff_probs = [a.bluff_probability for a in analyses]
        
        return {
            "average_bluff_probability": np.mean(bluff_probs),
            "max_bluff_probability": np.max(bluff_probs),
            "min_bluff_probability": np.min(bluff_probs),
            "high_bluff_actions": len([p for p in bluff_probs if p >= 0.7]),
            "total_analyzed_actions": len(analyses)
        }