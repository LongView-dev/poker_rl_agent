import numpy as np
from typing import List, Dict, Any, Tuple
from ..core.game_state import GameState, Player, Action, Position, GamePhase
from ..core.card import Card
from .hand_evaluator import HandEvaluator

class FeatureExtractor:
    """特征提取器，将游戏状态转换为数值特征向量"""
    
    def __init__(self):
        self.feature_dim = 50  # 特征向量维度
        
    def extract_features(self, game_state: GameState, target_player_id: int) -> np.ndarray:
        """
        提取游戏状态特征
        Args:
            game_state: 当前游戏状态
            target_player_id: 目标玩家ID
        Returns:
            特征向量 (numpy array)
        """
        features = []
        
        # 1. 位置特征 (6维)
        position_features = self._extract_position_features(game_state, target_player_id)
        features.extend(position_features)
        
        # 2. 筹码特征 (5维)
        stack_features = self._extract_stack_features(game_state, target_player_id)
        features.extend(stack_features)
        
        # 3. 底池特征 (4维)
        pot_features = self._extract_pot_features(game_state)
        features.extend(pot_features)
        
        # 4. 牌力特征 (8维)
        hand_strength_features = self._extract_hand_strength_features(game_state, target_player_id)
        features.extend(hand_strength_features)
        
        # 5. 行动历史特征 (12维)
        action_features = self._extract_action_features(game_state, target_player_id)
        features.extend(action_features)
        
        # 6. 对手建模特征 (10维)
        opponent_features = self._extract_opponent_features(game_state, target_player_id)
        features.extend(opponent_features)
        
        # 7. 游戏阶段特征 (5维)
        phase_features = self._extract_phase_features(game_state)
        features.extend(phase_features)
        
        # 确保特征维度正确
        features = features[:self.feature_dim]
        while len(features) < self.feature_dim:
            features.append(0.0)
            
        return np.array(features, dtype=np.float32)
    
    def _extract_position_features(self, game_state: GameState, player_id: int) -> List[float]:
        """提取位置相关特征"""
        player = game_state.get_player_by_id(player_id)
        if not player:
            return [0.0] * 6
        
        # One-hot编码位置
        position_encoding = {
            Position.SMALL_BLIND: [1, 0, 0, 0, 0, 0],
            Position.BIG_BLIND: [0, 1, 0, 0, 0, 0],
            Position.UNDER_THE_GUN: [0, 0, 1, 0, 0, 0],
            Position.MIDDLE_POSITION: [0, 0, 0, 1, 0, 0],
            Position.CUTOFF: [0, 0, 0, 0, 1, 0],
            Position.BUTTON: [0, 0, 0, 0, 0, 1]
        }
        
        return position_encoding.get(player.position, [0.0] * 6)
    
    def _extract_stack_features(self, game_state: GameState, player_id: int) -> List[float]:
        """提取筹码相关特征"""
        player = game_state.get_player_by_id(player_id)
        if not player:
            return [0.0] * 5
        
        big_blind = game_state.big_blind
        effective_stack = player.stack_size
        
        # 有效筹码相对于大盲的倍数
        stack_bb_ratio = effective_stack / big_blind if big_blind > 0 else 0
        
        # 筹码深度分类
        features = [
            1.0 if stack_bb_ratio < 20 else 0.0,    # 短筹码
            1.0 if 20 <= stack_bb_ratio < 50 else 0.0,  # 中等筹码
            1.0 if stack_bb_ratio >= 50 else 0.0,   # 深筹码
            min(stack_bb_ratio / 100, 1.0),         # 标准化筹码深度
            effective_stack / game_state.pot_size if game_state.pot_size > 0 else 0.0  # 筹码与底池比
        ]
        
        return features
    
    def _extract_pot_features(self, game_state: GameState) -> List[float]:
        """提取底池相关特征"""
        big_blind = game_state.big_blind
        pot_bb_ratio = game_state.pot_size / big_blind if big_blind > 0 else 0
        
        features = [
            game_state.pot_size / 1000,  # 标准化底池大小
            pot_bb_ratio / 10,           # 底池相对于大盲的倍数
            game_state.current_bet / big_blind if big_blind > 0 else 0,  # 当前下注
            1.0 if game_state.current_bet > 0 else 0.0  # 是否有下注
        ]
        
        return features
    
    def _extract_hand_strength_features(self, game_state: GameState, player_id: int) -> List[float]:
        """提取牌力特征"""
        player = game_state.get_player_by_id(player_id)
        if not player or not player.hole_cards:
            return [0.0] * 8
        
        all_cards = player.hole_cards + game_state.community_cards
        
        if len(all_cards) >= 5:
            # 如果有足够的牌，计算实际牌力
            hand_strength = HandEvaluator.get_hand_strength_normalized(all_cards)
        else:
            # 预翻牌阶段，使用简化的手牌强度评估
            hand_strength = self._evaluate_preflop_strength(player.hole_cards)
        
        # 牌面结构分析
        board_texture = self._analyze_board_texture(game_state.community_cards)
        
        features = [
            hand_strength,
            board_texture['flush_draw'],
            board_texture['straight_draw'],
            board_texture['paired_board'],
            board_texture['wet_board'],
            board_texture['rainbow_board'],
            self._calculate_outs_estimate(player.hole_cards, game_state.community_cards),
            self._calculate_position_advantage(player.position)
        ]
        
        return features
    
    def _extract_action_features(self, game_state: GameState, player_id: int) -> List[float]:
        """提取行动历史特征"""
        player_actions = [a for a in game_state.action_history if a.player_id == player_id]
        
        # 统计不同类型的行动
        action_counts = {
            Action.FOLD: 0, Action.CHECK: 0, Action.CALL: 0,
            Action.BET: 0, Action.RAISE: 0, Action.ALL_IN: 0
        }
        
        total_bet_amount = 0
        for action in player_actions:
            if action.action in action_counts:
                action_counts[action.action] += 1
            total_bet_amount += action.amount
        
        total_actions = len(player_actions)
        
        features = [
            action_counts[Action.FOLD] / max(total_actions, 1),
            action_counts[Action.CHECK] / max(total_actions, 1),
            action_counts[Action.CALL] / max(total_actions, 1),
            action_counts[Action.BET] / max(total_actions, 1),
            action_counts[Action.RAISE] / max(total_actions, 1),
            action_counts[Action.ALL_IN] / max(total_actions, 1),
            total_bet_amount / max(game_state.big_blind * 10, 1),  # 标准化下注量
            len([a for a in player_actions if a.amount > 0]) / max(total_actions, 1),  # 激进度
            self._calculate_vpip(player_actions),  # 入池率
            self._calculate_pfr(player_actions),   # 翻前加注率
            self._calculate_aggression_factor(player_actions),  # 攻击性因子
            self._calculate_cbet_frequency(game_state, player_id)  # 持续下注频率
        ]
        
        return features
    
    def _extract_opponent_features(self, game_state: GameState, player_id: int) -> List[float]:
        """提取对手建模特征"""
        opponents = [p for p in game_state.get_active_players() if p.player_id != player_id]
        
        if not opponents:
            return [0.0] * 10
        
        # 对手平均特征
        avg_stack = np.mean([p.stack_size for p in opponents])
        avg_stack_bb = avg_stack / game_state.big_blind if game_state.big_blind > 0 else 0
        
        # 对手行动特征
        opponent_actions = [a for a in game_state.action_history 
                          if a.player_id != player_id]
        
        aggressive_actions = len([a for a in opponent_actions 
                                if a.action in [Action.BET, Action.RAISE]])
        total_opponent_actions = len(opponent_actions)
        
        features = [
            len(opponents),  # 对手数量
            avg_stack_bb / 100,  # 标准化平均筹码
            aggressive_actions / max(total_opponent_actions, 1),  # 对手攻击性
            len([p for p in opponents if p.stack_size < game_state.big_blind * 20]) / len(opponents),  # 短筹码对手比例
            len([p for p in opponents if p.stack_size > game_state.big_blind * 100]) / len(opponents),  # 深筹码对手比例
            self._calculate_table_tightness(game_state),
            self._calculate_table_aggression(game_state),
            self._estimate_opponent_hand_strength(game_state, opponents),
            self._calculate_position_relative_to_opponents(game_state, player_id),
            self._calculate_pot_odds(game_state)
        ]
        
        return features
    
    def _extract_phase_features(self, game_state: GameState) -> List[float]:
        """提取游戏阶段特征"""
        phase_encoding = {
            GamePhase.PREFLOP: [1, 0, 0, 0, 0],
            GamePhase.FLOP: [0, 1, 0, 0, 0],
            GamePhase.TURN: [0, 0, 1, 0, 0],
            GamePhase.RIVER: [0, 0, 0, 1, 0],
            GamePhase.SHOWDOWN: [0, 0, 0, 0, 1]
        }
        
        return phase_encoding.get(game_state.current_phase, [0.0] * 5)
    
    # 辅助方法
    def _evaluate_preflop_strength(self, hole_cards: List[Card]) -> float:
        """评估翻前手牌强度"""
        if len(hole_cards) != 2:
            return 0.0
        
        card1, card2 = hole_cards
        
        # 简化的翻前手牌强度评估
        if card1.rank == card2.rank:  # 对子
            return min(card1.rank / 14.0 + 0.3, 1.0)
        elif card1.suit == card2.suit:  # 同花
            high_card = max(card1.rank, card2.rank)
            return min(high_card / 14.0 + 0.1, 1.0)
        else:  # 不同花
            high_card = max(card1.rank, card2.rank)
            gap = abs(card1.rank - card2.rank)
            return min(high_card / 14.0 - gap * 0.02, 1.0)
    
    def _analyze_board_texture(self, community_cards: List[Card]) -> Dict[str, float]:
        """分析牌面结构"""
        if not community_cards:
            return {'flush_draw': 0, 'straight_draw': 0, 'paired_board': 0, 
                   'wet_board': 0, 'rainbow_board': 0}
        
        suits = [card.suit for card in community_cards]
        ranks = [card.rank for card in community_cards]
        
        # 同花听牌
        suit_counts = {suit: suits.count(suit) for suit in set(suits)}
        flush_draw = 1.0 if max(suit_counts.values()) >= 3 else 0.0
        
        # 顺子听牌 (简化)
        straight_draw = 1.0 if len(set(ranks)) >= 3 and max(ranks) - min(ranks) <= 4 else 0.0
        
        # 对子牌面
        rank_counts = {rank: ranks.count(rank) for rank in set(ranks)}
        paired_board = 1.0 if max(rank_counts.values()) >= 2 else 0.0
        
        # 湿润牌面 (有很多听牌可能)
        wet_board = min(flush_draw + straight_draw + paired_board, 1.0)
        
        # 彩虹牌面 (三种或以上不同花色)
        rainbow_board = 1.0 if len(set(suits)) >= 3 else 0.0
        
        return {
            'flush_draw': flush_draw,
            'straight_draw': straight_draw,
            'paired_board': paired_board,
            'wet_board': wet_board,
            'rainbow_board': rainbow_board
        }
    
    def _calculate_outs_estimate(self, hole_cards: List[Card], community_cards: List[Card]) -> float:
        """估算听牌数量 (简化版本)"""
        return 0.5  # 占位符实现
    
    def _calculate_position_advantage(self, position: Position) -> float:
        """计算位置优势"""
        position_values = {
            Position.SMALL_BLIND: 0.1,
            Position.BIG_BLIND: 0.2,
            Position.UNDER_THE_GUN: 0.3,
            Position.MIDDLE_POSITION: 0.5,
            Position.CUTOFF: 0.8,
            Position.BUTTON: 1.0
        }
        return position_values.get(position, 0.5)
    
    def _calculate_vpip(self, actions: List) -> float:
        """计算入池率 VPIP"""
        return 0.3  # 占位符实现
    
    def _calculate_pfr(self, actions: List) -> float:
        """计算翻前加注率 PFR"""
        return 0.2  # 占位符实现
    
    def _calculate_aggression_factor(self, actions: List) -> float:
        """计算攻击性因子"""
        return 0.5  # 占位符实现
    
    def _calculate_cbet_frequency(self, game_state: GameState, player_id: int) -> float:
        """计算持续下注频率"""
        return 0.4  # 占位符实现
    
    def _calculate_table_tightness(self, game_state: GameState) -> float:
        """计算桌面紧度"""
        return 0.5  # 占位符实现
    
    def _calculate_table_aggression(self, game_state: GameState) -> float:
        """计算桌面攻击性"""
        return 0.5  # 占位符实现
    
    def _estimate_opponent_hand_strength(self, game_state: GameState, opponents: List[Player]) -> float:
        """估算对手牌力"""
        return 0.5  # 占位符实现
    
    def _calculate_position_relative_to_opponents(self, game_state: GameState, player_id: int) -> float:
        """计算相对位置优势"""
        return 0.5  # 占位符实现
    
    def _calculate_pot_odds(self, game_state: GameState) -> float:
        """计算底池赔率"""
        if game_state.pot_size == 0 or game_state.current_bet == 0:
            return 0.0
        return game_state.current_bet / (game_state.pot_size + game_state.current_bet)