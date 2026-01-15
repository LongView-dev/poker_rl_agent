import random
import itertools
from typing import List, Dict, Tuple, Optional
from collections import defaultdict
import numpy as np
from ..core.card import Card, Deck, Rank, Suit
from ..features.hand_evaluator import HandEvaluator

class EquityCalculator:
    """胜率计算引擎"""
    
    def __init__(self):
        self.preflop_equity_table = self._load_preflop_equity_table()
    
    def calculate_equity(self, hole_cards: List[Card], community_cards: List[Card] = None,
                        num_opponents: int = 1, num_simulations: int = 10000) -> Dict[str, float]:
        """
        计算手牌胜率
        Args:
            hole_cards: 底牌
            community_cards: 公共牌
            num_opponents: 对手数量
            num_simulations: 模拟次数
        Returns:
            包含胜率、平局率等信息的字典
        """
        if community_cards is None:
            community_cards = []
        
        if len(community_cards) == 0:
            # 翻前胜率查表
            return self._calculate_preflop_equity(hole_cards, num_opponents)
        else:
            # 使用蒙特卡洛模拟
            return self._monte_carlo_simulation(hole_cards, community_cards, num_opponents, num_simulations)
    
    def _monte_carlo_simulation(self, hole_cards: List[Card], community_cards: List[Card],
                               num_opponents: int, num_simulations: int) -> Dict[str, float]:
        """蒙特卡洛模拟计算胜率"""
        wins = 0
        ties = 0
        losses = 0
        
        for _ in range(num_simulations):
            # 创建模拟牌堆
            deck = Deck()
            used_cards = hole_cards + community_cards
            deck.remove_cards(used_cards)
            random.shuffle(deck.cards)
            
            # 为对手发牌
            opponent_hands = []
            deck_copy = deck.cards.copy()
            
            for _ in range(num_opponents):
                if len(deck_copy) >= 2:
                    opponent_hole = [deck_copy.pop(), deck_copy.pop()]
                    opponent_hands.append(opponent_hole)
            
            # 补全公共牌到5张
            sim_community = community_cards.copy()
            cards_needed = 5 - len(sim_community)
            
            for _ in range(cards_needed):
                if deck_copy:
                    sim_community.append(deck_copy.pop())
            
            if len(sim_community) < 5:
                continue  # 跳过无效模拟
            
            # 评估我的手牌
            my_hand = hole_cards + sim_community
            my_rank, my_values = HandEvaluator.evaluate_hand(my_hand)
            
            # 比较与所有对手
            results = []
            for opponent_hole in opponent_hands:
                opponent_hand = opponent_hole + sim_community
                comparison = HandEvaluator.compare_hands(my_hand, opponent_hand)
                results.append(comparison)
            
            # 统计结果
            if all(result > 0 for result in results):
                wins += 1
            elif any(result < 0 for result in results):
                losses += 1
            else:
                ties += 1
        
        total = wins + ties + losses
        if total == 0:
            return {"equity": 0.0, "win_rate": 0.0, "tie_rate": 0.0, "loss_rate": 1.0}
        
        return {
            "equity": (wins + ties * 0.5) / total,
            "win_rate": wins / total,
            "tie_rate": ties / total,
            "loss_rate": losses / total
        }
    
    def _calculate_preflop_equity(self, hole_cards: List[Card], num_opponents: int) -> Dict[str, float]:
        """使用预计算表计算翻前胜率"""
        if len(hole_cards) != 2:
            return {"equity": 0.0, "win_rate": 0.0, "tie_rate": 0.0, "loss_rate": 1.0}
        
        hand_key = self._get_preflop_hand_key(hole_cards)
        base_equity = self.preflop_equity_table.get(hand_key, 0.5)
        
        # 根据对手数量调整胜率
        adjusted_equity = base_equity ** num_opponents
        
        return {
            "equity": adjusted_equity,
            "win_rate": adjusted_equity,
            "tie_rate": 0.05,  # 估算平局率
            "loss_rate": 1.0 - adjusted_equity - 0.05
        }
    
    def _get_preflop_hand_key(self, hole_cards: List[Card]) -> str:
        """获取翻前手牌的标准化表示"""
        card1, card2 = hole_cards
        rank1, rank2 = card1.rank, card2.rank
        
        if rank1 == rank2:
            # 对子
            return f"{self._rank_to_char(rank1)}{self._rank_to_char(rank2)}"
        else:
            # 非对子，按大小排序
            high_rank = max(rank1, rank2)
            low_rank = min(rank1, rank2)
            suited = "s" if card1.suit == card2.suit else "o"
            return f"{self._rank_to_char(high_rank)}{self._rank_to_char(low_rank)}{suited}"
    
    def _rank_to_char(self, rank: int) -> str:
        """将牌面值转换为字符"""
        rank_map = {14: 'A', 13: 'K', 12: 'Q', 11: 'J', 10: 'T', 
                   9: '9', 8: '8', 7: '7', 6: '6', 5: '5', 4: '4', 3: '3', 2: '2'}
        return rank_map.get(rank, str(rank))
    
    def _load_preflop_equity_table(self) -> Dict[str, float]:
        """加载翻前胜率表（简化版本）"""
        # 这是一个简化的翻前胜率表，实际应用中应该使用更精确的数据
        equity_table = {
            # 对子
            "AA": 0.85, "KK": 0.82, "QQ": 0.80, "JJ": 0.77, "TT": 0.75,
            "99": 0.72, "88": 0.69, "77": 0.66, "66": 0.63, "55": 0.60,
            "44": 0.57, "33": 0.54, "22": 0.51,
            
            # 同花AX
            "AKs": 0.67, "AQs": 0.66, "AJs": 0.65, "ATs": 0.64, "A9s": 0.62,
            "A8s": 0.60, "A7s": 0.58, "A6s": 0.57, "A5s": 0.56, "A4s": 0.55,
            "A3s": 0.54, "A2s": 0.53,
            
            # 不同花AX
            "AKo": 0.65, "AQo": 0.63, "AJo": 0.62, "ATo": 0.60, "A9o": 0.58,
            "A8o": 0.56, "A7o": 0.54, "A6o": 0.52, "A5o": 0.51, "A4o": 0.50,
            "A3o": 0.49, "A2o": 0.48,
            
            # 同花KX
            "KQs": 0.63, "KJs": 0.62, "KTs": 0.60, "K9s": 0.58, "K8s": 0.56,
            "K7s": 0.54, "K6s": 0.52, "K5s": 0.51, "K4s": 0.50, "K3s": 0.49,
            "K2s": 0.48,
            
            # 不同花KX
            "KQo": 0.60, "KJo": 0.58, "KTo": 0.57, "K9o": 0.55, "K8o": 0.53,
            "K7o": 0.51, "K6o": 0.49, "K5o": 0.48, "K4o": 0.47, "K3o": 0.46,
            "K2o": 0.45,
            
            # 其他常见牌型
            "QJs": 0.59, "QTs": 0.57, "Q9s": 0.55, "JTs": 0.56, "J9s": 0.54,
            "T9s": 0.53, "98s": 0.51, "87s": 0.50, "76s": 0.49, "65s": 0.48,
            
            "QJo": 0.56, "QTo": 0.54, "Q9o": 0.52, "JTo": 0.53, "J9o": 0.51,
            "T9o": 0.50, "98o": 0.48, "87o": 0.47, "76o": 0.46, "65o": 0.45,
        }
        
        # 为未列出的牌型分配默认值
        default_equity = 0.40
        all_ranks = ['A', 'K', 'Q', 'J', 'T', '9', '8', '7', '6', '5', '4', '3', '2']
        
        for i, rank1 in enumerate(all_ranks):
            for j, rank2 in enumerate(all_ranks):
                if i <= j:  # 只处理一半，避免重复
                    for suited in ['s', 'o'] if i != j else ['']:
                        key = f"{rank1}{rank2}{suited}"
                        if key not in equity_table:
                            equity_table[key] = default_equity - (i + j) * 0.01
        
        return equity_table
    
    def calculate_pot_odds(self, pot_size: float, bet_to_call: float) -> float:
        """计算底池赔率"""
        if bet_to_call <= 0:
            return float('inf')
        return pot_size / bet_to_call
    
    def calculate_implied_odds(self, pot_size: float, bet_to_call: float, 
                             future_bets_estimate: float) -> float:
        """计算隐含赔率"""
        if bet_to_call <= 0:
            return float('inf')
        return (pot_size + future_bets_estimate) / bet_to_call
    
    def calculate_fold_equity(self, opponent_fold_probability: float, 
                            current_pot: float, bet_size: float) -> float:
        """计算弃牌价值"""
        return opponent_fold_probability * (current_pot + bet_size)
    
    def calculate_expected_value(self, win_probability: float, pot_size: float, 
                               bet_to_call: float) -> float:
        """计算期望值"""
        win_amount = pot_size
        loss_amount = bet_to_call
        return win_probability * win_amount - (1 - win_probability) * loss_amount
    
    def analyze_outs(self, hole_cards: List[Card], community_cards: List[Card], 
                    target_hand: str = "any") -> Dict[str, int]:
        """分析听牌数量"""
        if len(community_cards) < 3:
            return {"total_outs": 0, "details": {}}
        
        deck = Deck()
        used_cards = hole_cards + community_cards
        deck.remove_cards(used_cards)
        
        current_hand = hole_cards + community_cards
        current_rank, _ = HandEvaluator.evaluate_hand(current_hand)
        
        outs = {
            "flush_outs": 0,
            "straight_outs": 0,
            "pair_outs": 0,
            "two_pair_outs": 0,
            "trips_outs": 0,
            "total_outs": 0
        }
        
        # 检查每张剩余的牌
        for card in deck.cards:
            test_hand = current_hand + [card]
            test_rank, _ = HandEvaluator.evaluate_hand(test_hand)
            
            if test_rank > current_rank:
                outs["total_outs"] += 1
                
                # 分类听牌类型（简化实现）
                if test_rank.value >= 6:  # 同花或更好
                    outs["flush_outs"] += 1
                elif test_rank.value == 5:  # 顺子
                    outs["straight_outs"] += 1
                elif test_rank.value == 4:  # 三条
                    outs["trips_outs"] += 1
                elif test_rank.value == 3:  # 两对
                    outs["two_pair_outs"] += 1
                elif test_rank.value == 2:  # 一对
                    outs["pair_outs"] += 1
        
        return outs
    
    def calculate_hand_ranges(self, position: str, action_history: List[str]) -> Dict[str, float]:
        """估算对手手牌范围（简化版本）"""
        # 这是一个简化的实现，实际应用中需要更复杂的逻辑
        base_ranges = {
            "premium": 0.05,    # AA, KK, QQ, AK
            "strong": 0.10,     # JJ, TT, AQ, AJ
            "medium": 0.15,     # 99, 88, AT, KQ
            "weak": 0.20,       # 其他可玩手牌
            "bluff": 0.05       # 诈唬手牌
        }
        
        # 根据位置和行动调整范围
        if "raise" in action_history:
            base_ranges["premium"] *= 2
            base_ranges["strong"] *= 1.5
            base_ranges["weak"] *= 0.5
            base_ranges["bluff"] *= 1.2
        
        # 归一化
        total = sum(base_ranges.values())
        return {k: v/total for k, v in base_ranges.items()}