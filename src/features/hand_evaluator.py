from typing import List, Tuple, Dict
from enum import IntEnum
from collections import Counter
from ..core.card import Card, Rank, Suit

class HandRank(IntEnum):
    HIGH_CARD = 1
    PAIR = 2
    TWO_PAIR = 3
    THREE_OF_A_KIND = 4
    STRAIGHT = 5
    FLUSH = 6
    FULL_HOUSE = 7
    FOUR_OF_A_KIND = 8
    STRAIGHT_FLUSH = 9
    ROYAL_FLUSH = 10

class HandEvaluator:
    @staticmethod
    def evaluate_hand(cards: List[Card]) -> Tuple[HandRank, List[int]]:
        """
        评估牌型强度
        返回: (牌型等级, 关键牌面值列表)
        """
        if len(cards) < 5:
            raise ValueError("需要至少5张牌来评估牌型")
        
        ranks = [card.rank for card in cards]
        suits = [card.suit for card in cards]
        
        rank_counts = Counter(ranks)
        suit_counts = Counter(suits)
        
        is_flush = any(count >= 5 for count in suit_counts.values())
        is_straight, straight_high = HandEvaluator._is_straight(ranks)
        
        if is_straight and is_flush:
            if straight_high == 14:  # A high straight flush
                return HandRank.ROYAL_FLUSH, [14]
            else:
                return HandRank.STRAIGHT_FLUSH, [straight_high]
        
        if 4 in rank_counts.values():
            quad_rank = [rank for rank, count in rank_counts.items() if count == 4][0]
            kicker = [rank for rank, count in rank_counts.items() if count == 1][0]
            return HandRank.FOUR_OF_A_KIND, [quad_rank, kicker]
        
        if 3 in rank_counts.values() and 2 in rank_counts.values():
            trips = [rank for rank, count in rank_counts.items() if count == 3][0]
            pair = [rank for rank, count in rank_counts.items() if count == 2][0]
            return HandRank.FULL_HOUSE, [trips, pair]
        
        if is_flush:
            flush_cards = sorted([card.rank for card in cards 
                                if card.suit == max(suit_counts, key=suit_counts.get)], 
                               reverse=True)[:5]
            return HandRank.FLUSH, flush_cards
        
        if is_straight:
            return HandRank.STRAIGHT, [straight_high]
        
        if 3 in rank_counts.values():
            trips = [rank for rank, count in rank_counts.items() if count == 3][0]
            kickers = sorted([rank for rank, count in rank_counts.items() if count == 1], 
                           reverse=True)[:2]
            return HandRank.THREE_OF_A_KIND, [trips] + kickers
        
        pairs = [rank for rank, count in rank_counts.items() if count == 2]
        if len(pairs) >= 2:
            pairs = sorted(pairs, reverse=True)[:2]
            kicker = max([rank for rank, count in rank_counts.items() if count == 1])
            return HandRank.TWO_PAIR, pairs + [kicker]
        
        if len(pairs) == 1:
            pair = pairs[0]
            kickers = sorted([rank for rank, count in rank_counts.items() if count == 1], 
                           reverse=True)[:3]
            return HandRank.PAIR, [pair] + kickers
        
        high_cards = sorted(ranks, reverse=True)[:5]
        return HandRank.HIGH_CARD, high_cards
    
    @staticmethod
    def _is_straight(ranks: List[int]) -> Tuple[bool, int]:
        """检查是否为顺子，返回(是否顺子, 最高牌)"""
        unique_ranks = list(set(ranks))
        unique_ranks.sort()
        
        # 处理A-2-3-4-5的特殊情况
        if unique_ranks == [2, 3, 4, 5, 14]:
            return True, 5
        
        for i in range(len(unique_ranks) - 4):
            if unique_ranks[i+4] - unique_ranks[i] == 4:
                return True, unique_ranks[i+4]
        
        return False, 0
    
    @staticmethod
    def compare_hands(hand1: List[Card], hand2: List[Card]) -> int:
        """
        比较两手牌的强弱
        返回: 1 (hand1强), -1 (hand2强), 0 (平局)
        """
        rank1, values1 = HandEvaluator.evaluate_hand(hand1)
        rank2, values2 = HandEvaluator.evaluate_hand(hand2)
        
        if rank1 > rank2:
            return 1
        elif rank1 < rank2:
            return -1
        else:
            for v1, v2 in zip(values1, values2):
                if v1 > v2:
                    return 1
                elif v1 < v2:
                    return -1
            return 0
    
    @staticmethod
    def get_hand_strength_normalized(cards: List[Card]) -> float:
        """
        获取标准化的牌力值 (0-1)
        """
        hand_rank, _ = HandEvaluator.evaluate_hand(cards)
        
        # 简化的牌力映射
        strength_map = {
            HandRank.HIGH_CARD: 0.1,
            HandRank.PAIR: 0.2,
            HandRank.TWO_PAIR: 0.3,
            HandRank.THREE_OF_A_KIND: 0.4,
            HandRank.STRAIGHT: 0.5,
            HandRank.FLUSH: 0.6,
            HandRank.FULL_HOUSE: 0.7,
            HandRank.FOUR_OF_A_KIND: 0.8,
            HandRank.STRAIGHT_FLUSH: 0.9,
            HandRank.ROYAL_FLUSH: 1.0
        }
        
        return strength_map[hand_rank]