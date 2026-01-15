from enum import IntEnum
from typing import List, Set, Tuple
from dataclasses import dataclass

class Suit(IntEnum):
    SPADES = 0
    HEARTS = 1
    DIAMONDS = 2
    CLUBS = 3

class Rank(IntEnum):
    TWO = 2
    THREE = 3
    FOUR = 4
    FIVE = 5
    SIX = 6
    SEVEN = 7
    EIGHT = 8
    NINE = 9
    TEN = 10
    JACK = 11
    QUEEN = 12
    KING = 13
    ACE = 14

@dataclass(frozen=True)
class Card:
    rank: Rank
    suit: Suit
    
    def __str__(self) -> str:
        rank_str = {
            2: '2', 3: '3', 4: '4', 5: '5', 6: '6', 7: '7', 8: '8', 9: '9', 10: 'T',
            11: 'J', 12: 'Q', 13: 'K', 14: 'A'
        }
        suit_str = {0: 's', 1: 'h', 2: 'd', 3: 'c'}
        return f"{rank_str[self.rank]}{suit_str[self.suit]}"
    
    @classmethod
    def from_string(cls, card_str: str) -> 'Card':
        """从字符串创建牌，如 'As', 'Kh', 'Td' 等"""
        if len(card_str) != 2:
            raise ValueError(f"Invalid card string: {card_str}")
        
        rank_map = {
            '2': 2, '3': 3, '4': 4, '5': 5, '6': 6, '7': 7, '8': 8, '9': 9, 'T': 10,
            'J': 11, 'Q': 12, 'K': 13, 'A': 14
        }
        suit_map = {'s': 0, 'h': 1, 'd': 2, 'c': 3}
        
        rank = rank_map.get(card_str[0].upper())
        suit = suit_map.get(card_str[1].lower())
        
        if rank is None or suit is None:
            raise ValueError(f"Invalid card string: {card_str}")
        
        return cls(Rank(rank), Suit(suit))

class Deck:
    def __init__(self):
        self.cards: List[Card] = []
        self.reset()
    
    def reset(self):
        """重置牌堆"""
        self.cards = [Card(Rank(rank), Suit(suit)) 
                     for rank in range(2, 15) 
                     for suit in range(4)]
    
    def remove_cards(self, cards: List[Card]):
        """从牌堆中移除指定牌"""
        for card in cards:
            if card in self.cards:
                self.cards.remove(card)
    
    def get_remaining_cards(self) -> List[Card]:
        """获取剩余的牌"""
        return self.cards.copy()

def create_hand(card_strings: List[str]) -> List[Card]:
    """从字符串列表创建手牌"""
    return [Card.from_string(card_str) for card_str in card_strings]