from enum import Enum
from typing import List, Dict, Optional, Any
from dataclasses import dataclass, field
from .card import Card

class Position(Enum):
    SMALL_BLIND = "SB"
    BIG_BLIND = "BB"
    UNDER_THE_GUN = "UTG"
    MIDDLE_POSITION = "MP"
    CUTOFF = "CO"
    BUTTON = "BTN"

class Action(Enum):
    FOLD = "fold"
    CHECK = "check"
    CALL = "call"
    BET = "bet"
    RAISE = "raise"
    ALL_IN = "all_in"

class GamePhase(Enum):
    PREFLOP = "preflop"
    FLOP = "flop"
    TURN = "turn"
    RIVER = "river"
    SHOWDOWN = "showdown"

@dataclass
class PlayerAction:
    player_id: int
    action: Action
    amount: float
    position: Position
    timestamp: Optional[str] = None

@dataclass
class Player:
    player_id: int
    position: Position
    stack_size: float
    hole_cards: Optional[List[Card]] = None
    is_active: bool = True
    has_folded: bool = False

@dataclass
class GameState:
    hand_id: str
    small_blind: float
    big_blind: float
    players: List[Player]
    community_cards: List[Card] = field(default_factory=list)
    pot_size: float = 0.0
    current_phase: GamePhase = GamePhase.PREFLOP
    current_bet: float = 0.0
    action_history: List[PlayerAction] = field(default_factory=list)
    
    def get_active_players(self) -> List[Player]:
        """获取仍在游戏中的玩家"""
        return [p for p in self.players if p.is_active and not p.has_folded]
    
    def get_player_by_id(self, player_id: int) -> Optional[Player]:
        """根据ID获取玩家"""
        for player in self.players:
            if player.player_id == player_id:
                return player
        return None
    
    def add_action(self, action: PlayerAction):
        """添加玩家行动"""
        self.action_history.append(action)
        
        if action.action == Action.FOLD:
            player = self.get_player_by_id(action.player_id)
            if player:
                player.has_folded = True
        
        if action.amount > 0:
            self.pot_size += action.amount
            player = self.get_player_by_id(action.player_id)
            if player:
                player.stack_size -= action.amount
    
    def get_phase_actions(self, phase: GamePhase) -> List[PlayerAction]:
        """获取特定阶段的所有行动"""
        phase_actions = []
        for action in self.action_history:
            if self.current_phase == phase:
                phase_actions.append(action)
        return phase_actions
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式便于序列化"""
        return {
            "hand_id": self.hand_id,
            "small_blind": self.small_blind,
            "big_blind": self.big_blind,
            "players": [
                {
                    "player_id": p.player_id,
                    "position": p.position.value,
                    "stack_size": p.stack_size,
                    "hole_cards": [str(card) for card in p.hole_cards] if p.hole_cards else None,
                    "is_active": p.is_active,
                    "has_folded": p.has_folded
                }
                for p in self.players
            ],
            "community_cards": [str(card) for card in self.community_cards],
            "pot_size": self.pot_size,
            "current_phase": self.current_phase.value,
            "current_bet": self.current_bet,
            "action_history": [
                {
                    "player_id": a.player_id,
                    "action": a.action.value,
                    "amount": a.amount,
                    "position": a.position.value,
                    "timestamp": a.timestamp
                }
                for a in self.action_history
            ]
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'GameState':
        """从字典创建游戏状态"""
        from .card import Card
        
        players = []
        for p_data in data["players"]:
            hole_cards = None
            if p_data["hole_cards"]:
                hole_cards = [Card.from_string(card_str) for card_str in p_data["hole_cards"]]
            
            player = Player(
                player_id=p_data["player_id"],
                position=Position(p_data["position"]),
                stack_size=p_data["stack_size"],
                hole_cards=hole_cards,
                is_active=p_data["is_active"],
                has_folded=p_data["has_folded"]
            )
            players.append(player)
        
        community_cards = [Card.from_string(card_str) for card_str in data["community_cards"]]
        
        action_history = []
        for a_data in data["action_history"]:
            action = PlayerAction(
                player_id=a_data["player_id"],
                action=Action(a_data["action"]),
                amount=a_data["amount"],
                position=Position(a_data["position"]),
                timestamp=a_data.get("timestamp")
            )
            action_history.append(action)
        
        return cls(
            hand_id=data["hand_id"],
            small_blind=data["small_blind"],
            big_blind=data["big_blind"],
            players=players,
            community_cards=community_cards,
            pot_size=data["pot_size"],
            current_phase=GamePhase(data["current_phase"]),
            current_bet=data["current_bet"],
            action_history=action_history
        )