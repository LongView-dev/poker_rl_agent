import random
import itertools
from typing import List, Dict, Optional, Tuple
from .card import Card, Deck, Rank, Suit
from .game_state import GameState, Player, PlayerAction, Position, Action, GamePhase
from ..features.hand_evaluator import HandEvaluator

class PokerSimulator:
    """德州扑克模拟器"""
    
    def __init__(self, num_players: int = 6, small_blind: float = 1.0, big_blind: float = 2.0):
        self.num_players = num_players
        self.small_blind = small_blind
        self.big_blind = big_blind
        self.deck = Deck()

    def simulate_hand(self, initial_stacks: List[float], agent=None, agent_player_id: int = 0, training: bool = False):
        """模拟一手牌。
        当提供 agent 时，将在该玩家回合调用其策略进行决策，并收集简化的经验步骤。
        返回：仅提供 initial_stacks 时 -> GameState；提供 agent 时 -> (GameState, agent_steps)
        agent_steps: List[Dict[str, Any]]，包含 state, action_idx, bet_size, next_state, done, extra_info
        """
        if len(initial_stacks) != self.num_players:
            raise ValueError(f"需要{self.num_players}个玩家的筹码量")
        
        # 创建玩家
        positions = [Position.BUTTON, Position.SMALL_BLIND, Position.BIG_BLIND, 
                    Position.UNDER_THE_GUN, Position.MIDDLE_POSITION, Position.CUTOFF]
        
        players = []
        for i in range(self.num_players):
            player = Player(
                player_id=i,
                position=positions[i % len(positions)],
                stack_size=initial_stacks[i],
                is_active=True,
                has_folded=False
            )
            players.append(player)
        
        # 创建游戏状态
        game_state = GameState(
            hand_id=f"hand_{random.randint(1000, 9999)}",
            small_blind=self.small_blind,
            big_blind=self.big_blind,
            players=players,
            current_phase=GamePhase.PREFLOP
        )
        
        # 发牌
        self.deck.reset()
        self._deal_hole_cards(game_state)
        
        # 下盲注
        self._post_blinds(game_state)
        
        # 模拟各个阶段
        self._simulate_preflop(game_state, agent=agent, agent_player_id=agent_player_id, training=training)
        if self._should_continue(game_state):
            self._deal_flop(game_state)
            self._simulate_betting_round(game_state, agent=agent, agent_player_id=agent_player_id, training=training)

        if self._should_continue(game_state):
            self._deal_turn(game_state)
            self._simulate_betting_round(game_state, agent=agent, agent_player_id=agent_player_id, training=training)

        if self._should_continue(game_state):
            self._deal_river(game_state)
            self._simulate_betting_round(game_state, agent=agent, agent_player_id=agent_player_id, training=training)

        return game_state
    
    def _deal_hole_cards(self, game_state: GameState):
        """发底牌"""
        random.shuffle(self.deck.cards)
        
        for player in game_state.players:
            if player.is_active:
                hole_cards = [self.deck.cards.pop(), self.deck.cards.pop()]
                player.hole_cards = hole_cards
    
    def _post_blinds(self, game_state: GameState):
        """下盲注"""
        sb_player = None
        bb_player = None
        
        for player in game_state.players:
            if player.position == Position.SMALL_BLIND:
                sb_player = player
            elif player.position == Position.BIG_BLIND:
                bb_player = player
        
        if sb_player:
            action = PlayerAction(
                player_id=sb_player.player_id,
                action=Action.BET,
                amount=self.small_blind,
                position=sb_player.position
            )
            game_state.add_action(action)
        
        if bb_player:
            action = PlayerAction(
                player_id=bb_player.player_id,
                action=Action.BET,
                amount=self.big_blind,
                position=bb_player.position
            )
            game_state.add_action(action)
            game_state.current_bet = self.big_blind
    
    def _simulate_preflop(self, game_state: GameState, agent=None, agent_player_id: int = 0, training: bool = False):
        """模拟翻前"""
        self._simulate_betting_round(game_state, agent=agent, agent_player_id=agent_player_id, training=training)
    
    def _deal_flop(self, game_state: GameState):
        """发翻牌"""
        game_state.current_phase = GamePhase.FLOP
        game_state.current_bet = 0.0
        
        # 烧牌
        self.deck.cards.pop()
        
        # 发3张公共牌
        for _ in range(3):
            game_state.community_cards.append(self.deck.cards.pop())
    
    def _deal_turn(self, game_state: GameState):
        """发转牌"""
        game_state.current_phase = GamePhase.TURN
        game_state.current_bet = 0.0
        
        # 烧牌
        self.deck.cards.pop()
        
        # 发1张公共牌
        game_state.community_cards.append(self.deck.cards.pop())
    
    def _deal_river(self, game_state: GameState):
        """发河牌"""
        game_state.current_phase = GamePhase.RIVER
        game_state.current_bet = 0.0
        
        # 烧牌
        self.deck.cards.pop()
        
        # 发1张公共牌
        game_state.community_cards.append(self.deck.cards.pop())
    
    def _simulate_betting_round(self, game_state: GameState, agent=None, agent_player_id: int = 0, training: bool = False):
        """模拟一轮下注。若提供 agent，则在其回合使用 agent 选择动作并记录经验。"""
        active_players = game_state.get_active_players()
        if len(active_players) <= 1:
            return

        # 简化的下注逻辑
        for player in active_players:
            if player.has_folded:
                continue

            if agent is not None and player.player_id == agent_player_id and hasattr(agent, 'select_action'):
                # 用智能体决策
                action_idx, bet_size, extra_info = agent.select_action(game_state, agent_player_id, training=training)
                # 将离散动作索引映射为枚举：0:FOLD,1:CHECK,2:CALL,3:BET,4:RAISE,5:ALL_IN
                action_enum = [Action.FOLD, Action.CHECK, Action.CALL, Action.BET, Action.RAISE, Action.ALL_IN][max(0, min(5, action_idx))]
                amount = 0.0
                if action_enum in [Action.BET, Action.RAISE, Action.CALL, Action.ALL_IN]:
                    amount = bet_size if action_enum in [Action.BET, Action.RAISE, Action.ALL_IN] else game_state.current_bet
                action = PlayerAction(player.player_id, action_enum, amount, player.position)
                # 记录旧状态特征，用于经验
                if hasattr(agent, 'feature_extractor'):
                    old_state = agent.feature_extractor.extract_features(game_state, agent_player_id)
                else:
                    old_state = None
                game_state.add_action(action)
                # 记录 next_state（此处简单用相同状态，真实实现中应在环境状态推进后提取）
                next_state = old_state
                done = len(game_state.get_active_players()) <= 1
                if hasattr(agent, 'store_experience') and old_state is not None:
                    agent.store_experience(state=old_state, action=action_idx, reward=0.0, next_state=next_state, done=done, **(extra_info or {}))
            else:
                action = self._get_simple_action(game_state, player)
                game_state.add_action(action)

            # 如果只剩一个玩家，结束
            if len(game_state.get_active_players()) <= 1:
                break
    
    def _get_simple_action(self, game_state: GameState, player: Player) -> PlayerAction:
        """简单的行动决策逻辑"""
        if not player.hole_cards:
            return PlayerAction(player.player_id, Action.FOLD, 0.0, player.position)
        
        # 计算简单的手牌强度
        hand_strength = self._calculate_simple_hand_strength(player.hole_cards, game_state.community_cards)
        
        # 简单的决策逻辑
        if hand_strength < 0.3:
            if game_state.current_bet == 0:
                return PlayerAction(player.player_id, Action.CHECK, 0.0, player.position)
            else:
                return PlayerAction(player.player_id, Action.FOLD, 0.0, player.position)
        
        elif hand_strength < 0.6:
            if game_state.current_bet == 0:
                return PlayerAction(player.player_id, Action.CHECK, 0.0, player.position)
            elif game_state.current_bet <= self.big_blind * 2:
                return PlayerAction(player.player_id, Action.CALL, game_state.current_bet, player.position)
            else:
                return PlayerAction(player.player_id, Action.FOLD, 0.0, player.position)
        
        else:  # 强牌
            if game_state.current_bet == 0:
                bet_amount = self.big_blind * random.choice([1, 2, 3])
                return PlayerAction(player.player_id, Action.BET, bet_amount, player.position)
            else:
                if random.random() < 0.7:  # 70%概率跟注
                    return PlayerAction(player.player_id, Action.CALL, game_state.current_bet, player.position)
                else:  # 30%概率加注
                    raise_amount = game_state.current_bet * random.choice([2, 3])
                    return PlayerAction(player.player_id, Action.RAISE, raise_amount, player.position)
    
    def _calculate_simple_hand_strength(self, hole_cards: List[Card], community_cards: List[Card]) -> float:
        """计算简单的手牌强度"""
        all_cards = hole_cards + community_cards
        
        if len(all_cards) >= 5:
            return HandEvaluator.get_hand_strength_normalized(all_cards)
        else:
            # 翻前评估
            card1, card2 = hole_cards
            if card1.rank == card2.rank:  # 对子
                return min(card1.rank / 14.0 + 0.3, 1.0)
            elif card1.suit == card2.suit:  # 同花
                high_card = max(card1.rank, card2.rank)
                return min(high_card / 14.0 + 0.1, 1.0)
            else:
                high_card = max(card1.rank, card2.rank)
                gap = abs(card1.rank - card2.rank)
                return max(high_card / 14.0 - gap * 0.02, 0.1)
    
    def _should_continue(self, game_state: GameState) -> bool:
        """检查是否应该继续游戏"""
        active_players = game_state.get_active_players()
        return len(active_players) > 1
    
    def calculate_win_probability(self, hole_cards: List[Card], community_cards: List[Card], 
                                num_opponents: int = 1, num_simulations: int = 1000) -> float:
        """蒙特卡洛计算胜率"""
        wins = 0
        
        for _ in range(num_simulations):
            # 创建新牌堆
            deck = Deck()
            deck.remove_cards(hole_cards + community_cards)
            
            # 为对手发牌
            opponent_hands = []
            for _ in range(num_opponents):
                opponent_hole = [deck.cards.pop(), deck.cards.pop()]
                opponent_hands.append(opponent_hole)
            
            # 补全公共牌
            sim_community = community_cards.copy()
            cards_needed = 5 - len(sim_community)
            for _ in range(cards_needed):
                sim_community.append(deck.cards.pop())
            
            # 比较手牌
            my_hand = hole_cards + sim_community
            my_rank, my_values = HandEvaluator.evaluate_hand(my_hand)
            
            is_winner = True
            for opponent_hole in opponent_hands:
                opponent_hand = opponent_hole + sim_community
                opponent_rank, opponent_values = HandEvaluator.evaluate_hand(opponent_hand)
                
                if HandEvaluator.compare_hands(my_hand, opponent_hand) <= 0:
                    is_winner = False
                    break
            
            if is_winner:
                wins += 1
                
            # 重新洗牌
            deck.reset()
            deck.remove_cards(hole_cards + community_cards)
            random.shuffle(deck.cards)
        
        return wins / num_simulations
    
    def generate_training_data(self, num_hands: int = 1000) -> List[Dict]:
        """生成训练数据"""
        training_data = []
        
        for _ in range(num_hands):
            # 随机初始筹码
            initial_stacks = [random.randint(50, 200) * self.big_blind for _ in range(self.num_players)]
            
            try:
                game_state = self.simulate_hand(initial_stacks)
                training_data.append(game_state.to_dict())
            except Exception as e:
                print(f"模拟出错: {e}")
                continue
        
        return training_data