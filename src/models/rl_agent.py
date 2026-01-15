import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from collections import deque
import random
from dataclasses import dataclass

from .neural_networks import ActorCriticNetwork, DQNNetwork, PokerNetworkFactory
from ..core.game_state import GameState, Action
from ..features.feature_extractor import FeatureExtractor

@dataclass
class Experience:
    """经验回放数据结构"""
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool
    action_probs: Optional[np.ndarray] = None
    value: Optional[float] = None

class ReplayBuffer:
    """经验回放缓冲区"""

    def __init__(self, capacity: int = 10000):
        self.buffer = deque(maxlen=capacity)
        self.capacity = capacity

    def push(self, experience: Experience):
        """添加经验"""
        self.buffer.append(experience)

    def sample(self, batch_size: int) -> List[Experience]:
        """采样批次经验"""
        return random.sample(self.buffer, min(batch_size, len(self.buffer)))

    def __len__(self):
        return len(self.buffer)

class PPOAgent:
    """PPO智能体"""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 网络配置
        network_config = config.get('network', {})
        self.network = ActorCriticNetwork(**network_config).to(self.device)

        # 优化器
        self.optimizer = optim.Adam(self.network.parameters(),
                                  lr=config.get('learning_rate', 3e-4))

        # PPO参数
        self.gamma = config.get('gamma', 0.99)
        self.gae_lambda = config.get('gae_lambda', 0.95)
        self.clip_epsilon = config.get('clip_epsilon', 0.2)
        self.entropy_coef = config.get('entropy_coef', 0.01)
        self.value_coef = config.get('value_coef', 0.5)
        self.max_grad_norm = config.get('max_grad_norm', 0.5)

        # 特征提取器
        self.feature_extractor = FeatureExtractor()

        # 经验存储
        self.experiences = []

    def select_action(self, game_state: GameState, player_id: int,
                     training: bool = True) -> Tuple[int, float, Dict[str, Any]]:
        """
        选择动作（带动作合法掩码）。
        Args:
            game_state: 游戏状态
            player_id: 玩家ID
            training: 是否在训练模式
        Returns:
            (动作索引, 下注大小, 额外信息)
        """
        # 提取特征
        features = self.feature_extractor.extract_features(game_state, player_id)
        state_tensor = torch.FloatTensor(features).unsqueeze(0).to(self.device)

        with torch.set_grad_enabled(training):
            action_probs_raw, value, bet_size = self.network(state_tensor)

        # 应用动作合法掩码并重归一化
        mask = self._compute_action_mask(game_state, player_id)  # (action_dim,)
        probs = action_probs_raw.squeeze(0)
        masked_probs = probs * mask
        total = masked_probs.sum()
        if total.item() <= 1e-8:
            # 兜底：若全为0，则优先CHECK，否则FOLD，否则均匀随机一个可行动作
            fallback = torch.zeros_like(mask)
            if mask[1] > 0:
                fallback[1] = 1.0
            elif mask[0] > 0:
                fallback[0] = 1.0
            else:
                # 如果依旧没有，允许所有动作均匀选择（极端兜底）
                fallback = torch.ones_like(mask) / mask.numel()
            masked_probs = fallback
            total = masked_probs.sum()
        masked_probs = masked_probs / total

        # 采样/选择动作
        if training:
            action_dist = torch.distributions.Categorical(masked_probs)
            action = action_dist.sample()
            action_log_prob = action_dist.log_prob(action)
        else:
            action = torch.argmax(masked_probs, dim=-1)
            action_log_prob = None

        action_idx = int(action.item())
        bet_size_value = float(bet_size.item())

        # 将相对下注大小转换为实际金额
        actual_bet_size = self._convert_bet_size(game_state, bet_size_value)

        extra_info = {
            'action_probs': masked_probs.detach().cpu().numpy(),  # 存储用于采样的分布
            'value': float(value.item()),
            'action_log_prob': float(action_log_prob.item()) if action_log_prob is not None else None
        }

        return action_idx, actual_bet_size, extra_info

    def _convert_bet_size(self, game_state: GameState, relative_size: float) -> float:
        """将相对下注大小转换为实际金额（用于 bet/raise/all_in 的比例基准）。"""
        pot_size = float(game_state.pot_size)
        big_blind = float(game_state.big_blind)

        # 基础下注大小 (相对于底池)
        base_bet = pot_size * float(relative_size)

        # 合理范围裁剪：至少为当前跟注额或大盲，至多为2倍底池
        min_bet = max(float(game_state.current_bet), big_blind)
        max_bet = pot_size * 2.0 if pot_size > 0 else big_blind * 4.0

        return max(min_bet, min(base_bet, max_bet))

    def _compute_action_mask(self, game_state: GameState, player_id: int) -> torch.Tensor:
        """根据当前状态计算离散动作的合法掩码，返回形状为 (action_dim,) 的0/1张量。
        动作顺序: [FOLD, CHECK, CALL, BET, RAISE, ALL_IN]
        简化规则：
        - 有待跟注额: CHECK 不合法；CALL 需 stack>=to_call；RAISE 需 stack>to_call；ALL_IN 需 stack>0。
        - 无待跟注额: CHECK 合法；CALL 不合法；BET 合法（stack>0）；RAISE 视为不合法（与 BET 冲突）。
        - FOLD 总是允许（演示简化）。
        """
        action_dim = 6
        mask = torch.zeros(action_dim, device=self.device)
        player = game_state.get_player_by_id(player_id)
        if player is None or player.has_folded or not player.is_active:
            mask[0] = 1.0
            return mask

        to_call = max(0.0, float(game_state.current_bet))
        has_to_call = to_call > 0.0
        stack = float(player.stack_size)
        has_stack = stack > 0.0

        # FOLD 始终允许（简化）
        mask[0] = 1.0

        if has_to_call:
            mask[1] = 0.0  # CHECK
            mask[2] = 1.0 if stack >= to_call and has_stack else 0.0  # CALL
            mask[3] = 0.0  # BET
            mask[4] = 1.0 if stack > to_call else 0.0  # RAISE
            mask[5] = 1.0 if has_stack else 0.0  # ALL_IN
        else:
            mask[1] = 1.0  # CHECK
            mask[2] = 0.0  # CALL
            mask[3] = 1.0 if has_stack else 0.0  # BET
            mask[4] = 0.0  # RAISE
            mask[5] = 1.0 if has_stack else 0.0  # ALL_IN

        return mask

    def store_experience(self, state: np.ndarray, action: int, reward: float,
                        next_state: np.ndarray, done: bool, **kwargs):
        """存储经验"""
        experience = Experience(
            state=state,
            action=action,
            reward=reward,
            next_state=next_state,
            done=done,
            action_probs=kwargs.get('action_probs'),
            value=kwargs.get('value')
        )
        self.experiences.append(experience)

    def update(self) -> Dict[str, float]:
        """PPO更新"""
        if len(self.experiences) < self.config.get('min_batch_size', 64):
            return {}

        # 计算优势函数
        advantages, returns = self._compute_advantages()

        # 准备训练数据
        states = torch.FloatTensor([exp.state for exp in self.experiences]).to(self.device)
        actions = torch.LongTensor([exp.action for exp in self.experiences]).to(self.device)
        old_log_probs = torch.FloatTensor([exp.action_probs[exp.action]
                                         for exp in self.experiences]).log().to(self.device)
        advantages = torch.FloatTensor(advantages).to(self.device)
        returns = torch.FloatTensor(returns).to(self.device)

        # 标准化优势
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # PPO更新
        total_loss = 0
        actor_loss_total = 0
        critic_loss_total = 0
        entropy_loss_total = 0

        for epoch in range(self.config.get('ppo_epochs', 4)):
            # 前向传播
            action_probs, values, _ = self.network(states)

            # 计算当前策略的log概率
            action_dist = torch.distributions.Categorical(action_probs)
            new_log_probs = action_dist.log_prob(actions)
            entropy = action_dist.entropy().mean()

            # 重要性采样比率
            ratio = torch.exp(new_log_probs - old_log_probs)

            # 计算代理目标
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * advantages
            actor_loss = -torch.min(surr1, surr2).mean()

            # 价值函数损失
            critic_loss = nn.MSELoss()(values.squeeze(), returns)

            # 熵损失
            entropy_loss = -self.entropy_coef * entropy

            # 总损失
            loss = actor_loss + self.value_coef * critic_loss + entropy_loss

            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
            self.optimizer.step()

            total_loss += loss.item()
            actor_loss_total += actor_loss.item()
            critic_loss_total += critic_loss.item()
            entropy_loss_total += entropy_loss.item()

        # 清空经验
        self.experiences.clear()

        num_epochs = self.config.get('ppo_epochs', 4)
        return {
            'total_loss': total_loss / num_epochs,
            'actor_loss': actor_loss_total / num_epochs,
            'critic_loss': critic_loss_total / num_epochs,
            'entropy_loss': entropy_loss_total / num_epochs
        }

    def _compute_advantages(self) -> Tuple[List[float], List[float]]:
        """计算GAE优势函数"""
        values = []
        rewards = []
        dones = []

        for exp in self.experiences:
            values.append(exp.value if exp.value is not None else 0.0)
            rewards.append(exp.reward)
            dones.append(exp.done)

        # 计算折扣奖励
        returns = []
        advantages = []

        gae = 0
        for i in reversed(range(len(rewards))):
            if i == len(rewards) - 1:
                next_value = 0
            else:
                next_value = values[i + 1]

            delta = rewards[i] + self.gamma * next_value * (1 - dones[i]) - values[i]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[i]) * gae
            advantages.insert(0, gae)
            returns.insert(0, gae + values[i])

        return advantages, returns

class DQNAgent:
    """DQN智能体"""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 网络
        network_config = config.get('network', {})
        self.q_network = DQNNetwork(**network_config).to(self.device)
        self.q_network.create_target_network()

        # 优化器
        self.optimizer = optim.Adam(self.q_network.parameters(),
                                  lr=config.get('learning_rate', 1e-3))

        # DQN参数
        self.gamma = config.get('gamma', 0.99)
        self.epsilon = config.get('epsilon_start', 1.0)
        self.epsilon_end = config.get('epsilon_end', 0.1)
        self.epsilon_decay = config.get('epsilon_decay', 0.995)
        self.target_update_freq = config.get('target_update_freq', 100)

        # 经验回放
        self.replay_buffer = ReplayBuffer(config.get('buffer_size', 10000))
        self.batch_size = config.get('batch_size', 32)

        # 特征提取器
        self.feature_extractor = FeatureExtractor()

        self.step_count = 0

    def select_action(self, game_state: GameState, player_id: int,
                     training: bool = True) -> Tuple[int, float]:
        """选择动作"""
        # ε-贪婪策略
        if training and random.random() < self.epsilon:
            action = random.randint(0, self.q_network.action_dim - 1)
        else:
            features = self.feature_extractor.extract_features(game_state, player_id)
            state_tensor = torch.FloatTensor(features).unsqueeze(0).to(self.device)

            with torch.no_grad():
                q_values = self.q_network(state_tensor)
                action = torch.argmax(q_values, dim=-1).item()

        # 简单的下注大小策略
        bet_size = self._get_bet_size(game_state, action)

        return action, bet_size

    def _get_bet_size(self, game_state: GameState, action: int) -> float:
        """根据动作确定下注大小"""
        if action in [3, 4]:  # bet, raise
            return game_state.big_blind * random.choice([1, 2, 3])
        return 0.0

    def store_experience(self, state: np.ndarray, action: int, reward: float,
                        next_state: np.ndarray, done: bool):
        """存储经验"""
        experience = Experience(state, action, reward, next_state, done)
        self.replay_buffer.push(experience)

    def update(self) -> Dict[str, float]:
        """DQN更新"""
        if len(self.replay_buffer) < self.batch_size:
            return {}

        # 采样批次
        batch = self.replay_buffer.sample(self.batch_size)

        states = torch.FloatTensor([exp.state for exp in batch]).to(self.device)
        actions = torch.LongTensor([exp.action for exp in batch]).to(self.device)
        rewards = torch.FloatTensor([exp.reward for exp in batch]).to(self.device)
        next_states = torch.FloatTensor([exp.next_state for exp in batch]).to(self.device)
        dones = torch.BoolTensor([exp.done for exp in batch]).to(self.device)

        # 当前Q值
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))

        # 目标Q值
        with torch.no_grad():
            next_q_values = self.q_network.target_network(next_states).max(1)[0]
            target_q_values = rewards + (self.gamma * next_q_values * (~dones))

        # 损失计算
        loss = nn.MSELoss()(current_q_values.squeeze(), target_q_values)

        # 反向传播
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # 更新目标网络
        self.step_count += 1
        if self.step_count % self.target_update_freq == 0:
            self.q_network.update_target_network()

        # ε衰减
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

        return {'loss': loss.item(), 'epsilon': self.epsilon}

class AgentFactory:
    """智能体工厂"""

    @staticmethod
    def create_agent(agent_type: str, config: Dict[str, Any]):
        """创建智能体"""
        if agent_type == 'ppo':
            return PPOAgent(config)
        elif agent_type == 'dqn':
            return DQNAgent(config)
        else:
            raise ValueError(f"不支持的智能体类型: {agent_type}")

    @staticmethod
    def get_default_config(agent_type: str) -> Dict[str, Any]:
        """获取默认配置"""
        base_config = {
            'network': {
                'input_dim': 50,
                'hidden_dims': [256, 128, 64],
                'action_dim': 6
            },
            'learning_rate': 3e-4,
            'gamma': 0.99
        }

        if agent_type == 'ppo':
            base_config.update({
                'gae_lambda': 0.95,
                'clip_epsilon': 0.2,
                'entropy_coef': 0.01,
                'value_coef': 0.5,
                'max_grad_norm': 0.5,
                'ppo_epochs': 4,
                'min_batch_size': 64
            })
        elif agent_type == 'dqn':
            base_config.update({
                'epsilon_start': 1.0,
                'epsilon_end': 0.1,
                'epsilon_decay': 0.995,
                'target_update_freq': 100,
                'buffer_size': 10000,
                'batch_size': 32
            })

        return base_config