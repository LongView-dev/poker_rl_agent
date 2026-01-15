import json
import torch
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path
import logging
from tqdm import tqdm
import matplotlib.pyplot as plt
from dataclasses import dataclass
from datetime import datetime

from ..models.rl_agent import PPOAgent, DQNAgent, AgentFactory
from ..core.poker_simulator import PokerSimulator
from ..core.game_state import GameState, Action
from ..features.feature_extractor import FeatureExtractor
from ..analysis.equity_calculator import EquityCalculator
from ..analysis.bluff_detector import BluffDetector

@dataclass
class TrainingMetrics:
    """训练指标"""
    episode: int
    total_reward: float
    win_rate: float
    average_pot_size: float
    bluff_success_rate: float
    loss: float
    epsilon: Optional[float] = None

class PokerTrainer:
    """扑克训练器"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 设置日志
        self.setup_logging()
        
        # 创建智能体
        agent_config = config.get('agent', {})
        agent_type = agent_config.get('type', 'ppo')
        self.agent = AgentFactory.create_agent(agent_type, agent_config)
        
        # 创建模拟器
        simulator_config = config.get('simulator', {})
        self.simulator = PokerSimulator(**simulator_config)
        
        # 创建分析工具
        self.feature_extractor = FeatureExtractor()
        self.equity_calculator = EquityCalculator()
        self.bluff_detector = BluffDetector()
        
        # 训练参数
        self.num_episodes = config.get('num_episodes', 1000)
        self.save_freq = config.get('save_freq', 100)
        self.eval_freq = config.get('eval_freq', 50)
        
        # 存储路径
        self.save_dir = Path(config.get('save_dir', 'checkpoints'))
        self.save_dir.mkdir(exist_ok=True)
        
        # 训练指标
        self.training_metrics: List[TrainingMetrics] = []
        
        # 对手配置
        self.num_opponents = config.get('num_opponents', 5)
        self.initial_stack_size = config.get('initial_stack_size', 100)
    
    def setup_logging(self):
        """设置日志"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('training.log'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
    
    def train(self):
        """主训练循环"""
        self.logger.info("开始训练德州扑克RL智能体")
        self.logger.info(f"总训练回合: {self.num_episodes}")
        self.logger.info(f"设备: {self.device}")
        
        for episode in tqdm(range(self.num_episodes), desc="训练进度"):
            # 训练一个回合
            metrics = self.train_episode(episode)
            self.training_metrics.append(metrics)
            
            # 记录指标
            if episode % 10 == 0:
                self.logger.info(
                    f"Episode {episode}: "
                    f"Reward={metrics.total_reward:.2f}, "
                    f"Win Rate={metrics.win_rate:.3f}, "
                    f"Loss={metrics.loss:.4f}"
                )
            
            # 评估智能体
            if episode % self.eval_freq == 0 and episode > 0:
                eval_results = self.evaluate()
                self.logger.info(f"评估结果: {eval_results}")
            
            # 保存模型
            if episode % self.save_freq == 0 and episode > 0:
                self.save_checkpoint(episode)
        
        # 训练完成后的最终保存和分析
        self.save_checkpoint(self.num_episodes)
        self.plot_training_metrics()
        self.logger.info("训练完成")
    
    def train_episode(self, episode: int) -> TrainingMetrics:
        """训练一个回合（PPO 自博弈最小闭环）"""
        # 初始化游戏
        initial_stacks = [self.initial_stack_size] * (self.num_opponents + 1)
        agent_player_id = 0

        # 清空上一个回合的轨迹
        if hasattr(self.agent, 'experiences'):
            self.agent.experiences.clear()

        # 在模拟器中让智能体参与决策并收集轨迹（奖励占位，结尾统一赋值）
        game_state = self.simulator.simulate_hand(
            initial_stacks,
            agent=self.agent,
            agent_player_id=agent_player_id,
            training=True,
        )

        # 计算最终奖励，并赋给最后一个时间步（演示用的简化奖励分配）
        final_reward = self.calculate_final_reward(game_state, agent_player_id)
        if hasattr(self.agent, 'experiences') and len(self.agent.experiences) > 0:
            self.agent.experiences[-1].reward += final_reward
            self.agent.experiences[-1].done = True
        total_reward = final_reward

        # 更新智能体
        update_info = {}
        if hasattr(self.agent, 'update'):
            update_info = self.agent.update()

        # 计算指标
        agent_player = game_state.get_player_by_id(agent_player_id)
        win_rate = 1.0 if agent_player and agent_player.stack_size > self.initial_stack_size else 0.0
        bluff_success_rate = 0.0  # 演示闭环未统计诈唬

        metrics = TrainingMetrics(
            episode=episode,
            total_reward=total_reward,
            win_rate=win_rate,
            average_pot_size=game_state.pot_size,
            bluff_success_rate=bluff_success_rate,
            loss=update_info.get('total_loss', 0.0),
            epsilon=update_info.get('epsilon')
        )

        return metrics
    
    def calculate_reward(self, game_state: GameState, action, player_id: int) -> float:
        """计算奖励函数"""
        player = game_state.get_player_by_id(player_id)
        if not player:
            return -1.0
        
        reward = 0.0
        
        # 基础奖励：根据行动类型
        if action.action == Action.FOLD:
            reward -= 0.1  # 轻微惩罚弃牌
        elif action.action in [Action.BET, Action.RAISE]:
            # 根据胜率给予奖励
            if player.hole_cards:
                equity = self.equity_calculator.calculate_equity(
                    player.hole_cards, game_state.community_cards, 
                    num_opponents=len(game_state.get_active_players()) - 1
                )
                if equity['equity'] > 0.6:
                    reward += 0.3  # 强牌下注奖励
                else:
                    reward += 0.1  # 诈唬潜在奖励
        
        # 位置奖励
        position_bonus = self.get_position_bonus(player.position)
        reward += position_bonus * 0.1
        
        # 底池大小相关奖励
        pot_ratio = action.amount / max(game_state.pot_size, game_state.big_blind)
        if 0.5 <= pot_ratio <= 1.0:  # 合理的下注大小
            reward += 0.1
        
        return reward
    
    def calculate_final_reward(self, game_state: GameState, player_id: int) -> float:
        """计算最终奖励"""
        player = game_state.get_player_by_id(player_id)
        if not player:
            return -10.0
        
        # 基于最终筹码量的奖励
        stack_change = player.stack_size - self.initial_stack_size
        reward = stack_change / self.initial_stack_size  # 标准化
        
        # 获胜奖励
        if player.stack_size > self.initial_stack_size:
            reward += 1.0
        elif player.stack_size < self.initial_stack_size * 0.5:
            reward -= 1.0  # 大幅亏损惩罚
        
        return reward
    
    def get_position_bonus(self, position) -> float:
        """根据位置给予奖励"""
        from ..core.game_state import Position
        position_values = {
            Position.BUTTON: 1.0,
            Position.CUTOFF: 0.8,
            Position.MIDDLE_POSITION: 0.5,
            Position.UNDER_THE_GUN: 0.3,
            Position.BIG_BLIND: 0.2,
            Position.SMALL_BLIND: 0.1
        }
        return position_values.get(position, 0.5)
    
    def check_bluff_success(self, game_state: GameState, action) -> bool:
        """检查诈唬是否成功（简化实现）"""
        # 简化：如果下注后对手数量减少，认为诈唬成功
        active_before = len(game_state.get_active_players())
        return active_before > 2  # 简化逻辑
    
    def evaluate(self, num_eval_games: int = 100) -> Dict[str, float]:
        """评估智能体性能"""
        self.logger.info("开始评估智能体...")
        
        wins = 0
        total_profit = 0.0
        total_games = 0
        
        for _ in range(num_eval_games):
            try:
                # 生成测试游戏
                initial_stacks = [self.initial_stack_size] * (self.num_opponents + 1)
                game_state = self.simulator.simulate_hand(initial_stacks)
                
                # 评估智能体表现
                agent_player = game_state.get_player_by_id(0)
                if agent_player:
                    profit = agent_player.stack_size - self.initial_stack_size
                    total_profit += profit
                    
                    if profit > 0:
                        wins += 1
                
                total_games += 1
                
            except Exception as e:
                self.logger.warning(f"评估游戏出错: {e}")
                continue
        
        if total_games == 0:
            return {"error": "no valid games"}
        
        return {
            "win_rate": wins / total_games,
            "average_profit": total_profit / total_games,
            "total_games": total_games,
            "roi": (total_profit / total_games) / self.initial_stack_size
        }
    
    def save_checkpoint(self, episode: int):
        """保存检查点"""
        checkpoint = {
            'episode': episode,
            'model_state_dict': self.agent.network.state_dict() if hasattr(self.agent, 'network') else None,
            'optimizer_state_dict': self.agent.optimizer.state_dict() if hasattr(self.agent, 'optimizer') else None,
            'config': self.config,
            'training_metrics': [vars(m) for m in self.training_metrics],
            'timestamp': datetime.now().isoformat()
        }
        
        checkpoint_path = self.save_dir / f"checkpoint_episode_{episode}.pt"
        torch.save(checkpoint, checkpoint_path)
        self.logger.info(f"保存检查点: {checkpoint_path}")
        
        # 保存配置
        config_path = self.save_dir / "config.json"
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(self.config, f, indent=2, ensure_ascii=False)
    
    def load_checkpoint(self, checkpoint_path: str):
        """加载检查点"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        if hasattr(self.agent, 'network') and checkpoint['model_state_dict']:
            self.agent.network.load_state_dict(checkpoint['model_state_dict'])
        
        if hasattr(self.agent, 'optimizer') and checkpoint['optimizer_state_dict']:
            self.agent.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        self.logger.info(f"加载检查点: {checkpoint_path}")
        return checkpoint
    
    def plot_training_metrics(self):
        """绘制训练指标"""
        if not self.training_metrics:
            return
        
        episodes = [m.episode for m in self.training_metrics]
        rewards = [m.total_reward for m in self.training_metrics]
        win_rates = [m.win_rate for m in self.training_metrics]
        losses = [m.loss for m in self.training_metrics]
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # 奖励曲线
        ax1.plot(episodes, rewards)
        ax1.set_title('训练奖励')
        ax1.set_xlabel('Episode')
        ax1.set_ylabel('Total Reward')
        ax1.grid(True)
        
        # 胜率曲线
        window_size = min(50, len(win_rates))
        if window_size > 1:
            smoothed_win_rates = np.convolve(win_rates, np.ones(window_size)/window_size, mode='valid')
            ax2.plot(episodes[window_size-1:], smoothed_win_rates)
        ax2.set_title('胜率 (50期移动平均)')
        ax2.set_xlabel('Episode')
        ax2.set_ylabel('Win Rate')
        ax2.grid(True)
        
        # 损失曲线
        ax3.plot(episodes, losses)
        ax3.set_title('训练损失')
        ax3.set_xlabel('Episode')
        ax3.set_ylabel('Loss')
        ax3.grid(True)
        
        # 诈唬成功率
        bluff_rates = [m.bluff_success_rate for m in self.training_metrics]
        ax4.plot(episodes, bluff_rates)
        ax4.set_title('诈唬成功率')
        ax4.set_xlabel('Episode')
        ax4.set_ylabel('Bluff Success Rate')
        ax4.grid(True)
        
        plt.tight_layout()
        plt.savefig(self.save_dir / 'training_metrics.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        self.logger.info("训练指标图表已保存")

def create_default_training_config() -> Dict[str, Any]:
    """创建默认训练配置"""
    return {
        'num_episodes': 1000,
        'save_freq': 100,
        'eval_freq': 50,
        'save_dir': 'checkpoints',
        'num_opponents': 5,
        'initial_stack_size': 100,
        
        'agent': {
            'type': 'ppo',
            'network': {
                'input_dim': 50,
                'hidden_dims': [256, 128, 64],
                'action_dim': 6
            },
            'learning_rate': 3e-4,
            'gamma': 0.99,
            'gae_lambda': 0.95,
            'clip_epsilon': 0.2,
            'entropy_coef': 0.01,
            'value_coef': 0.5,
            'max_grad_norm': 0.5,
            'ppo_epochs': 4,
            'min_batch_size': 64
        },
        
        'simulator': {
            'num_players': 6,
            'small_blind': 1.0,
            'big_blind': 2.0
        }
    }