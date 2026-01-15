import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict, Any
import numpy as np

class PokerValueNetwork(nn.Module):
    """价值网络 - 评估游戏状态的价值"""
    
    def __init__(self, input_dim: int = 50, hidden_dims: list = [256, 128, 64]):
        super(PokerValueNetwork, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        
        # 构建网络层
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.2)
            ])
            prev_dim = hidden_dim
        
        # 输出层 - 单一价值输出
        layers.append(nn.Linear(prev_dim, 1))
        
        self.network = nn.Sequential(*layers)
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """初始化网络权重"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        return self.network(x)

class PokerPolicyNetwork(nn.Module):
    """策略网络 - 输出动作概率分布"""
    
    def __init__(self, input_dim: int = 50, hidden_dims: list = [256, 128, 64], 
                 action_dim: int = 6):
        super(PokerPolicyNetwork, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.action_dim = action_dim  # fold, check, call, bet, raise, all_in
        
        # 特征提取层
        feature_layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            feature_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.2)
            ])
            prev_dim = hidden_dim
        
        self.feature_extractor = nn.Sequential(*feature_layers)
        
        # 动作概率输出
        self.action_head = nn.Linear(prev_dim, action_dim)
        
        # 下注大小回归（针对bet和raise动作）
        self.bet_size_head = nn.Sequential(
            nn.Linear(prev_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()  # 输出0-1之间的值，表示相对于底池的下注比例
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """初始化网络权重"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """前向传播"""
        features = self.feature_extractor(x)
        
        # 动作概率
        action_logits = self.action_head(features)
        action_probs = F.softmax(action_logits, dim=-1)
        
        # 下注大小
        bet_size = self.bet_size_head(features)
        
        return action_probs, bet_size

class ActorCriticNetwork(nn.Module):
    """Actor-Critic网络 - 结合价值和策略网络"""
    
    def __init__(self, input_dim: int = 50, hidden_dims: list = [256, 128, 64], 
                 action_dim: int = 6):
        super(ActorCriticNetwork, self).__init__()
        
        self.input_dim = input_dim
        self.action_dim = action_dim
        
        # 共享特征提取器
        self.shared_layers = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[0]),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        # Actor分支 (策略)
        self.actor_layers = nn.Sequential(
            nn.Linear(hidden_dims[1], hidden_dims[2]),
            nn.ReLU(),
            nn.Linear(hidden_dims[2], action_dim)
        )
        
        # Critic分支 (价值)
        self.critic_layers = nn.Sequential(
            nn.Linear(hidden_dims[1], hidden_dims[2]),
            nn.ReLU(),
            nn.Linear(hidden_dims[2], 1)
        )
        
        # 下注大小分支
        self.bet_size_layers = nn.Sequential(
            nn.Linear(hidden_dims[1], 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """初始化网络权重"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """前向传播"""
        shared_features = self.shared_layers(x)
        
        # Actor输出
        action_logits = self.actor_layers(shared_features)
        action_probs = F.softmax(action_logits, dim=-1)
        
        # Critic输出
        value = self.critic_layers(shared_features)
        
        # 下注大小输出
        bet_size = self.bet_size_layers(shared_features)
        
        return action_probs, value, bet_size

class DQNNetwork(nn.Module):
    """DQN网络 - Deep Q-Network"""
    
    def __init__(self, input_dim: int = 50, hidden_dims: list = [256, 128, 64], 
                 action_dim: int = 6):
        super(DQNNetwork, self).__init__()
        
        self.input_dim = input_dim
        self.action_dim = action_dim
        
        # 构建网络
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.2)
            ])
            prev_dim = hidden_dim
        
        # 输出层 - Q值
        layers.append(nn.Linear(prev_dim, action_dim))
        
        self.network = nn.Sequential(*layers)
        
        # 对偶网络架构（用于Double DQN）
        self.target_network = None
        
        self._init_weights()
    
    def _init_weights(self):
        """初始化网络权重"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        return self.network(x)
    
    def create_target_network(self):
        """创建目标网络"""
        self.target_network = DQNNetwork(self.input_dim, action_dim=self.action_dim)
        self.target_network.load_state_dict(self.state_dict())
        
        # 冻结目标网络参数
        for param in self.target_network.parameters():
            param.requires_grad = False
    
    def update_target_network(self, tau: float = 0.005):
        """软更新目标网络"""
        if self.target_network is None:
            return
        
        for target_param, param in zip(self.target_network.parameters(), 
                                     self.parameters()):
            target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)

class TransformerPokerNetwork(nn.Module):
    """基于Transformer的扑克网络 - 处理序列化的游戏历史"""
    
    def __init__(self, input_dim: int = 50, d_model: int = 256, nhead: int = 8, 
                 num_layers: int = 4, action_dim: int = 6):
        super(TransformerPokerNetwork, self).__init__()
        
        self.input_dim = input_dim
        self.d_model = d_model
        self.action_dim = action_dim
        
        # 输入投影
        self.input_projection = nn.Linear(input_dim, d_model)
        
        # 位置编码
        self.pos_encoding = nn.Parameter(torch.randn(1000, d_model))
        
        # Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 输出头
        self.action_head = nn.Linear(d_model, action_dim)
        self.value_head = nn.Linear(d_model, 1)
        self.bet_size_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """初始化权重"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        前向传播
        Args:
            x: (batch_size, seq_len, input_dim) 序列化的游戏状态
            mask: (batch_size, seq_len) 注意力掩码
        """
        batch_size, seq_len, _ = x.shape
        
        # 输入投影和位置编码
        x = self.input_projection(x)
        x = x + self.pos_encoding[:seq_len, :].unsqueeze(0)
        
        # Transformer编码
        if mask is not None:
            # 创建注意力掩码
            attn_mask = mask.bool()
        else:
            attn_mask = None
        
        transformer_out = self.transformer(x, src_key_padding_mask=attn_mask)
        
        # 使用最后一个时间步的输出
        last_hidden = transformer_out[:, -1, :]
        
        # 输出预测
        action_logits = self.action_head(last_hidden)
        action_probs = F.softmax(action_logits, dim=-1)
        
        value = self.value_head(last_hidden)
        bet_size = self.bet_size_head(last_hidden)
        
        return action_probs, value, bet_size

class PokerNetworkFactory:
    """网络工厂类 - 用于创建不同类型的网络"""
    
    @staticmethod
    def create_network(network_type: str, config: Dict[str, Any]) -> nn.Module:
        """
        创建指定类型的网络
        Args:
            network_type: 网络类型 ('value', 'policy', 'actor_critic', 'dqn', 'transformer')
            config: 网络配置参数
        """
        input_dim = config.get('input_dim', 50)
        hidden_dims = config.get('hidden_dims', [256, 128, 64])
        action_dim = config.get('action_dim', 6)
        
        if network_type == 'value':
            return PokerValueNetwork(input_dim, hidden_dims)
        
        elif network_type == 'policy':
            return PokerPolicyNetwork(input_dim, hidden_dims, action_dim)
        
        elif network_type == 'actor_critic':
            return ActorCriticNetwork(input_dim, hidden_dims, action_dim)
        
        elif network_type == 'dqn':
            return DQNNetwork(input_dim, hidden_dims, action_dim)
        
        elif network_type == 'transformer':
            d_model = config.get('d_model', 256)
            nhead = config.get('nhead', 8)
            num_layers = config.get('num_layers', 4)
            return TransformerPokerNetwork(input_dim, d_model, nhead, num_layers, action_dim)
        
        else:
            raise ValueError(f"不支持的网络类型: {network_type}")
    
    @staticmethod
    def get_default_config(network_type: str) -> Dict[str, Any]:
        """获取默认配置"""
        base_config = {
            'input_dim': 50,
            'hidden_dims': [256, 128, 64],
            'action_dim': 6
        }
        
        if network_type == 'transformer':
            base_config.update({
                'd_model': 256,
                'nhead': 8,
                'num_layers': 4
            })
        
        return base_config