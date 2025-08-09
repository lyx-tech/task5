import random
import torch
import torch.nn as nn

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.nn.utils.rnn import pad_sequence

class PoetryLanguageModel(nn.Module):
    def __init__(self, embedding_layer, hidden_dim=50, num_layers=2, rnn_type='lstm', dropout=0.5):
        """
        古诗语言模型
        
        参数:
            embedding_layer: 预定义的嵌入层
            hidden_dim: 隐藏层维度
            num_layers: RNN层数
            rnn_type: 'lstm' 或 'gru'
            dropout: dropout概率
        """
        super(PoetryLanguageModel, self).__init__()
        
        # 嵌入层
        self.embedding = embedding_layer
        embed_dim = embedding_layer.embedding_dim
        self.vocab_size = embedding_layer.num_embeddings
        
        # RNN类型选择
        if rnn_type.lower() == 'lstm':
            self.rnn = nn.LSTM(
                embed_dim, hidden_dim, num_layers,
                batch_first=True, dropout=dropout if num_layers > 1 else 0
            )
        elif rnn_type.lower() == 'gru':
            self.rnn = nn.GRU(
                embed_dim, hidden_dim, num_layers,
                batch_first=True, dropout=dropout if num_layers > 1 else 0
            )
        else:
            raise ValueError("RNN类型必须是LSTM或GRU")
            
        # 输出层
        self.fc = nn.Linear(hidden_dim, self.vocab_size)
        self.dropout = nn.Dropout(dropout)
        
        # 特殊标记
        self.pad_id = 0
        self.bos_id = 1
        self.eos_id = 2
        
        # 存储参数
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.rnn_type = rnn_type.lower()
    
    def forward(self, x, hidden=None):
        """
        前向传播
        
        参数:
            x: 输入序列 [batch_size, seq_len]
            hidden: 初始隐藏状态
            
        返回:
            logits: 输出预测 [batch_size, seq_len, vocab_size]
            hidden: 最终隐藏状态
        """
        batch_size = x.size(0)
        
        # 嵌入层
        x = self.embedding(x)
        x = self.dropout(x)
        
        # 初始化隐藏状态
        if hidden is None:
            device = x.device
            if self.rnn_type == 'lstm':
                hidden = (
                    torch.zeros(self.num_layers, batch_size, self.hidden_dim).to(device),
                    torch.zeros(self.num_layers, batch_size, self.hidden_dim).to(device))
            else:
                hidden = torch.zeros(self.num_layers, batch_size, self.hidden_dim).to(device)
        
        # RNN层
        out, hidden = self.rnn(x, hidden)
        out = self.dropout(out)
        
        # 输出层
        logits = self.fc(out)
        
        return logits, hidden
    
    def calculate_perplexity(self, dataloader):
        """
        计算困惑度
        
        参数:
            dataloader: 数据加载器
            
        返回:
            perplexity: 困惑度值
        """
        self.eval()
        total_loss = 0
        total_tokens = 0
        criterion = nn.CrossEntropyLoss(ignore_index=self.pad_id)
        
        with torch.no_grad():
            for inputs, targets in dataloader:
                inputs, targets = inputs.to(self.embedding.weight.device), targets.to(self.embedding.weight.device)
                
                # 前向传播
                outputs, _ = self(inputs)
                
                # 计算损失
                loss = criterion(outputs.view(-1, outputs.size(-1)), targets.view(-1))
                total_loss += loss.item() * targets.size(0) * targets.size(1)
                total_tokens += (targets != self.pad_id).sum().item()
        
        avg_loss = total_loss / total_tokens
        perplexity = np.exp(avg_loss)
        return perplexity
    
    def generate_poem(self, max_len=50, temperature=1.0, start_char=None, random_seed=None):
        """
        随机生成古诗
        
        参数:
            max_len: 生成的最大长度
            temperature: 温度参数(控制生成多样性)
            start_char: 起始字符
            random_seed: 随机种子
            
        返回:
            generated_poem: 生成的古诗字符串
        """
        if random_seed is not None:
            torch.manual_seed(random_seed)
        
        self.eval()
        device = self.embedding.weight.device
        
        # 初始化输入
        if start_char is not None:
            if start_char not in self.char2idx:
                raise ValueError(f"起始字符 '{start_char}' 不在词汇表中")
            current_char = torch.LongTensor([self.char2idx[start_char]]).to(device)
        else:
            current_char = torch.LongTensor([self.bos_id]).to(device)
        
        hidden = None
        generated_chars = []
        
        for _ in range(max_len):
            # 前向传播
            output, hidden = self(current_char.unsqueeze(0), hidden)
            
            # 应用温度采样
            logits = output.squeeze() / temperature
            probs = F.softmax(logits, dim=-1)
            
            # 采样下一个字符
            current_char = torch.multinomial(probs, 1).item()
            
            # 终止条件
            if current_char == self.eos_id:
                break
                
            generated_chars.append(current_char)
            current_char = torch.LongTensor([current_char]).to(device)
            
            # 检查古诗是否自然结束(遇到句号等)
            if self.idx2char.get(current_char.item(), '') in ['。', '！', '？']:
                break
        
        # 转换为字符串并格式化
        poem = ''.join([self.idx2char.get(idx, '') for idx in generated_chars])
        poem = poem.replace('。', '。\n').replace('！', '！\n').replace('？', '？\n')
        
        return poem.strip()
    
    def set_vocab(self, char2idx, idx2char):
        """设置词汇表映射"""
        self.char2idx = char2idx
        self.idx2char = idx2char
        # 确保特殊标记存在
        self.char2idx.setdefault('<BOS>', 1)
        self.char2idx.setdefault('<EOS>', 2)
        self.idx2char.setdefault(1, '<BOS>')
        self.idx2char.setdefault(2, '<EOS>')