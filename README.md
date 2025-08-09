# 任务五：基于神经网络的语言模型

## 一、实验概述

### 1.1 实验背景

用LSTM、GRU来训练字符级的语言模型，计算困惑度

### 1.2 实验目标

（1）实现基于LSTM和GRU的字符级语言模型，在唐诗数据集上训练两种模型的性能

（2）了解困惑度、文本生成等知识

## 二、实验设计与实现

### 2.1 数据预处理

首先对原始唐诗文本进行清洗，去除杂质字符并保留中文字符和标点；然后构建词汇表，统计字符频率并建立字符与ID的映射关系，同时添加特殊标记（填充标记、开始符、结束符、未知字符、诗句分隔符）；最后将每行诗歌转换为包含起止标记的ID序列，并进行填充对齐，形成模型可处理的批量数据。整个过程通过PoetryEmbedding和PoetryDataset类实现，最终生成适用于训练的数据加载器。

### 2.2 配置参数

训练轮次为50，学习率为0.001

```
class Config:
    iter_times = 50
    embedding_dim = 50
    hidden_dim = 512
    num_layers = 2
    dropout = 0.5
    learning_rate = 0.001
    batch_size = 1  
    val_ratio = 0.2 
```

### 2.3 PoetryLanguage模型

本实验的核心是`PoetryLanguageModel`类，这是一个基于循环神经网络(RNN)的字符级语言模型。模型支持LSTM和GRU两种RNN变体，能够学习唐诗的统计特征并生成新的古诗文本。

#### 2.3.1 模型架构

模型采用经典的序列到序列(Seq2Seq)结构，主要包括嵌入层、循环神经网络层（LSTM或GRU作为核心网络）、输出层。

```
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
```

#### 2.3.2  困惑度计算

困惑度（Perplexity）是语言模型的核心评估指标，衡量模型预测下一个字符的不确定性。计算公式为：

$$
Perplexity=exp\Big(\frac{1}{N}\sum_{​i=1}^{N}−logP(w_i​∣w_{<i}​)\Big)
$$

```
def calculate_perplexity(self, dataloader):
    self.eval()
    total_loss, total_tokens = 0, 0
    criterion = nn.CrossEntropyLoss(ignore_index=self.pad_id)  # 忽略填充符

    with torch.no_grad():
        for inputs, targets in dataloader:
            outputs, _ = self(inputs)
            loss = criterion(outputs.view(-1, outputs.size(-1)), targets.view(-1))
            total_loss += loss.item() * targets.numel()  # 累计损失
            total_tokens += (targets != self.pad_id).sum().item()  # 有效字符数

    avg_loss = total_loss / total_tokens
    return np.exp(avg_loss)  # 困惑度 = exp(平均损失)
```

#### 2.3.3 文本生成

模型支持随机生成或指定起始字符生成古诗，通过温度参数控制生成多样性。温度参数大于1可增加多样性，小于1则降低多样性。

```
def generate_poem(self, max_len=50, temperature=1.0, start_char=None):
    self.eval()
    device = self.embedding.weight.device
    current_char = torch.LongTensor([self.bos_id]).to(device)  # 默认从<BOS>开始
    if start_char:  # 若指定起始字符
        current_char = torch.LongTensor([self.char2idx[start_char]]).to(device)

    hidden = None
    generated_chars = []

    for _ in range(max_len):
        # 预测下一个字符
        logits, hidden = self(current_char.unsqueeze(0), hidden)
        probs = F.softmax(logits.squeeze() / temperature, dim=-1)
        next_char = torch.multinomial(probs, 1).item()

        if next_char == self.eos_id:  # 遇到<EOS>终止
            break
        generated_chars.append(next_char)
        current_char = torch.LongTensor([next_char]).to(device)

    # 转换为文本并格式化
    poem = ''.join([self.idx2char.get(c, '') for c in generated_chars])
    return poem.replace('。', '。\n').strip()
```

## 三、实验结果

训练损失稳步下降，LSTM收敛较快，而GRU梯度简化结构使其损失较低。训练损失明显低于验证损失，模型容易记住训练集中的局部模式（例如高频词组合），但泛化到验证集时表现下降。初始困惑度高达1000+，最终降至800左右，说明模型从近乎随机预测进步到能捕捉部分古诗规律（仍有提升空间）。GRU只有更新门和重置门，参数量更少，在相同epoch下能更快拟合训练数据（训练准确率更高）。而最后生成的文本和困惑度效果不好，未完全解决古诗生成难点，局部特性（如词语搭配）容易学习，而全局诗律（平仄、押韵）还需要更精细的建模。

![output](D:\VSWorkSpace\Python\git-task5\output\output.png)

![8097aec0e57b1e9e7e3825527b124c50](D:\xwechat_files\wxid_ibguko4logw522_e810\temp\RWTemp\2025-08\bf05c55ee2bea68e8a2f7dc06b345a04\8097aec0e57b1e9e7e3825527b124c50.png)
