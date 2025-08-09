import matplotlib
from matplotlib import pyplot as plt
import numpy as np
from model import PoetryLanguageModel
from preprocessing import get_data_loader
import torch
import torch.nn as nn
import sys
import io
from tqdm.auto import tqdm

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

class Config:
    iter_times = 50
    embedding_dim = 50
    hidden_dim = 512
    num_layers = 2
    dropout = 0.5
    learning_rate = 0.001
    batch_size = 1  
    val_ratio = 0.2  

def train_and_evaluate():
    # 初始化配置
    config = Config()
    
    # 准备数据（返回训练集和验证集）
    train_loader, val_loader, embedding = get_data_loader(
        "D:/VSWorkSpace/Python/git-task5/poetryFromTang.txt",
        batch_size=config.batch_size,
        val_ratio=config.val_ratio
    )
    
    # 创建两种模型
    lstm_model = create_model(embedding, config, rnn_type='lstm')
    gru_model = create_model(embedding, config, rnn_type='gru')
    
    # 训练并记录指标
    print("=== Training LSTM Model ===")
    lstm_history = train_model(lstm_model, train_loader, val_loader, config)
    
    print("\n=== Training GRU Model ===")
    gru_history = train_model(gru_model, train_loader, val_loader, config)
    
    # 可视化对比
    plot_comparison(lstm_history, gru_history)
    
    # 生成诗歌示例
    generate_examples(lstm_model, gru_model)

def create_model(embedding, config, rnn_type):
    """创建指定类型的模型"""
    embedding_layer = nn.Embedding(
        num_embeddings=embedding.vocab_size,
        embedding_dim=config.embedding_dim,
        padding_idx=embedding.char2idx['<PAD>']
    )
    model = PoetryLanguageModel(
        embedding_layer=embedding_layer,
        hidden_dim=config.hidden_dim,
        num_layers=config.num_layers,
        rnn_type=rnn_type,
        dropout=config.dropout
    )
    model.set_vocab(embedding.char2idx, embedding.idx2char)
    return model

def train_model(model, train_loader, val_loader, config):
    """训练单个模型并返回历史指标"""
    # 优化配置
    optimizer = torch.optim.AdamW(  # 改用AdamW
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=1e-3,  # 增大权重衰减
        betas=(0.9, 0.98)   # 调整动量参数
    )

    # 学习率调度
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,         # 学习率衰减因子
        patience=3,         # 适当增加耐心值
        threshold=0.001,    # 设置最小改善阈值
        min_lr=1e-6         # 设置最小学习率
    )

    # 损失函数（添加标签平滑）
    criterion = nn.CrossEntropyLoss(
        ignore_index=model.pad_id,
        label_smoothing=0.1  # 添加10%的标签平滑
    )
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_perplexity': []
    }

    for epoch in range(config.iter_times):
        # === 训练阶段 ===
        model.train()
        epoch_loss = 0
        correct_chars = 0
        total_chars = 0
        
        for inputs, targets in tqdm(train_loader, desc=f'Epoch {epoch+1}'):
            optimizer.zero_grad()
            outputs, _ = model(inputs)
            
            loss = criterion(outputs.view(-1, outputs.size(-1)), targets.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            # 计算准确率
            _, predicted = torch.max(outputs, dim=-1)
            mask = (targets != model.pad_id)
            correct_chars += (predicted[mask] == targets[mask]).sum().item()
            total_chars += mask.sum().item()
            epoch_loss += loss.item()
        
        # === 验证阶段 ===
        val_loss, val_perplexity = evaluate(model, val_loader, criterion)
        scheduler.step(val_loss)
        
        # 记录指标
        history['train_loss'].append(epoch_loss / len(train_loader))
        history['train_acc'].append(correct_chars / total_chars)
        history['val_loss'].append(val_loss)
        history['val_perplexity'].append(val_perplexity)
        
        # 始终保存最佳模型（基于验证损失）
        if val_loss == min(history['val_loss']):
            torch.save(model.state_dict(), f'best_{model.rnn_type}_model.pth')
        
        print(f"[{model.rnn_type.upper()}] Epoch {epoch+1}: "
              f"Train Loss={history['train_loss'][-1]:.4f}, Acc={history['train_acc'][-1]:.2%} | "
              f"Val Loss={val_loss:.4f}, Perplexity={val_perplexity:.2f}")
    
    return history

def evaluate(model, dataloader, criterion):
    """评估模型在验证集上的表现"""
    model.eval()
    total_loss, total_tokens = 0, 0
    with torch.no_grad():
        for inputs, targets in dataloader:
            outputs, _ = model(inputs)
            loss = criterion(outputs.view(-1, outputs.size(-1)), targets.view(-1))
            total_loss += loss.item() * targets.size(0) * targets.size(1)
            total_tokens += (targets != model.pad_id).sum().item()
    
    avg_loss = total_loss / total_tokens
    perplexity = np.exp(avg_loss)
    return avg_loss, perplexity

def plot_comparison(lstm_history, gru_history):
    """可视化对比两种模型"""
    # 获取实际训练轮次
    lstm_epochs = range(1, len(lstm_history['train_loss']) + 1)
    gru_epochs = range(1, len(gru_history['train_loss']) + 1)
    
    plt.figure(figsize=(15, 5))
    
    # 训练损失对比
    plt.subplot(1, 3, 1)
    plt.plot(lstm_epochs, lstm_history['train_loss'], 'b-', label='LSTM Train')
    plt.plot(gru_epochs, gru_history['train_loss'], 'r-', label='GRU Train')
    plt.plot(lstm_epochs, lstm_history['val_loss'], 'b--', label='LSTM Val')
    plt.plot(gru_epochs, gru_history['val_loss'], 'r--', label='GRU Val')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Loss Comparison')
    plt.legend()
    plt.grid(True)
    
    # 困惑度对比
    plt.subplot(1, 3, 2)
    plt.plot(lstm_epochs, lstm_history['val_perplexity'], 'b-', label='LSTM')
    plt.plot(gru_epochs, gru_history['val_perplexity'], 'r-', label='GRU')
    plt.xlabel('Epoch')
    plt.ylabel('Perplexity')
    plt.title('Validation Perplexity')
    plt.legend()
    plt.grid(True)
    
    # 训练准确率对比
    plt.subplot(1, 3, 3)
    plt.plot(lstm_epochs, lstm_history['train_acc'], 'b-', label='LSTM')
    plt.plot(gru_epochs, gru_history['train_acc'], 'r-', label='GRU')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Training Accuracy')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('training_comparison.png')
    plt.show()

def generate_examples(lstm_model, gru_model):
    """生成古诗示例"""
    print("\n=== 古诗生成示例（温度=0.7）===")
    
    # 加载最佳模型
    lstm_model.load_state_dict(torch.load('best_lstm_model.pth'))
    gru_model.load_state_dict(torch.load('best_gru_model.pth'))
    
    # 随机生成
    print("\n【LSTM随机生成】")
    print(lstm_model.generate_poem(max_len=32, temperature=0.7))
    
    print("\n【GRU随机生成】")
    print(gru_model.generate_poem(max_len=32, temperature=0.7))
    
    # 指定起始字生成
    start_chars = ['春', '月', '山', '海']
    for char in start_chars:
        print(f"\n【LSTM以'{char}'开头】")
        poem = lstm_model.generate_poem(start_char=char, temperature=0.6, max_len=32)
        print('\n'.join([line + '。' for line in poem.split('。') if line]))
        
        print(f"\n【GRU以'{char}'开头】")
        poem = gru_model.generate_poem(start_char=char, temperature=0.6, max_len=32)
        print('\n'.join([line + '。' for line in poem.split('。') if line]))

if __name__ == "__main__":
    train_and_evaluate()