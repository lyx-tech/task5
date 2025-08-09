from torch.utils.data import Dataset, DataLoader
import torch
from torch.nn.utils.rnn import pad_sequence
from collections import defaultdict

import re
from collections import defaultdict
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

class PoetryEmbedding:
    def __init__(self, file_path):
        with open(file_path, 'r', encoding='utf-8') as f:
            self.raw_data = f.readlines()
        
        # 特殊标记
        self.special_tokens = {
            '<PAD>': 0,  # 填充标记
            '<BOS>': 1,  # 诗句开始
            '<EOS>': 2,  # 诗句结束
            '<UNK>': 3,  # 未知字符
            '<SEP>': 4   # 诗句分隔符(用于多句诗歌)
        }
        
        # 处理原始数据
        self._process_raw_data()
        # 构建词汇表
        self._build_vocab()
    
    def _clean_text(self, text):
        """清洗单行文本，去除杂质字符"""
        # 保留中文、中文标点和特殊符号
        cleaned = re.sub(r'[^\u4e00-\u9fa5，。！？、；：（）「」『』《》\s]', '', text)
        # 合并连续空格
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()
        return cleaned
    
    def _process_raw_data(self):
        """更安全的原始数据处理"""
        self.poems = []
        current_poem = []
    
        for line in self.raw_data:
            line = self._clean_text(line.strip())
            if not line:
                if current_poem:  # 空行结束当前诗歌
                    self.poems.append(current_poem)
                    current_poem = []
                continue
            
            # 保留非空行（即使只有一个有效字符）
            current_poem.append(line)
    
        # 添加最后一首（即使只有一行）
        if current_poem:
            self.poems.append(current_poem)
    
    def _build_vocab(self):
        """更宽松的词汇表构建"""
        char_freq = defaultdict(int)
        for poem in self.poems:
            for line in poem:
                for char in line:
                    if char.strip():  # 只要非空白字符
                        char_freq[char] += 1
    
        self.char2idx = {**self.special_tokens}
        # 保留所有出现过的字符
        self.char2idx.update({
            char: idx + len(self.special_tokens)
            for idx, char in enumerate(char_freq.keys())
        })
        # 创建ID到字符的映射
        self.idx2char = {idx: char for char, idx in self.char2idx.items()}
        self.vocab_size = len(self.char2idx)
    
    def encode_poem(self, poem, max_length=None):
        """
        编码整首诗歌(多行)
        接口保持不变，内部处理杂质字符
        """
        encoded_lines = []
        for line in poem:
            # 添加开始和结束标记
            encoded_line = [self.char2idx['<BOS>']] 
            # 编码字符（非中文字符转为UNK）
            encoded_line += [
                self.char2idx.get(char, self.char2idx['<UNK>'])
                for char in line if char.strip()  # 跳过空格
            ]
            encoded_line.append(self.char2idx['<EOS>'])
            
            # 长度限制
            if max_length is not None and len(encoded_line) > max_length:
                encoded_line = encoded_line[:max_length-1] + [self.char2idx['<EOS>']]
            
            encoded_lines.append(torch.LongTensor(encoded_line))
        
        return encoded_lines
    
    def decode_sequence(self, ids, remove_special_tokens=True):
        """
        解码ID序列为文本
        接口保持不变
        """
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        
        chars = []
        for idx in ids:
            if remove_special_tokens and idx in self.special_tokens.values():
                continue
            chars.append(self.idx2char.get(idx, '<UNK>'))
        
        return ''.join(chars)

class PoetryDataset(Dataset):
    """保持不变"""
    def __init__(self, poems, embedding):
        self.embedding = embedding
        self.poems = poems
        self.encoded_poems = []
        
        for poem in poems:
            encoded_poem = self.embedding.encode_poem(poem)
            self.encoded_poems.append(encoded_poem)
    
    def __len__(self):
        return len(self.encoded_poems)
    
    def __getitem__(self, idx):
        return self.encoded_poems[idx]

def collate_fn(batch):
    """
    自定义批处理函数
    保持不变
    """
    flat_lines = []
    for poem in batch:
        flat_lines.extend(poem)
    
    inputs = [line[:-1] for line in flat_lines]
    targets = [line[1:] for line in flat_lines]
    
    padded_inputs = pad_sequence(inputs, batch_first=True, padding_value=0)
    padded_targets = pad_sequence(targets, batch_first=True, padding_value=0)
    
    return padded_inputs, padded_targets

def get_data_loader(file_path, batch_size=32, val_ratio=0.2):
    """
    获取数据加载器
    接口保持不变
    """
    embedding = PoetryEmbedding(file_path)
    dataset = PoetryDataset(embedding.poems, embedding)
    
    val_size = int(len(dataset) * val_ratio)
    train_size = len(dataset) - val_size
    train_set, val_set = torch.utils.data.random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(21)
    )
    
    train_loader = DataLoader(
        train_set, batch_size=batch_size,
        shuffle=True, collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_set, batch_size=batch_size,
        shuffle=False, collate_fn=collate_fn
    )
    
    return train_loader, val_loader, embedding