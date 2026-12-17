from __future__ import annotations
import torch
import torch.nn as nn
import argparse
import json
import math
import os
import time
from pathlib import Path
import numpy as np
from torch.utils.data import DataLoader
import dataset
EMBED_SIZE = 64
HIDDEN_SIZE = 128

class LSTMTextGenerator(nn.Module):
    """字符级 LSTM 文本生成模型：Embedding + LSTM + Linear。"""

    def __init__(self, vocab_size: int, embed_size: int=EMBED_SIZE, hidden_size: int=HIDDEN_SIZE):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.lstm = nn.LSTM(input_size=embed_size, hidden_size=hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)

    def forward(self, x):
        x = self.embedding(x)
        output, _ = self.lstm(x)
        output = self.fc(output)
        return output
BASE_DIR = Path(__file__).resolve().parent
RESULT_DIR = BASE_DIR / 'results'
DEFAULT_SEED = 42
DEFAULT_EPOCHS = 10
DEFAULT_BATCH_SIZE = 64
DEFAULT_LR = 0.001
EMBED_SIZE = 64
HIDDEN_SIZE = 128
SEQ_LENGTH = dataset.DEFAULT_SEQ_LENGTH

def collate_batch(batch):
    """将 (x_list, y_list) 样本组装为张量。"""
    xs = [torch.tensor(b[0], dtype=torch.long) for b in batch]
    ys = [torch.tensor(b[1], dtype=torch.long) for b in batch]
    return (torch.stack(xs), torch.stack(ys))

def count_parameters(model: nn.Module) -> int:
    return sum((p.numel() for p in model.parameters() if p.requires_grad))

@torch.no_grad()
def evaluate_ppl(model: nn.Module, loader: DataLoader, device: torch.device):
    """返回验证集 (平均交叉熵, 困惑度)。"""
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction='sum')
    total_loss = 0.0
    total_tokens = 0
    for x, y in loader:
        x, y = (x.to(device), y.to(device))
        out = model(x)
        loss = criterion(out.reshape(-1, out.size(-1)), y.reshape(-1))
        total_loss += loss.item()
        total_tokens += y.numel()
    ce = total_loss / total_tokens
    return (ce, math.exp(ce))

@torch.no_grad()
def generate_text(model: nn.Module, start_text: str, char_to_idx: dict, idx_to_char: dict, length: int=200, temperature: float=0.8, device: torch.device=torch.device('cpu')):
    """基于指定文本片段生成后续文本（自回归逐字符生成）。"""
    model.eval()
    input_ids = [char_to_idx[c] for c in start_text if c in char_to_idx]
    if not input_ids:
        input_ids = [char_to_idx['\n']]
    input_tensor = torch.tensor([input_ids], dtype=torch.long).to(device)
    result = start_text
    for _ in range(length):
        out = model(input_tensor)
        logits = out[0, -1] / temperature
        prob = torch.softmax(logits, dim=0)
        next_id = torch.multinomial(prob, 1).item()
        result += idx_to_char[next_id]
        next_tensor = torch.tensor([[next_id]], dtype=torch.long).to(device)
        input_tensor = torch.cat([input_tensor, next_tensor], dim=1)
    return result

def measure_generation_latency(model: nn.Module, char_to_idx: dict, idx_to_char: dict, device: torch.device, n_chars: int=100) -> float:
    """测量逐字符生成时延（ms/字符）。"""
    t0 = time.perf_counter()
    generate_text(model, 'ROMEO:\n', char_to_idx, idx_to_char, length=n_chars, device=device)
    t1 = time.perf_counter()
    return (t1 - t0) * 1000.0 / n_chars

def main():
    ap = argparse.ArgumentParser(description='LSTM 文本生成基准评测')
    ap.add_argument('--seed', type=int, default=DEFAULT_SEED)
    ap.add_argument('--epochs', type=int, default=DEFAULT_EPOCHS)
    ap.add_argument('--batch-size', type=int, default=DEFAULT_BATCH_SIZE)
    ap.add_argument('--lr', type=float, default=DEFAULT_LR)
    ap.add_argument('--gen-length', type=int, default=200, help='生成文本长度（字符数）')
    ap.add_argument('--temperature', type=float, default=0.8)
    ap.add_argument('--device', type=str, default='auto')
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else torch.device(args.device)
    print(f'基准配置: seed={args.seed} epochs={args.epochs} batch={args.batch_size} lr={args.lr}')
    print(f'使用设备: {device}')
    bench = dataset.load_benchmark()
    train_text = bench['train_text']
    val_text = bench['val_text']
    char_to_idx = bench['char_to_idx']
    idx_to_char = bench['idx_to_char']
    vocab_size = bench['vocab_size']
    train_ds = dataset.TextDataset(train_text, SEQ_LENGTH, char_to_idx, idx_to_char)
    val_ds = dataset.TextDataset(val_text, SEQ_LENGTH, char_to_idx, idx_to_char)
    g = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, generator=g, collate_fn=collate_batch)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_batch)
    model = LSTMTextGenerator(vocab_size, EMBED_SIZE, HIDDEN_SIZE).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    losses = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_tokens = 0
        for x, y in train_loader:
            x, y = (x.to(device), y.to(device))
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out.reshape(-1, out.size(-1)), y.reshape(-1))
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * y.numel()
            total_tokens += y.numel()
        avg_loss = total_loss / total_tokens
        losses.append(avg_loss)
        print(f'[LSTMTextGenerator] Epoch {epoch}/{args.epochs}  Loss={avg_loss:.4f}  (per-token 交叉熵)')
    val_ce, val_ppl = evaluate_ppl(model, val_loader, device)
    params = count_parameters(model)
    gen_ms = measure_generation_latency(model, char_to_idx, idx_to_char, device)
    print(f'[LSTMTextGenerator] 验证集交叉熵={val_ce:.4f}  困惑度={val_ppl:.2f}  参数量={params}  逐字符生成时延={gen_ms:.3f} ms')
    torch.manual_seed(args.seed)
    start_text = 'ROMEO:\n'
    gen_text = generate_text(model, start_text, char_to_idx, idx_to_char, length=args.gen_length, temperature=args.temperature, device=device)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({'model_state_dict': model.state_dict(), 'char_to_idx': char_to_idx, 'idx_to_char': idx_to_char}, RESULT_DIR / 'lstm_model.pth')
    with open(RESULT_DIR / 'generated_text.txt', 'w', encoding='utf-8') as f:
        f.write(gen_text)
    result = {'model': 'LSTMTextGenerator', 'vocab_size': vocab_size, 'train_loss_per_epoch': [round(v, 4) for v in losses], 'val_cross_entropy': round(val_ce, 4), 'val_perplexity': round(val_ppl, 2), 'parameters': params, 'ms_per_char': round(gen_ms, 4), 'generation_temperature': args.temperature, 'generated_text': gen_text, 'config': {'seed': args.seed, 'epochs': args.epochs, 'batch_size': args.batch_size, 'lr': args.lr, 'seq_length': SEQ_LENGTH, 'embed_size': EMBED_SIZE, 'hidden_size': HIDDEN_SIZE, 'corpus_chars': dataset.BENCH_CORPUS_CHARS, 'train_ratio': dataset.TRAIN_RATIO}}
    with open(RESULT_DIR / 'benchmark_results.json', 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    csv_path = RESULT_DIR / 'lstm_training_loss.csv'
    with open(csv_path, 'w', encoding='utf-8-sig', newline='') as f:
        import csv
        writer = csv.writer(f)
        writer.writerow(['epoch', 'loss'])
        for i, v in enumerate(losses, start=1):
            writer.writerow([i, round(v, 6)])
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 5))
        plt.plot(range(1, args.epochs + 1), losses, marker='o')
        plt.xlabel('Epoch')
        plt.ylabel('Loss (per-token CE)')
        plt.title('LSTM Text Generation Training Loss')
        plt.xticks(range(1, args.epochs + 1))
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(RESULT_DIR / 'loss_curve.png', dpi=300)
        plt.close()
    except Exception as exc:
        print(f'[test] 损失曲线绘制失败（不影响指标计算）: {exc}')
    print('\n' + '=' * 68)
    print('基准评测报告（Benchmark Results）')
    print('=' * 68)
    print(f'模型: LSTMTextGenerator (Embedding 65->64, LSTM 64->128, Linear 128->65)')
    print(f'参数量: {params:,}')
    print(f'训练损失（最后 epoch）: {losses[-1]:.4f}')
    print(f'验证集交叉熵: {val_ce:.4f}')
    print(f'验证集困惑度 (PPL): {val_ppl:.2f}')
    print(f'逐字符生成时延: {gen_ms:.3f} ms/字符')
    print('-' * 68)
    print('生成文本样例（温度 0.8，起始片段 "ROMEO:"）:')
    print(gen_text[:300] + ' ...')
    print('-' * 68)
    print(f'结果已保存: {RESULT_DIR}')
    return 0
if __name__ == '__main__':
    main()
