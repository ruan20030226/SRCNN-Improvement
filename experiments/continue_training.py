"""Continue the 50-epoch combined experiment using a GPU and explicit files."""
import argparse
import random
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from improved_srcnn import MSEEdgeLoss, QualityGate, QualitySRCNN


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--train-h5', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.00005)
    parser.add_argument('--seed', type=int, default=1357)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('GPU가 연결되지 않았습니다. Colab 런타임에서 GPU를 선택하세요.')
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error('epochs, batch-size, lr must be positive')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device('cuda')
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model = QualityGate(QualitySRCNN()).to(device)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    start_epoch = int(checkpoint['epochs_total'])
    with h5py.File(args.train_h5, 'r') as dataset:
        inputs = torch.from_numpy(dataset['lr'][:].astype('float32') / 255).unsqueeze(1)
        targets = torch.from_numpy(dataset['hr'][:].astype('float32') / 255).unsqueeze(1)
    if inputs.shape != targets.shape or inputs.shape[0] == 0:
        raise ValueError('입력과 정답 데이터의 크기가 다르거나 데이터가 비어 있습니다.')
    loader = DataLoader(TensorDataset(inputs, targets), batch_size=args.batch_size,
                        shuffle=True, generator=torch.Generator().manual_seed(args.seed))
    # Previous experiments did not save Adam state: this is a restart, not exact resume.
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = MSEEdgeLoss(0.01).to(device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    history = []
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            if not torch.isfinite(loss):
                raise RuntimeError('학습 손실이 유한하지 않아 중지했습니다.')
            loss.backward()
            optimizer.step()
            total += loss.item() * len(x)
        history.append(total / len(inputs))
        completed = start_epoch + epoch + 1
        print(f'epoch {completed}: loss={history[-1]:.6f}', flush=True)
        # Preserve optimizer state; random generator state is not saved.
        torch.save({'state_dict': model.state_dict(), 'optimizer_state_dict': optimizer.state_dict(),
                    'epochs_total': completed, 'start_epoch': start_epoch,
                    'optimizer_restarted_at_start': True, 'lr': args.lr,
                    'seed': args.seed, 'batch_size': args.batch_size,
                    'edge_weight': 0.01, 'train_loss': history},
                   args.output_dir / f'combined_epoch_{completed}.pth')


if __name__ == '__main__':
    main()
