import logging
import os
import random
import sys
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# Set up professional logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)

@dataclass
class TrainingConfig:
    """Centralized configuration declaring hyperparameters and training parameters."""
    epochs: int = 5
    batch_size: int = 16
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    num_workers: int = 0  # Set to > 0 on multi-core CPU / GPU servers
    pin_memory: bool = True
    use_amp: bool = True
    seed: int = 42
    checkpoint_dir: str = "checkpoints"
    onnx_export_path: str = "checkpoints/model.onnx"

def set_seed(seed: int) -> None:
    """Sets deterministic random seeds for absolute reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Ensure operations are deterministic where applicable
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class LazySequenceDataset(Dataset):
    """
    Custom Map-Style Dataset representing lazy-loaded sequence data.
    Avoids preloading large arrays inside __init__ to prevent VRAM/RAM duplication
    across multi-process dataloader workers.
    """
    def __init__(self, num_samples: int = 100, max_seq_len: int = 50, feature_dim: int = 16):
        self.num_samples = num_samples
        self.max_seq_len = max_seq_len
        self.feature_dim = feature_dim
        
        # In production, self.filepaths or self.metadata would be stored here.
        # Raw data files are opened and loaded strictly on-the-fly inside __getitem__.
        logger.info(f"Initialized Dataset with {self.num_samples} samples.")

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        # Simulate lazy file read/creation
        seq_len = random.randint(10, self.max_seq_len)
        x = torch.randn(seq_len, self.feature_dim)
        y = torch.tensor(random.randint(0, 1), dtype=torch.long)
        return x, y

def pad_collate_fn(batch: List[Tuple[torch.Tensor, torch.Tensor]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Custom collation function to dynamically pad variable-length sequences
    within each mini-batch instead of using a rigid static maximum padding.
    """
    # Separate features and labels
    sequences, labels = zip(*batch)
    
    # Track original lengths for sequence packaging or downstream masking
    lengths = torch.tensor([seq.size(0) for seq in sequences], dtype=torch.long)
    
    # Pad sequences dynamically to match the maximum length in the current batch
    padded_sequences = nn.utils.rnn.pad_sequence(sequences, batch_first=True, padding_value=0.0)
    batched_labels = torch.stack(labels)
    
    return padded_sequences, batched_labels, lengths

def worker_init_fn(worker_id: int) -> None:
    """
    Initializes individual worker processes with unique, non-overlapping random seeds.
    Prevents deterministic randomness leakage (where loaders spawn identical augmentations).
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

class SequenceClassifier(nn.Module):
    """
    Sequence classification network employing Modular Layer Composition and 
    Dynamic Device Anchoring.
    """
    def __init__(self, feature_dim: int = 16, hidden_dim: int = 32, num_classes: int = 2):
        super().__init__()
        self.gru = nn.GRU(feature_dim, hidden_dim, batch_first=True)
        self.dropout = nn.Dropout(p=0.1)  # Dropouts to demonstrate train() vs eval() impact
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        # Dynamic Device Anchoring Pattern:
        # Custom operations/tensors follow whatever device input 'x' resides on
        mask = torch.ones_like(x, device=x.device)  
        x = x * mask
        
        # Feedforward through modules
        out, _ = self.gru(x)
        
        # Aggregate GRU outputs dynamically using original batch lengths
        batch_size = x.size(0)
        last_outputs = out[torch.arange(batch_size, device=x.device), lengths - 1]
        
        last_outputs = self.dropout(last_outputs)
        logits = self.fc(last_outputs)
        return logits

def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    device: torch.device,
    use_amp: bool = True,
    scaler: torch.cuda.amp.GradScaler = None
) -> float:
    """Training epoch orchestration utilizing AMP and Zero-Grad SetToNone optimization."""
    model.train()  # Activate dropout and batchnorm updates
    total_loss = 0.0
    n_batches = 0

    for batch_idx, (xb, yb, lengths) in enumerate(dataloader):
        # Move elements to targeted execution hardware
        xb, yb, lengths = xb.to(device), yb.to(device), lengths.to(device)

        if use_amp and device.type == "cuda":
            # Accelerated Mixed Precision forward pass
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                logits = model(xb, lengths)
                loss = loss_fn(logits, yb)

            optimizer.zero_grad(set_to_none=True)  # Lowers memory overhead, avoids silent accumulation bugs
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            # Eager standard execution fallback (CPU / MPS)
            logits = model(xb, lengths)
            loss = loss_fn(logits, yb)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        # Safeguard VRAM: extract loss metrics safely via .item() to break Autograd graph retention
        total_loss += loss.item()
        n_batches += 1

    return total_loss / max(1, n_batches)

def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device
) -> Tuple[float, float]:
    """Inference evaluation pass optimized under Safe Inference Mode."""
    model.eval()  # Disables dropout, switches batchnorm to running statistics
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    n_batches = 0

    # inference_mode() strips metadata tracking for lower CPU dispatch latency than no_grad()
    with torch.inference_mode():
        for xb, yb, lengths in dataloader:
            xb, yb, lengths = xb.to(device), yb.to(device), lengths.to(device)

            logits = model(xb, lengths)
            loss = loss_fn(logits, yb)

            total_loss += loss.item()
            preds = torch.argmax(logits, dim=1)
            total_correct += (preds == yb).sum().item()
            total_samples += yb.size(0)
            n_batches += 1

    avg_loss = total_loss / max(1, n_batches)
    avg_acc = total_correct / max(1, total_samples)
    return avg_loss, avg_acc

def main():
    # Initialize training configuration
    config = TrainingConfig()
    set_seed(config.seed)

    # Dynamic Device Auto-Selection
    device = torch.device(
        "cuda" if torch.cuda.is_available() 
        else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    logger.info(f"Target execution hardware selected: {device}")

    # Instantiate Datasets and DataLoaders
    train_dataset = LazySequenceDataset(num_samples=80, max_seq_len=30, feature_dim=16)
    val_dataset = LazySequenceDataset(num_samples=20, max_seq_len=30, feature_dim=16)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        collate_fn=pad_collate_fn,
        pin_memory=config.pin_memory if device.type == "cuda" else False,
        worker_init_fn=worker_init_fn
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        collate_fn=pad_collate_fn,
        pin_memory=config.pin_memory if device.type == "cuda" else False,
        worker_init_fn=worker_init_fn
    )

    # Build sequence classifier and attach to execution device
    model = SequenceClassifier(feature_dim=16, hidden_dim=32, num_classes=2).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    
    # AMP Scaler setup
    scaler = torch.cuda.amp.GradScaler() if config.use_amp else None

    # Modern Compilation Layer (PyTorch 2.x+)
    # Optimizes model execution natively using TorchDynamo and TorchInductor codegen
    logger.info("Initializing torch.compile optimization pass...")
    try:
        # Note: torch.compile() is safe and backward compatible by definition
        compiled_model = torch.compile(model)
    except Exception as e:
        logger.warning(f"Could not initialize torch.compile wrapper: {e}. Falling back to eager model.")
        compiled_model = model

    os.makedirs(config.checkpoint_dir, exist_ok=True)
    best_val_loss = float("inf")

    # Optimization orchestration loop
    for epoch in range(1, config.epochs + 1):
        train_loss = train_one_epoch(
            compiled_model, train_loader, optimizer, loss_fn, device,
            use_amp=config.use_amp, scaler=scaler
        )
        val_loss, val_acc = evaluate(compiled_model, val_loader, loss_fn, device)

        logger.info(
            f"Epoch [{epoch:02d}/{config.epochs}] | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Accuracy: {val_acc:.4%}"
        )

        # Checkpoint weights securely (save state from original model, not compiled wrapper)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            checkpoint_path = os.path.join(config.checkpoint_dir, "best_model.pt")
            torch.save(model.state_dict(), checkpoint_path)
            logger.info(f"💾 Dispatched best weights to checkpoint: {checkpoint_path}")

    # Ahead-Of-Time (AOT) Serialization to ONNX for independent edge/runtime serving
    try:
        logger.info("Executing AOT compilation export via Dynamo-based ONNX Exporter...")
        dummy_x = torch.randn(1, 10, 16).to(device)
        dummy_lengths = torch.tensor([10], dtype=torch.long).to(device)
        
        # Export to ONNX utilizing dynamo=True for functional graph capture
        torch.onnx.export(
            model, 
            (dummy_x, dummy_lengths), 
            config.onnx_export_path, 
            input_names=["inputs", "lengths"],
            output_names=["logits"],
            dynamo=True
        )
        logger.info(f"🚀 Sound AOT computational graph successfully exported to: {config.onnx_export_path}")
    except Exception as e:
        logger.warning(f"Could not complete ONNX export: {e}")

if __name__ == "__main__":
    main()
