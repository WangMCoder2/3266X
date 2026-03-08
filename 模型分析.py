import torch
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import roc_auc_score, f1_score, precision_recall_curve


class HybridModelTrainer:
    def __init__(self, model, config, device):
        self.model = model.to(device)
        self.device = device
        self.config = config
        self.writer = SummaryWriter(log_dir=config.log_dir)

        # Primary loss for risk prediction
        self.risk_criterion = nn.BCELoss()

        # Auxiliary losses for text attributes
        self.fog_criterion = nn.MSELoss()
        self.ambig_criterion = nn.BCELoss()

        # Optimizer with weight decay
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            betas=(0.9, 0.999),
            eps=1e-8
        )

        # Learning rate scheduler
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode='max',
            factor=0.5,
            patience=3,
            verbose=True,
            threshold=0.001,
            threshold_mode='rel'
        )

        # Mixed precision training
        self.scaler = torch.cuda.amp.GradScaler(enabled=config.use_amp)

        # Early stopping
        self.best_auc = 0.0
        self.early_stop_counter = 0

    def compute_losses(self, outputs, targets):
        # Primary risk prediction loss
        risk_loss = self.risk_criterion(outputs['risk_prob'], targets['risk_label'])

        # Auxiliary text attribute losses
        fog_loss = self.fog_criterion(outputs['fog_index'], targets['fog_index'])
        ambig_loss = self.ambig_criterion(outputs['ambig_score'], targets['ambig_score'])

        # Weighted total loss
        total_loss = (
                risk_loss * self.config.risk_weight +
                fog_loss * self.config.fog_weight +
                ambig_loss * self.config.ambig_weight
        )

        return {
            'total': total_loss,
            'risk': risk_loss,
            'fog': fog_loss,
            'ambig': ambig_loss
        }

    def train_epoch(self, train_loader, epoch):
        self.model.train()
        epoch_loss = 0.0
        risk_preds, risk_labels = [], []

        for batch_idx, batch in enumerate(train_loader):
            # Move data to device
            input_ids = batch['input_ids'].to(self.device)
            csrc_ids = batch['csrc_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            industry_ids = batch['industry_ids'].to(self.device)

            # Prepare targets
            targets = {
                'risk_label': batch['risk_label'].float().to(self.device),
                'fog_index': batch['fog_index'].float().to(self.device),
                'ambig_score': batch['ambig_score'].float().to(self.device)
            }

            # Reset gradients
            self.optimizer.zero_grad()

            # Mixed precision forward pass
            with torch.cuda.amp.autocast(enabled=self.config.use_amp):
                outputs = self.model(
                    input_ids=input_ids,
                    csrc_ids=csrc_ids,
                    attention_mask=attention_mask,
                    industry_ids=industry_ids
                )
                losses = self.compute_losses(outputs, targets)

            # Backpropagation
            self.scaler.scale(losses['total']).backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config.max_grad_norm
            )

            # Update weights
            self.scaler.step(self.optimizer)
            self.scaler.update()

            # Accumulate loss
            epoch_loss += losses['total'].item()

            # Collect predictions for metrics
            risk_preds.extend(outputs['risk_prob'].detach().cpu().numpy())
            risk_labels.extend(targets['risk_label'].cpu().numpy())

            # Log every 50 batches
            if batch_idx % 50 == 0:
                self._log_batch_metrics(
                    epoch, batch_idx, len(train_loader),
                    losses, risk_preds, risk_labels
                )
                risk_preds, risk_labels = [], []

        # Calculate epoch metrics
        epoch_auc = roc_auc_score(risk_labels, risk_preds)
        epoch_f1 = f1_score(risk_labels, (torch.tensor(risk_preds) > 0.5).int().numpy())

        # Write epoch summary
        self.writer.add_scalar('Train/Loss', epoch_loss / len(train_loader), epoch)
        self.writer.add_scalar('Train/AUC', epoch_auc, epoch)
        self.writer.add_scalar('Train/F1', epoch_f1, epoch)

        return epoch_loss / len(train_loader), epoch_auc

    def validate(self, val_loader, epoch):
        self.model.eval()
        val_loss = 0.0
        risk_preds, risk_labels = [], []
        fog_preds, fog_labels = [], []
        ambig_preds, ambig_labels = [], []

        with torch.no_grad():
            for batch in val_loader:
                # Move data to device
                input_ids = batch['input_ids'].to(self.device)
                csrc_ids = batch['csrc_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                industry_ids = batch['industry_ids'].to(self.device)

                # Prepare targets
                targets = {
                    'risk_label': batch['risk_label'].float().to(self.device),
                    'fog_index': batch['fog_index'].float().to(self.device),
                    'ambig_score': batch['ambig_score'].float().to(self.device)
                }

                # Forward pass
                outputs = self.model(
                    input_ids=input_ids,
                    csrc_ids=csrc_ids,
                    attention_mask=attention_mask,
                    industry_ids=industry_ids
                )

                # Compute losses
                losses = self.compute_losses(outputs, targets)
                val_loss += losses['total'].item()

                # Collect predictions
                risk_preds.extend(outputs['risk_prob'].cpu().numpy())
                risk_labels.extend(targets['risk_label'].cpu().numpy())
                fog_preds.extend(outputs['fog_index'].cpu().numpy())
                fog_labels.extend(targets['fog_index'].cpu().numpy())
                ambig_preds.extend(outputs['ambig_score'].cpu().numpy())
                ambig_labels.extend(targets['ambig_score'].cpu().numpy())

        # Calculate metrics
        val_loss /= len(val_loader)
        risk_auc = roc_auc_score(risk_labels, risk_preds)
        risk_f1 = f1_score(risk_labels, (torch.tensor(risk_preds) > 0.5).int().numpy())
        fog_mae = torch.nn.functional.l1_loss(
            torch.tensor(fog_preds),
            torch.tensor(fog_labels)
        ).item()
        ambig_auc = roc_auc_score(ambig_labels, ambig_preds)

        # Precision-recall for cost-sensitive analysis
        precision, recall, _ = precision_recall_curve(risk_labels, risk_preds)
        f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
        optimal_idx = torch.argmax(torch.tensor(f1_scores))
        optimal_threshold = _[optimal_idx]

        # Log metrics
        self.writer.add_scalar('Val/Loss', val_loss, epoch)
        self.writer.add_scalar('Val/Risk_AUC', risk_auc, epoch)
        self.writer.add_scalar('Val/Risk_F1', risk_f1, epoch)
        self.writer.add_scalar('Val/Fog_MAE', fog_mae, epoch)
        self.writer.add_scalar('Val/Ambig_AUC', ambig_auc, epoch)
        self.writer.add_scalar('Val/Optimal_Threshold', optimal_threshold, epoch)

        # Industry-wise performance analysis
        industry_metrics = self._compute_industry_metrics(
            outputs['industry_weights'],
            risk_preds,
            risk_labels,
            batch['industry_ids']
        )

        return val_loss, risk_auc, industry_metrics

    def _log_batch_metrics(self, epoch, batch_idx, total_batches, losses, preds, labels):
        # Calculate batch metrics
        batch_auc = roc_auc_score(labels, preds) if len(labels) > 1 else 0.5
        batch_acc = ((torch.tensor(preds) > 0.5).float().eq(torch.tensor(labels)).float().mean().item()

                     # Print to console
                     print(f"Epoch {epoch} | Batch {batch_idx}/{total_batches} | "
        f"Loss: {losses['total'].item():.4f} | "
        f"Risk: {losses['risk'].item():.4f} | "
        f"AUC: {batch_auc:.4f} | "
        f"Acc: {batch_acc:.4f}")

        # TensorBoard logging
        step = epoch * total_batches + batch_idx
        self.writer.add_scalar('Batch/Loss', losses['total'].item(), step)
        self.writer.add_scalar('Batch/Risk_Loss', losses['risk'].item(), step)
        self.writer.add_scalar('Batch/Fog_Loss', losses['fog'].item(), step)
        self.writer.add_scalar('Batch/Ambig_Loss', losses['ambig'].item(), step)
        self.writer.add_scalar('Batch/AUC', batch_auc, step)
        self.writer.add_scalar('Batch/Accuracy', batch_acc, step)

    def _compute_industry_metrics(self, industry_weights, risk_preds, risk_labels, industry_ids):
        industry_metrics = {}
        unique_industries = torch.unique(industry_ids)

        for industry in unique_industries:
            industry_mask = (industry_ids == industry).numpy()
            if industry_mask.sum() < 10:  # Skip small samples
                continue

            industry_auc = roc_auc_score(
                risk_labels[industry_mask],
                risk_preds[industry_mask]
            )

            industry_metrics[int(industry)] = {
                'auc': industry_auc,
                'weight': industry_weights[industry].mean().item()
            }

        return industry_metrics

    def train(self, train_loader, val_loader, epochs):
        for epoch in range(epochs):
            train_loss, train_auc = self.train_epoch(train_loader, epoch)
            val_loss, val_auc, industry_metrics = self.validate(val_loader, epoch)

            # Update learning rate
            self.scheduler.step(val_auc)

            # Save best model
            if val_auc > self.best_auc:
                self.best_auc = val_auc
                self.early_stop_counter = 0
                self._save_checkpoint(epoch, val_auc)
            else:
                self.early_stop_counter += 1

            # Log industry-specific metrics
            for industry_id, metrics in industry_metrics.items():
                self.writer.add_scalar(f'Industry/{industry_id}/AUC', metrics['auc'], epoch)
                self.writer.add_scalar(f'Industry/{industry_id}/Weight', metrics['weight'], epoch)

            # Early stopping
            if self.early_stop_counter >= self.config.early_stop_patience:
                print(f"Early stopping at epoch {epoch} with AUC {val_auc:.4f}")
                break

            # Print epoch summary
            print(f"Epoch {epoch} Summary | "
                  f"Train Loss: {train_loss:.4f} | "
                  f"Train AUC: {train_auc:.4f} | "
                  f"Val Loss: {val_loss:.4f} | "
                  f"Val AUC: {val_auc:.4f} | "
                  f"Best AUC: {self.best_auc:.4f}")

    def _save_checkpoint(self, epoch, auc):
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_auc': auc,
            'config': self.config
        }
        torch.save(checkpoint, f"{self.config.checkpoint_dir}/model_epoch{epoch}_auc{auc:.4f}.pt")
        print(f"Saved checkpoint at epoch {epoch} with AUC {auc:.4f}")


class TrainingConfig:
    def __init__(self):
        # Training hyperparameters
        self.learning_rate = 3e-5
        self.weight_decay = 0.01
        self.max_grad_norm = 1.0
        self.use_amp = True  # Automatic Mixed Precision

        # Loss weights (Section 3.4)
        self.risk_weight = 1.0
        self.fog_weight = 0.3
        self.ambig_weight = 0.2

        # Early stopping
        self.early_stop_patience = 5

        # Logging and saving
        self.log_dir = "./logs"
        self.checkpoint_dir = "./checkpoints"

        # Industry calibration parameters
        self.industry_loss_weight = 0.1


# Initialize training system
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = BERT_CNN_Hybrid(config).to(device)
trainer = HybridModelTrainer(model, TrainingConfig(), device)

# Execute training (assuming train_loader and val_loader are defined)
trainer.train(train_loader, val_loader, epochs=20)
