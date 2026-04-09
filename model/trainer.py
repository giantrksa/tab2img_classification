import torch
import torch.nn as nn
import torch.optim as optim

class Trainer:
    def __init__(self, model, device, lr=0.001, momentum=0.9):
        self.model = model.to(device)
        self.device = device
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.SGD(self.model.fc.parameters(), lr=lr, momentum=momentum)
        
        self.history = {
            'train_loss': [], 'train_acc': [],
            'val_loss': [], 'val_acc': []
        }

    def train(self, train_loader, val_loader, epochs=100):
        for epoch in range(epochs):
            # Training Phase
            self.model.train()
            running_loss = 0.0
            correct_predictions = 0
            total_predictions = 0
            
            for inputs, labels in train_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                self.optimizer.zero_grad()
                
                outputs = self.model(inputs)
                if not isinstance(outputs, torch.Tensor):
                    outputs, _ = outputs  # Handle Inception-like auxiliary outputs
                
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()
                
                running_loss += loss.item() * inputs.size(0)
                _, predicted = torch.max(outputs.data, 1)
                total_predictions += labels.size(0)
                correct_predictions += (predicted == labels).sum().item()

            epoch_loss = running_loss / len(train_loader.dataset)
            epoch_acc = correct_predictions / total_predictions
            self.history['train_loss'].append(epoch_loss)
            self.history['train_acc'].append(epoch_acc)
            
            # Validation Phase
            self.model.eval()
            val_running_loss = 0.0
            val_correct_predictions = 0
            val_total_predictions = 0
            
            with torch.no_grad():
                for inputs, labels in val_loader:
                    inputs, labels = inputs.to(self.device), labels.to(self.device)
                    outputs = self.model(inputs)
                    if not isinstance(outputs, torch.Tensor):
                        outputs, _ = outputs
                    
                    val_loss = self.criterion(outputs, labels)
                    val_running_loss += val_loss.item() * inputs.size(0)
                    _, predicted = torch.max(outputs.data, 1)
                    val_total_predictions += labels.size(0)
                    val_correct_predictions += (predicted == labels).sum().item()
            
            val_epoch_loss = val_running_loss / len(val_loader.dataset)
            val_epoch_acc = val_correct_predictions / val_total_predictions
            self.history['val_loss'].append(val_epoch_loss)
            self.history['val_acc'].append(val_epoch_acc)
            
            print(f"Epoch {epoch+1}/{epochs} - Loss: {epoch_loss:.4f}, Acc: {epoch_acc:.4f} | Val Loss: {val_epoch_loss:.4f}, Val Acc: {val_epoch_acc:.4f}")
            
    def predict(self, val_loader):
        self.model.eval()
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                outputs = self.model(inputs)
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        return all_labels, all_preds

    def save_model(self, path):
        import os
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self.model.state_dict(), path)
        print(f'Model saved to {path}')
