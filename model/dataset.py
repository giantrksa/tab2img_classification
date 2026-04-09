import os
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split

class ImageDataLoader:
    def __init__(self, data_dir, input_size=299, batch_size=512, train_split=0.8):
        self.data_dir = data_dir
        self.input_size = input_size
        self.batch_size = batch_size
        self.train_split = train_split
        self.classes = []

    def get_loaders(self):
        data_transforms = {
            'train': transforms.Compose([
                transforms.Resize((self.input_size, self.input_size)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ]),
            'val': transforms.Compose([
                transforms.Resize((self.input_size, self.input_size)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ]),
        }

        full_dataset = datasets.ImageFolder(self.data_dir, transform=data_transforms['train'])
        self.classes = full_dataset.classes
        
        train_size = int(self.train_split * len(full_dataset))
        val_size = len(full_dataset) - train_size
        train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
        
        # Override transform for validation set
        train_dataset.dataset.transform = data_transforms['train']
        val_dataset.dataset.transform = data_transforms['val']

        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=self.batch_size)

        return train_loader, val_loader, self.classes
