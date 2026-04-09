import torch
import torch.nn as nn
import timm

def get_xception_model(num_classes, pretrained=True, freeze_base=True):
    model = timm.create_model('xception', pretrained=pretrained)
    
    if freeze_base:
        for param in model.parameters():
            param.requires_grad = False

    num_ftrs = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Linear(num_ftrs, 1024),
        nn.ReLU(),
        nn.Linear(1024, num_classes),
        nn.Softmax(dim=1)
    )
    return model
