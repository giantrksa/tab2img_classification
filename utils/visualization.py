import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix
import matplotlib.ticker as ticker

def plot_training_history(history):
    plt.rcParams.update({'font.size': 32})
    plt.figure(figsize=(28, 14))

    # Loss plot
    plt.subplot(1, 2, 1)
    epochs = range(1, len(history['train_loss']) + 1)
    plt.plot(epochs, history['train_loss'], marker='o', color='orange', label='Training Loss')
    plt.plot(epochs, history['val_loss'], marker='o', color='red', label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    # Accuracy plot
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['train_acc'], marker='o', color='blue', label='Training Accuracy')
    plt.plot(epochs, history['val_acc'], marker='o', color='green', label='Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.tight_layout()
    plt.show()

def plot_confusion_matrix(labels, preds, classes):
    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(18, 12))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes,
                annot_kws={"size": 32})
    
    plt.xticks(fontsize=32)
    plt.yticks(fontsize=32)
    plt.show()

    # Print class accuracies
    accuracies = cm.diagonal() / cm.sum(axis=1)
    for i, accuracy in enumerate(accuracies):
        print(f"Accuracy for {classes[i]}: {accuracy:.2f}")

def plot_severity(df, target_col='Seve'):
    severity_counts = df[target_col].value_counts()
    colors = plt.cm.viridis(np.linspace(0, 1, len(severity_counts)))
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(severity_counts.index, severity_counts.values, color=colors)
    plt.title('Total Counts for Each Severity Level')
    plt.xlabel('Severity Level')
    plt.ylabel('Total Count')
    plt.xticks(rotation=45)

    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 0.5, yval, ha='center', va='bottom')

    plt.show()
