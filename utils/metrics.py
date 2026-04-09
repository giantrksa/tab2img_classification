from sklearn.metrics import classification_report, accuracy_score

def print_evaluation_metrics(labels, preds, classes):
    print("\nClassification Report:\n")
    print(classification_report(labels, preds, target_names=classes, digits=2))
    
    overall_accuracy = accuracy_score(labels, preds)
    print(f"\nOverall Accuracy: {overall_accuracy:.2f}")
