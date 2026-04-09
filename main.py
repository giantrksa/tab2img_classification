import argparse
import os
import torch
import config
from data.preprocessing import DataPreprocessor
from data.sampling import Sampler
from data.tab2img import Tab2ImgConverter
from model.dataset import ImageDataLoader
from model.network import get_xception_model
from model.trainer import Trainer
from utils.visualization import plot_training_history, plot_confusion_matrix, plot_severity
from utils.metrics import print_evaluation_metrics

def main():
    parser = argparse.ArgumentParser(description="Tabular to Image Classification Pipeline")
    parser.add_argument('--step', type=str, required=True, choices=['preprocess', 'sample', 'tab2img', 'train', 'all'],
                        help='Which step of the pipeline to run')
    parser.add_argument('--sampling-strategy', type=str, default='over', choices=['under', 'over', 'over_under', 'gan'],
                        help='Sampling strategy to use during "sample" step')
    
    args = parser.parse_args()

    # Optional: Automatically set cuda device environment
    os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
    device = torch.device(config.DEVICE if torch.cuda.is_available() else 'cpu')

    if args.step in ['preprocess', 'sample', 'all']:
        print("--- Step: Preprocessing Data ---")
        preprocessor = DataPreprocessor(config.RAW_DATA_PATH)
        df_encoded = preprocessor.load_and_preprocess()
        preprocessor.save_data(df_encoded, config.ENCODED_DATA_PATH)
        plot_severity(df_encoded)

    if args.step in ['sample', 'all']:
        print(f"--- Step: Sampling Data ({args.sampling_strategy}) ---")
        # Load from previously saved step to maintain states
        df_encoded = DataPreprocessor(config.ENCODED_DATA_PATH).load_and_preprocess()
        x, y = DataPreprocessor.get_features_and_labels(df_encoded, target_col='Seve')
        
        if args.sampling_strategy == 'under':
            df_sampled = Sampler.undersampling(x, y, config.UNDER_SAMPLING_TOTAL)
        elif args.sampling_strategy == 'over':
            df_sampled = Sampler.oversampling(x, y, config.OVER_SAMPLING_TOTAL)
        elif args.sampling_strategy == 'over_under':
            df_sampled = Sampler.over_under_sampling(x, y, config.OVER_UNDER_SAMPLING_TOTAL)
        else:
            df_sampled = Sampler.gan_sampling(pd.concat([y, x], axis=1), config.CTGAN_EPOCHS, config.GAN_SAMPLING_TOTAL, target_col='Seve')
            
        preprocessor.save_data(df_sampled, config.SAMPLED_DATA_PATH)
        plot_severity(df_sampled)

    if args.step in ['tab2img', 'all']:
        print("--- Step: Converting Tabular to Images ---")
        # Load sampled data
        df_sampled = DataPreprocessor(config.SAMPLED_DATA_PATH).load_and_preprocess()
        x, y = DataPreprocessor.get_features_and_labels(df_sampled, target_col='Seve')

        converter = Tab2ImgConverter(
            distance_metric=config.DISTANCE_METRIC,
            perplexity=config.TSNE_PERPLEXITY,
            learning_rate=config.TSNE_LEARNING_RATE,
            pixel_size=config.IMAGE_SIZE
        )
        # Note: If memory limitations arise, you might want to process in chunks.
        converter.process(x.values, y.values, config.IMAGES_DIR, plot_density=True)

    if args.step in ['train', 'all']:
        print("--- Step: Training Model ---")
        data_loader = ImageDataLoader(
            data_dir=config.IMAGES_DIR,
            input_size=config.IMAGE_SIZE[0],
            batch_size=config.BATCH_SIZE
        )
        train_loader, val_loader, classes = data_loader.get_loaders()
        
        print(f"Classes found: {classes}")
        model = get_xception_model(num_classes=len(classes), pretrained=config.PRETRAINED)
        
        trainer = Trainer(model, device=device, lr=config.LEARNING_RATE, momentum=config.MOMENTUM)
        trainer.train(train_loader, val_loader, epochs=config.NUM_EPOCHS)
        
        # Plot History
        plot_training_history(trainer.history)
        
        # Eval
        labels, preds = trainer.predict(val_loader)
        plot_confusion_matrix(labels, preds, classes)
        print_evaluation_metrics(labels, preds, classes)
        
        # Save model
        model_save_path = os.path.join(config.MODELS_DIR, f"{config.MODEL_NAME}_{args.sampling_strategy}.pth")
        trainer.save_model(model_save_path)


if __name__ == "__main__":
    main()
