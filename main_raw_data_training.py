# main_raw_data_training.py
import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt

from config_simple import Config
from data_loader_raw import RawDataLoader
from dynamic_cnn import DynamicCNN


def main():
    # Initialize configuration
    config = Config()

    # Create directories
    os.makedirs(config.MODEL_SAVE_PATH, exist_ok=True)

    # Initialize components
    data_loader = RawDataLoader(config)
    cnn_model = DynamicCNN(config)

    print("=== TRIGGER WORD DETECTION - RAW DATA TRAINING ===")
    print("Working directly with raw audio files (no augmentation/splitting)")

    # Step 1: Analyze raw data
    print("\n1. Analyzing raw data...")
    data_info = data_loader.analyze_raw_data()

    # Check if we have data
    trigger_count = len(data_info['trigger']['files'])
    non_trigger_count = len(data_info['non_trigger']['files'])

    if trigger_count == 0 or non_trigger_count == 0:
        print("❌ Need both trigger and non-trigger data!")
        return

    # Step 2: Choose strategy based on data characteristics
    strategy = 'fixed'  # Options: 'fixed', 'dynamic'

    # Step 3: Create dataset
    print(f"\n2. Creating dataset using '{strategy}' strategy...")
    X, y, file_info = data_loader.create_dataset_from_raw(strategy=strategy)

    # Step 4: Prepare data for training
    if strategy == 'dynamic':
        X_processed, y_processed, input_shape = data_loader.prepare_dynamic_dataset(X, y)
        input_shape = (input_shape[0], input_shape[1], 1)
    else:
        # For fixed strategy, X is already uniform
        X_processed = np.array(X)[..., np.newaxis]
        y_processed = np.array(y)
        input_shape = X_processed[0].shape

    print(f"📦 Input shape: {input_shape}")

    # Step 5: Split data
    print("\n3. Splitting data...")
    X_temp, X_test, y_temp, y_test = train_test_split(
        X_processed, y_processed, test_size=config.TEST_SPLIT,
        random_state=42, stratify=y_processed
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=config.VALIDATION_SPLIT,
        random_state=42, stratify=y_temp
    )

    print(f"   Training set: {X_train.shape[0]} samples")
    print(f"   Validation set: {X_val.shape[0]} samples")
    print(f"   Test set: {X_test.shape[0]} samples")

    # Step 6: Compute class weights
    print("\n4. Computing class weights...")
    class_weights = compute_class_weight(
        'balanced',
        classes=np.unique(y_train),
        y=y_train
    )
    class_weights = dict(enumerate(class_weights))
    print(f"   Class weights: {class_weights}")

    # Step 7: Build model
    print("\n5. Building model...")
    model = cnn_model.build_dynamic_model(input_shape)
    model.summary()

    # Step 8: Train model
    print("\n6. Training model...")
    history = model.fit(
        X_train, y_train,
        batch_size=config.BATCH_SIZE,
        epochs=config.EPOCHS,
        validation_data=(X_val, y_val),
        class_weight=class_weights,
        callbacks=cnn_model.get_callbacks(),
        verbose=1
    )

    # Step 9: Evaluate model
    print("\n7. Evaluating model...")
    test_results = model.evaluate(X_test, y_test, verbose=0)

    print(f"📊 Test Results:")
    print(f"   Loss: {test_results[0]:.4f}")
    print(f"   Accuracy: {test_results[1]:.4f}")
    if len(test_results) > 2:
        print(f"   Precision: {test_results[2]:.4f}")
        print(f"   Recall: {test_results[3]:.4f}")

    # Step 10: Plot training history
    print("\n8. Plotting training history...")
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(config.MODEL_SAVE_PATH, 'training_history.png'))
    plt.show()

    # Step 11: Save final model
    print("\n9. Saving model...")
    model.save(os.path.join(config.MODEL_SAVE_PATH, 'trigger_detector_raw.h5'))

    print("\n✅ TRAINING COMPLETED SUCCESSFULLY!")
    print(f"💾 Model saved to: {config.MODEL_SAVE_PATH}")
    print(f"📈 Test Accuracy: {test_results[1]:.4f}")


if __name__ == "__main__":
    main()