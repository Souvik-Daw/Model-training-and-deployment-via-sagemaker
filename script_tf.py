
import argparse
import os
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler

if __name__ == "__main__":

    print(f"[Info] TensorFlow Version: {tf.__version__}")

    # -------------------------------------------------------------------
    # 1. Argument Parsing
    # -------------------------------------------------------------------
    parser = argparse.ArgumentParser()

    # Hyperparameters sent by the client
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=0.001)

    # Data, model, and output directories
    parser.add_argument("--model-dir", type=str, default=os.environ.get("SM_MODEL_DIR"))
    parser.add_argument("--train", type=str, default=os.environ.get("SM_CHANNEL_TRAIN"))
    parser.add_argument("--test", type=str, default=os.environ.get("SM_CHANNEL_TEST"))
    parser.add_argument("--train-file", type=str, default="train-V-1.csv")
    parser.add_argument("--test-file", type=str, default="test-V-1.csv")

    args, _ = parser.parse_known_args()

    # -------------------------------------------------------------------
    # 2. Data Loading & Preprocessing
    # -------------------------------------------------------------------
    print("[INFO] Reading data")
    train_df = pd.read_csv(os.path.join(args.train, args.train_file))
    test_df = pd.read_csv(os.path.join(args.test, args.test_file))

    features = list(train_df.columns)
    label = features.pop(-1) # Assuming label is the last column

    X_train = train_df[features].values
    y_train = train_df[label].values
    X_test = test_df[features].values
    y_test = test_df[label].values

    # Determine Input Dimensions and Class Count
    input_dim = X_train.shape[1]
    
    # Check if binary or multiclass
    num_classes = len(np.unique(y_train))
    print(f"[INFO] Input Dim: {input_dim}, Classes: {num_classes}")

    # SCALING: Neural Networks converge faster with scaled data
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # -------------------------------------------------------------------
    # 3. Build Custom Neural Network (ANN)
    # -------------------------------------------------------------------
    print("[INFO] Building Model Architecture")
    model = tf.keras.Sequential([
        # Input Layer
        tf.keras.layers.InputLayer(input_shape=(input_dim,)),
        
        # Hidden Layer 1 (64 neurons)
        tf.keras.layers.Dense(64, activation='relu'),
        
        # Hidden Layer 2 (64 neurons)
        tf.keras.layers.Dense(64, activation='relu'),
        
        # Hidden Layer 3 (64 neurons)
        tf.keras.layers.Dense(64, activation='relu'),
        
        # Output Layer
        # We use different activation based on binary vs multiclass
        tf.keras.layers.Dense(
            1 if num_classes == 2 else num_classes, 
            activation='sigmoid' if num_classes == 2 else 'softmax'
        )
    ])

    # Compile Model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss='binary_crossentropy' if num_classes == 2 else 'sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    model.summary()

    # -------------------------------------------------------------------
    # 4. Train the Model
    # -------------------------------------------------------------------
    print("[INFO] Training Model ...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=args.epochs,
        batch_size=args.batch_size,
        verbose=2
    )

    # -------------------------------------------------------------------
    # 5. Evaluation
    # -------------------------------------------------------------------
    print("\n[INFO] Evaluating on Test Data")
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test Accuracy: {accuracy:.4f}")

    # -------------------------------------------------------------------
    # 6. Save Model
    # -------------------------------------------------------------------
    # Save in TensorFlow SavedModel format.
    # We append a version number '00000001' which is standard for TF Serving.
    save_path = os.path.join(args.model_dir, '00000001')
    model.save(save_path)
    print(f"Model saved to {save_path}")
