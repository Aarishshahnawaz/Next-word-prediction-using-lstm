"""
LSTM Model Training Script
==========================
This script trains the next-word prediction model using LSTM.

Author: Data Science Student
Purpose: Educational project for learning deep learning
"""

import os
import sys
import numpy as np
import pickle
import json
import matplotlib.pyplot as plt
from datetime import datetime

# TensorFlow imports
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

# Import our custom preprocessing functions
from utils.preprocessing import preprocess_pipeline
from utils.model_utils import get_model_summary


def create_model(vocab_size, sequence_length, embedding_dim=100, lstm_units=150):
    """
    Build the LSTM neural network for next word prediction.
    
    Architecture Explanation (Simple English):
    ------------------------------------------
    1. Embedding Layer: Converts words (numbers) into meaningful vectors
       - Like giving each word a "meaning coordinate" in space
       
    2. LSTM Layer: Learns patterns in word sequences
       - Remembers context from previous words
       - Understands "artificial intelligence" should be followed by words like "is", "has", etc.
       
    3. Dropout Layer: Prevents overfitting
       - Randomly ignores 20% of connections during training
       - Makes model more robust and generalizable
       
    4. Dense Layer: Outputs probability for each word
       - Gives a probability score for every word in vocabulary
       - Highest probability word is the prediction
    
    Parameters:
    -----------
    vocab_size : int
        Total number of unique words in vocabulary
    sequence_length : int
        Length of input sequences
    embedding_dim : int
        Size of word embedding vectors (default: 100)
    lstm_units : int
        Number of LSTM units/neurons (default: 150)
    
    Returns:
    --------
    model : Sequential
        Compiled LSTM model ready for training
    """
    print("\n" + "="*70)
    print(" BUILDING LSTM MODEL ARCHITECTURE ".center(70, "="))
    print("="*70 + "\n")
    
    # Initialize the model
    model = Sequential(name='Next_Word_LSTM')
    
    # Layer 1: Embedding Layer
    # Converts each word ID into a dense vector of 'embedding_dim' size
    # Input: sequence of word IDs [5, 12, 8, ...]
    # Output: sequence of word vectors [[0.2, 0.5, ...], [0.1, 0.3, ...], ...]
    model.add(Embedding(
        input_dim=vocab_size,              # Total vocabulary size
        output_dim=embedding_dim,          # Embedding vector size
        input_length=sequence_length - 1,  # Input sequence length (minus label)
        name='embedding_layer'
    ))
    print(f"[OK] Layer 1: Embedding")
    print(f"  - Input: {vocab_size} words")
    print(f"  - Output: {embedding_dim}-dimensional vectors")
    print(f"  - Purpose: Convert words to meaningful number vectors\n")
    
    # Layer 2: LSTM Layer
    # Processes the sequence and learns temporal patterns
    # This is the "brain" that remembers context
    model.add(LSTM(
        units=lstm_units,
        return_sequences=False,  # Only return final output (not intermediate)
        name='lstm_layer'
    ))
    print(f"[OK] Layer 2: LSTM")
    print(f"  - Units: {lstm_units} neurons")
    print(f"  - Purpose: Learn patterns and remember context")
    print(f"  - Memory: Can remember long-term dependencies\n")
    
    # Layer 3: Dropout Layer
    # Randomly drops 20% of connections to prevent overfitting
    # Like studying with distractions to learn better!
    model.add(Dropout(
        rate=0.2,
        name='dropout_layer'
    ))
    print(f"[OK] Layer 3: Dropout")
    print(f"  - Rate: 20%")
    print(f"  - Purpose: Prevent memorization, improve generalization\n")
    
    # Layer 4: Dense Output Layer
    # Outputs probability distribution over all words
    # Uses softmax so probabilities sum to 1
    model.add(Dense(
        units=vocab_size,
        activation='softmax',  # Converts to probabilities
        name='output_layer'
    ))
    print(f"[OK] Layer 4: Dense Output")
    print(f"  - Units: {vocab_size} (one per word)")
    print(f"  - Activation: Softmax (outputs probabilities)")
    print(f"  - Purpose: Predict probability for each word\n")
    
    print("="*70)
    print(" MODEL ARCHITECTURE COMPLETE ".center(70, "="))
    print("="*70 + "\n")
    
    return model


def compile_model(model, learning_rate=0.01):
    """
    Compile the model with optimizer and loss function.
    
    What is Compiling? (Simple English)
    -----------------------------------
    Think of compiling as "configuring the learning strategy":
    - Optimizer: HOW the model learns (Adam is smart and adaptive)
    - Loss: WHAT error to minimize (categorical crossentropy for classification)
    - Metrics: WHAT to track (accuracy - % of correct predictions)
    
    Parameters:
    -----------
    model : Sequential
        The model to compile
    learning_rate : float
        How fast the model learns (0.01 is moderate speed)
    
    Returns:
    --------
    model : Sequential
        Compiled model ready for training
    """
    print("Compiling model...")
    print("-" * 70)
    
    # Compile with:
    # - Adam optimizer: Adaptive learning rate, works well for most cases
    # - Categorical crossentropy: Standard loss for multi-class classification
    # - Accuracy: Track prediction accuracy during training
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print(f"[OK] Optimizer: Adam (learning_rate={learning_rate})")
    print(f"[OK] Loss Function: Categorical Crossentropy")
    print(f"[OK] Metrics: Accuracy")
    print()
    
    return model


def prepare_data(X, y, vocab_size, test_size=0.2, random_state=42):
    """
    Prepare and split data for training.
    
    What This Does (Simple English):
    --------------------------------
    1. Splits data into training (80%) and validation (20%)
    2. Converts labels to one-hot encoding
    
    Why Split Data?
    - Training set: Model learns from this
    - Validation set: Check if model works on unseen data
    
    What is One-Hot Encoding?
    - Converts word ID to binary vector
    - Example: word_id=3 in vocab_size=5 → [0, 0, 0, 1, 0]
    
    Parameters:
    -----------
    X : numpy.ndarray
        Input sequences
    y : numpy.ndarray
        Target labels (word IDs)
    vocab_size : int
        Total vocabulary size
    test_size : float
        Proportion of data for validation (default: 0.2 = 20%)
    random_state : int
        Random seed for reproducibility
    
    Returns:
    --------
    tuple
        (X_train, X_val, y_train, y_val) - Split and encoded data
    """
    print("\n" + "="*70)
    print(" PREPARING TRAINING DATA ".center(70, "="))
    print("="*70 + "\n")
    
    # Split into training and validation sets
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, 
        test_size=test_size, 
        random_state=random_state,
        shuffle=True  # Shuffle for better training
    )
    
    print(f"[OK] Data split: {int((1-test_size)*100)}% training, {int(test_size*100)}% validation")
    print(f"  - Training samples: {len(X_train):,}")
    print(f"  - Validation samples: {len(X_val):,}")
    print()
    
    # Convert labels to one-hot encoding
    print("Converting labels to one-hot encoding...")
    y_train_encoded = to_categorical(y_train, num_classes=vocab_size)
    y_val_encoded = to_categorical(y_val, num_classes=vocab_size)
    
    print(f"[OK] Labels encoded")
    print(f"  - Original label shape: {y_train.shape}")
    print(f"  - Encoded label shape: {y_train_encoded.shape}")
    print(f"  - Each label is now a {vocab_size}-dimensional vector")
    print()
    
    return X_train, X_val, y_train_encoded, y_val_encoded


def create_callbacks(model_save_path):
    """
    Create training callbacks for better model training.
    
    What are Callbacks? (Simple English)
    ------------------------------------
    Callbacks are like "training assistants" that:
    1. Save the best model automatically
    2. Stop training if model stops improving (saves time)
    
    Parameters:
    -----------
    model_save_path : str
        Path where best model will be saved
    
    Returns:
    --------
    list
        List of callback objects
    """
    print("Creating training callbacks...")
    print("-" * 70)
    
    # Callback 1: Save the best model
    # Monitors validation accuracy and saves when it improves
    checkpoint = ModelCheckpoint(
        filepath=model_save_path,
        monitor='val_accuracy',      # Watch validation accuracy
        save_best_only=True,         # Only save if better than previous
        mode='max',                  # We want to maximize accuracy
        verbose=1                    # Print when saving
    )
    print(f"[OK] ModelCheckpoint: Save best model to {model_save_path}")
    
    # Callback 2: Early stopping
    # Stops training if validation accuracy doesn't improve for 5 epochs
    early_stop = EarlyStopping(
        monitor='val_accuracy',      # Watch validation accuracy
        patience=5,                  # Wait 5 epochs before stopping
        mode='max',                  # We want to maximize accuracy
        verbose=1,                   # Print when stopping
        restore_best_weights=True    # Restore best weights when stopping
    )
    print(f"[OK] EarlyStopping: Stop if no improvement for 5 epochs")
    print()
    
    return [checkpoint, early_stop]


def save_training_history(history, save_path):
    """
    Save training history (accuracy and loss) to file.
    
    Parameters:
    -----------
    history : History
        Training history object from model.fit()
    save_path : str
        Path to save history
    """
    # Convert history to dictionary
    history_dict = {
        'accuracy': [float(x) for x in history.history['accuracy']],
        'val_accuracy': [float(x) for x in history.history['val_accuracy']],
        'loss': [float(x) for x in history.history['loss']],
        'val_loss': [float(x) for x in history.history['val_loss']]
    }
    
    # Save as JSON
    with open(save_path, 'w') as f:
        json.dump(history_dict, f, indent=4)
    
    print(f"[OK] Training history saved to {save_path}")


def plot_training_history(history, save_path):
    """
    Plot and save training history graphs.
    
    Creates two graphs:
    1. Accuracy over epochs (training vs validation)
    2. Loss over epochs (training vs validation)
    
    Parameters:
    -----------
    history : History
        Training history from model.fit()
    save_path : str
        Path to save the plot
    """
    print("\nGenerating training history plots...")
    
    # Create figure with 2 subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Accuracy
    ax1.plot(history.history['accuracy'], label='Training Accuracy', marker='o')
    ax1.plot(history.history['val_accuracy'], label='Validation Accuracy', marker='s')
    ax1.set_title('Model Accuracy Over Epochs', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Accuracy', fontsize=12)
    ax1.legend(loc='lower right')
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Loss
    ax2.plot(history.history['loss'], label='Training Loss', marker='o')
    ax2.plot(history.history['val_loss'], label='Validation Loss', marker='s')
    ax2.set_title('Model Loss Over Epochs', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Loss', fontsize=12)
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"[OK] Training plots saved to {save_path}")
    plt.close()


def save_model_config(config, save_path):
    """
    Save model configuration for later use.
    
    Parameters:
    -----------
    config : dict
        Configuration dictionary
    save_path : str
        Path to save configuration
    """
    with open(save_path, 'wb') as f:
        pickle.dump(config, f)
    
    print(f"[OK] Model configuration saved to {save_path}")


def main():
    """
    Main training pipeline.
    
    This function orchestrates the entire training process:
    1. Load and preprocess data
    2. Build model
    3. Train model
    4. Save everything
    """
    print("\n" + "="*70)
    print(" NEXT WORD PREDICTION - LSTM MODEL TRAINING ".center(70, "="))
    print("="*70 + "\n")
    
    start_time = datetime.now()
    print(f"Training started at: {start_time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # ==================== CONFIGURATION ====================
    # Paths
    CORPUS_PATH = 'data/corpus.txt'
    TOKENIZER_PATH = 'models/tokenizer.pkl'
    MODEL_PATH = 'models/lstm_model.keras'
    CONFIG_PATH = 'models/model_config.pkl'
    HISTORY_PATH = 'models/training_history.json'
    PLOT_PATH = 'models/training_history.png'
    
    # Hyperparameters
    SEQUENCE_LENGTH = 10      # Maximum input sequence length
    EMBEDDING_DIM = 100       # Word embedding dimension
    LSTM_UNITS = 150          # Number of LSTM neurons
    BATCH_SIZE = 32           # Training batch size
    EPOCHS = 50               # Maximum epochs (early stopping will prevent overfitting)
    VALIDATION_SPLIT = 0.2    # 20% for validation
    
    print("Configuration:")
    print("-" * 70)
    print(f"Corpus Path:        {CORPUS_PATH}")
    print(f"Sequence Length:    {SEQUENCE_LENGTH}")
    print(f"Embedding Dim:      {EMBEDDING_DIM}")
    print(f"LSTM Units:         {LSTM_UNITS}")
    print(f"Batch Size:         {BATCH_SIZE}")
    print(f"Max Epochs:         {EPOCHS}")
    print(f"Validation Split:   {int(VALIDATION_SPLIT*100)}%")
    print()
    
    # ==================== STEP 1: PREPROCESS DATA ====================
    print("\n" + "="*70)
    print(" STEP 1: PREPROCESSING DATA ".center(70, "="))
    print("="*70 + "\n")
    
    X, y, tokenizer, max_sequence_length, vocab_size = preprocess_pipeline(
        corpus_path=CORPUS_PATH,
        tokenizer_save_path=TOKENIZER_PATH,
        sequence_length=SEQUENCE_LENGTH
    )
    
    # ==================== STEP 2: PREPARE DATA ====================
    X_train, X_val, y_train, y_val = prepare_data(
        X, y, vocab_size, 
        test_size=VALIDATION_SPLIT
    )
    
    # ==================== STEP 3: BUILD MODEL ====================
    print("\n" + "="*70)
    print(" STEP 2: BUILDING MODEL ".center(70, "="))
    print("="*70 + "\n")
    
    model = create_model(
        vocab_size=vocab_size,
        sequence_length=max_sequence_length,
        embedding_dim=EMBEDDING_DIM,
        lstm_units=LSTM_UNITS
    )
    
    # Compile model
    model = compile_model(model)
    
    # Display model summary
    get_model_summary(model)
    
    # ==================== STEP 4: CREATE CALLBACKS ====================
    callbacks = create_callbacks(MODEL_PATH)
    
    # ==================== STEP 5: TRAIN MODEL ====================
    print("\n" + "="*70)
    print(" STEP 3: TRAINING MODEL ".center(70, "="))
    print("="*70 + "\n")
    
    print("Training will begin now. This may take a few minutes...")
    print("Watch the progress below:\n")
    print("-" * 70)
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1  # Show progress bar
    )
    
    print("\n" + "-" * 70)
    print("[OK] Training completed!")
    print()
    
    # ==================== STEP 6: SAVE RESULTS ====================
    print("\n" + "="*70)
    print(" STEP 4: SAVING RESULTS ".center(70, "="))
    print("="*70 + "\n")
    
    # Save configuration
    config = {
        'vocab_size': vocab_size,
        'sequence_length': max_sequence_length,
        'embedding_dim': EMBEDDING_DIM,
        'lstm_units': LSTM_UNITS
    }
    save_model_config(config, CONFIG_PATH)
    
    # Save training history
    save_training_history(history, HISTORY_PATH)
    
    # Plot training history
    plot_training_history(history, PLOT_PATH)
    
    # ==================== STEP 7: DISPLAY FINAL RESULTS ====================
    print("\n" + "="*70)
    print(" TRAINING SUMMARY ".center(70, "="))
    print("="*70 + "\n")
    
    # Get final metrics
    final_train_acc = history.history['accuracy'][-1]
    final_val_acc = history.history['val_accuracy'][-1]
    final_train_loss = history.history['loss'][-1]
    final_val_loss = history.history['val_loss'][-1]
    
    # Get best metrics
    best_val_acc = max(history.history['val_accuracy'])
    best_epoch = history.history['val_accuracy'].index(best_val_acc) + 1
    
    end_time = datetime.now()
    training_duration = end_time - start_time
    
    print(f"Training Duration:     {training_duration}")
    print(f"Total Epochs Run:      {len(history.history['accuracy'])}")
    print(f"Best Epoch:            {best_epoch}")
    print()
    print("Final Metrics:")
    print(f"  Training Accuracy:   {final_train_acc*100:.2f}%")
    print(f"  Validation Accuracy: {final_val_acc*100:.2f}%")
    print(f"  Training Loss:       {final_train_loss:.4f}")
    print(f"  Validation Loss:     {final_val_loss:.4f}")
    print()
    print("Best Metrics:")
    print(f"  Best Val Accuracy:   {best_val_acc*100:.2f}% (Epoch {best_epoch})")
    print()
    print("Files Created:")
    print(f"  [OK] Trained Model:     {MODEL_PATH}")
    print(f"  [OK] Tokenizer:         {TOKENIZER_PATH}")
    print(f"  [OK] Configuration:     {CONFIG_PATH}")
    print(f"  [OK] Training History:  {HISTORY_PATH}")
    print(f"  [OK] Training Plot:     {PLOT_PATH}")
    print()
    
    print("="*70)
    print(" TRAINING COMPLETE! SUCCESS! [OK] ".center(70, "="))
    print("="*70 + "\n")
    
    print("Next Steps:")
    print("  1. [OK] Model has been trained and saved")
    print("  2. [OK] Check training_history.png for visualization")
    print("  3. --> Ready to build prediction functions and Streamlit app!")
    print()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user.")
        sys.exit(0)
    except Exception as e:
        print(f"\n\nError during training: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
