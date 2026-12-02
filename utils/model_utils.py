"""
Model Building Utilities for LSTM Next Word Prediction
=======================================================
This module contains functions to build and manage the LSTM model.

Author: Data Science Student
Purpose: Educational project for learning deep learning
"""

import numpy as np
import os
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
import pickle


def create_lstm_model(vocab_size, sequence_length, embedding_dim=100, lstm_units=150):
    """
    Build the LSTM neural network architecture.
    
    What is LSTM?
    - LSTM (Long Short-Term Memory) is a type of neural network
    - It's designed to remember patterns in sequential data (like text)
    - Perfect for predicting the next word based on previous words
    
    Model Architecture:
    1. Embedding Layer: Converts words (numbers) into dense vectors
    2. LSTM Layer: Learns patterns in the word sequences
    3. Dropout Layer: Prevents overfitting (memorizing training data)
    4. Dense Layer: Outputs probability for each word in vocabulary
    
    Parameters:
    -----------
    vocab_size : int
        Number of unique words in vocabulary
    sequence_length : int
        Length of input sequences
    embedding_dim : int
        Dimension of word embeddings (default: 100)
        Higher = more information per word, but slower training
    lstm_units : int
        Number of LSTM units (default: 150)
        Higher = more learning capacity, but slower training
    
    Returns:
    --------
    Sequential
        Compiled LSTM model ready for training
    
    Example:
    --------
    >>> model = create_lstm_model(vocab_size=1000, sequence_length=10)
    >>> model.summary()
    """
    print("\n" + "="*60)
    print("BUILDING LSTM MODEL")
    print("="*60 + "\n")
    
    # Initialize sequential model (layers stacked one after another)
    model = Sequential()
    
    # Layer 1: Embedding Layer
    # Converts each word (integer) into a dense vector of size embedding_dim
    # Think of it as learning the "meaning" of each word as numbers
    model.add(Embedding(
        input_dim=vocab_size,           # Total number of unique words
        output_dim=embedding_dim,        # Size of word vectors
        input_length=sequence_length-1   # Length of input sequences (-1 for label)
    ))
    print(f"✓ Added Embedding Layer: {vocab_size} words -> {embedding_dim} dimensions")
    
    # Layer 2: LSTM Layer
    # Processes the sequence and learns patterns
    # return_sequences=False means only return output at the end
    model.add(LSTM(
        units=lstm_units,
        return_sequences=False
    ))
    print(f"✓ Added LSTM Layer: {lstm_units} units")
    
    # Layer 3: Dropout Layer
    # Randomly "drops" 20% of connections during training
    # Prevents the model from memorizing training data (overfitting)
    model.add(Dropout(0.2))
    print(f"✓ Added Dropout Layer: 20% dropout rate")
    
    # Layer 4: Dense Output Layer
    # Outputs probability for each word in vocabulary
    # activation='softmax' ensures probabilities sum to 1
    model.add(Dense(
        units=vocab_size,
        activation='softmax'
    ))
    print(f"✓ Added Dense Output Layer: {vocab_size} outputs (one per word)")
    
    print("\n" + "="*60)
    print("MODEL ARCHITECTURE COMPLETE")
    print("="*60 + "\n")
    
    return model


def compile_model(model, learning_rate=0.001):
    """
    Compile the model with optimizer and loss function.
    
    What is compiling?
    - Configures the model for training
    - Defines how the model learns (optimizer)
    - Defines how to measure errors (loss function)
    - Defines what metrics to track (accuracy)
    
    Parameters:
    -----------
    model : Sequential
        The LSTM model to compile
    learning_rate : float
        How fast the model learns (default: 0.001)
        Lower = slower but more stable learning
        Higher = faster but might miss optimal solution
    
    Returns:
    --------
    Sequential
        Compiled model ready for training
    
    Example:
    --------
    >>> model = compile_model(model, learning_rate=0.001)
    """
    # Compile the model
    # optimizer='adam': Smart learning algorithm that adapts during training
    # loss='categorical_crossentropy': Measures error for classification
    # metrics=['accuracy']: Track prediction accuracy
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    print("✓ Model compiled successfully")
    print(f"  - Optimizer: Adam")
    print(f"  - Loss function: Categorical Crossentropy")
    print(f"  - Metrics: Accuracy")
    print()
    
    return model


def prepare_labels(y, vocab_size):
    """
    Convert labels to one-hot encoded format.
    
    What is one-hot encoding?
    - Converts a number into a binary vector
    - Example: If vocab_size=5 and word=2:
      Original: 2
      One-hot:  [0, 0, 1, 0, 0]  (only position 2 is 1)
    
    Why do we need this?
    - Neural networks work better with this format for classification
    - Each position represents the probability of that word
    
    Parameters:
    -----------
    y : numpy.ndarray
        Array of label indices
    vocab_size : int
        Total number of unique words
    
    Returns:
    --------
    numpy.ndarray
        One-hot encoded labels
    
    Example:
    --------
    >>> y = np.array([1, 2, 3])
    >>> y_encoded = prepare_labels(y, vocab_size=5)
    >>> print(y_encoded.shape)  # (3, 5)
    """
    y_encoded = to_categorical(y, num_classes=vocab_size)
    
    print(f"✓ Labels converted to one-hot encoding")
    print(f"  - Original shape: {y.shape}")
    print(f"  - Encoded shape: {y_encoded.shape}")
    print()
    
    return y_encoded


def create_callbacks(model_save_path):
    """
    Create training callbacks for model improvement.
    
    What are callbacks?
    - Functions that run during training
    - Help save the best model and prevent overfitting
    
    Callbacks used:
    1. ModelCheckpoint: Saves the best model during training
    2. EarlyStopping: Stops training if model stops improving
    
    Parameters:
    -----------
    model_save_path : str
        Path where the best model will be saved
    
    Returns:
    --------
    list
        List of callback objects
    
    Example:
    --------
    >>> callbacks = create_callbacks('models/best_model.h5')
    """
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    
    # Callback 1: Save the best model
    # Saves model when validation accuracy improves
    checkpoint = ModelCheckpoint(
        model_save_path,
        monitor='accuracy',      # Watch the accuracy metric
        save_best_only=True,     # Only save when accuracy improves
        mode='max',              # We want to maximize accuracy
        verbose=1                # Print messages when saving
    )
    
    # Callback 2: Stop training if no improvement
    # Prevents wasting time training when model stops improving
    early_stop = EarlyStopping(
        monitor='accuracy',      # Watch the accuracy metric
        patience=5,              # Stop after 5 epochs with no improvement
        mode='max',              # We want to maximize accuracy
        verbose=1,               # Print message when stopping
        restore_best_weights=True  # Use the best weights found
    )
    
    print("✓ Training callbacks created")
    print(f"  - ModelCheckpoint: Save best model to {model_save_path}")
    print(f"  - EarlyStopping: Stop after 5 epochs without improvement")
    print()
    
    return [checkpoint, early_stop]


def save_model_config(config_data, file_path):
    """
    Save model configuration for later use.
    
    Why save configuration?
    - When loading the model later, we need to remember:
      * Vocabulary size
      * Sequence length
      * Other settings
    
    Parameters:
    -----------
    config_data : dict
        Dictionary containing model configuration
    file_path : str
        Path where configuration will be saved
    
    Example:
    --------
    >>> config = {'vocab_size': 1000, 'sequence_length': 10}
    >>> save_model_config(config, 'models/config.pkl')
    """
    try:
        # Create directory if it doesn't exist
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        
        # Save configuration using pickle
        with open(file_path, 'wb') as file:
            pickle.dump(config_data, file)
        
        print(f"✓ Model configuration saved to {file_path}")
        print(f"  - Vocabulary size: {config_data.get('vocab_size')}")
        print(f"  - Sequence length: {config_data.get('sequence_length')}")
        print()
    
    except Exception as e:
        raise Exception(f"Error saving configuration: {str(e)}")


def load_model_config(file_path):
    """
    Load model configuration.
    
    Parameters:
    -----------
    file_path : str
        Path to the saved configuration file
    
    Returns:
    --------
    dict
        Dictionary containing model configuration
    
    Example:
    --------
    >>> config = load_model_config('models/config.pkl')
    >>> print(config['vocab_size'])
    """
    try:
        with open(file_path, 'rb') as file:
            config = pickle.load(file)
        
        print(f"✓ Model configuration loaded from {file_path}")
        return config
    
    except FileNotFoundError:
        raise FileNotFoundError(f"Configuration file not found: {file_path}")
    except Exception as e:
        raise Exception(f"Error loading configuration: {str(e)}")


def load_trained_model(model_path):
    """
    Load a previously trained model.
    
    Parameters:
    -----------
    model_path : str
        Path to the saved model file
    
    Returns:
    --------
    Sequential
        Loaded model ready for predictions
    
    Example:
    --------
    >>> model = load_trained_model('models/best_model.h5')
    >>> predictions = model.predict(input_sequence)
    """
    try:
        model = load_model(model_path)
        
        print(f"✓ Model loaded from {model_path}")
        return model
    
    except FileNotFoundError:
        raise FileNotFoundError(f"Model file not found: {model_path}")
    except Exception as e:
        raise Exception(f"Error loading model: {str(e)}")


def get_model_summary(model):
    """
    Display model architecture summary.
    
    Parameters:
    -----------
    model : Sequential
        The model to summarize
    
    Example:
    --------
    >>> get_model_summary(model)
    """
    print("\n" + "="*60)
    print("MODEL SUMMARY")
    print("="*60 + "\n")
    
    model.summary()
    
    # Calculate total parameters
    trainable_params = sum([np.prod(w.shape) for w in model.trainable_weights])
    
    print("\n" + "="*60)
    print(f"Total trainable parameters: {trainable_params:,}")
    print("="*60 + "\n")


# Display information when module is imported
if __name__ == "__main__":
    print("Model Building Module loaded successfully!")
    print("Available functions:")
    print("  - create_lstm_model()")
    print("  - compile_model()")
    print("  - prepare_labels()")
    print("  - create_callbacks()")
    print("  - save_model_config()")
    print("  - load_model_config()")
    print("  - load_trained_model()")
    print("  - get_model_summary()")
