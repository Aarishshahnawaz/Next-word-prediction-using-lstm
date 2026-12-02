"""
Text Preprocessing Utilities for Next Word Prediction
======================================================
This module contains functions to prepare text data for LSTM training.

Author: Data Science Student
Purpose: Educational project for learning NLP and deep learning
"""

import numpy as np
import pickle
import os
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences


def load_text_data(file_path):
    """Load text data from a file."""
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            text = file.read()
        
        if not text or len(text.strip()) == 0:
            raise ValueError("The text file is empty!")
        
        print(f"[OK] Successfully loaded text data")
        print(f"  - Total characters: {len(text)}")
        print(f"  - Total words: {len(text.split())}")
        
        return text
    
    except FileNotFoundError:
        raise FileNotFoundError(f"File not found: {file_path}")
    except Exception as e:
        raise Exception(f"Error loading text data: {str(e)}")


def clean_text(text):
    """Clean and normalize text data."""
    text = text.lower()
    text = ' '.join(text.split())
    text = text.strip()
    
    print(f"[OK] Text cleaned successfully")
    
    return text


def create_tokenizer(text, num_words=None):
    """Create a tokenizer and fit it on the text data."""
    tokenizer = Tokenizer(num_words=num_words, 
                          filters='!"#$%&()*+,-./:;<=>?@[\\]^_`{|}~\t\n',
                          lower=True,
                          oov_token='<OOV>')
    
    tokenizer.fit_on_texts([text])
    
    vocab_size = len(tokenizer.word_index) + 1
    
    print(f"[OK] Tokenizer created successfully")
    print(f"  - Vocabulary size: {vocab_size} unique words")
    print(f"  - Sample words: {list(tokenizer.word_index.items())[:5]}")
    
    return tokenizer


def create_sequences(text, tokenizer, sequence_length=10):
    """
    Create input sequences using SLIDING WINDOW approach.
    
    FIXED: Uses sliding window to maintain context properly.
    Example: "natural language processing enables" with window=4
    Creates: [natural, language, processing] -> enables
             [language, processing, enables] -> computers
    """
    token_list = tokenizer.texts_to_sequences([text])[0]
    
    print(f"[OK] Text converted to tokens")
    print(f"  - Total tokens: {len(token_list)}")
    
    input_sequences = []
    
    # FIXED: Sliding window instead of cumulative from start
    for i in range(len(token_list)):
        sequence = token_list[i:i + sequence_length]
        
        if len(sequence) == sequence_length:
            input_sequences.append(sequence)
        elif len(sequence) >= 2 and i + sequence_length >= len(token_list):
            input_sequences.append(sequence)
    
    print(f"[OK] Created {len(input_sequences)} sequences using sliding window")
    
    if len(input_sequences) == 0:
        raise ValueError("No sequences created! Check your text data.")
    
    input_sequences = pad_sequences(input_sequences, 
                                     maxlen=sequence_length, 
                                     padding='pre')
    
    print(f"[OK] Sequences padded to length {sequence_length}")
    
    X = input_sequences[:, :-1]
    y = input_sequences[:, -1]
    
    print(f"[OK] Data split into inputs and labels")
    print(f"  - Input shape: {X.shape}")
    print(f"  - Labels shape: {y.shape}")
    
    return X, y, sequence_length


def save_tokenizer(tokenizer, file_path):
    """Save the tokenizer to a file."""
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        
        with open(file_path, 'wb') as file:
            pickle.dump(tokenizer, file)
        
        print(f"[OK] Tokenizer saved to {file_path}")
    
    except Exception as e:
        raise Exception(f"Error saving tokenizer: {str(e)}")


def load_tokenizer(file_path):
    """Load a previously saved tokenizer."""
    try:
        with open(file_path, 'rb') as file:
            tokenizer = pickle.load(file)
        
        print(f"[OK] Tokenizer loaded from {file_path}")
        return tokenizer
    
    except FileNotFoundError:
        raise FileNotFoundError(f"Tokenizer file not found: {file_path}")
    except Exception as e:
        raise Exception(f"Error loading tokenizer: {str(e)}")


def preprocess_pipeline(corpus_path, tokenizer_save_path, sequence_length=10):
    """Complete preprocessing pipeline."""
    print("\n" + "="*60)
    print("STARTING TEXT PREPROCESSING PIPELINE")
    print("="*60 + "\n")
    
    print("Step 1: Loading text data...")
    text = load_text_data(corpus_path)
    print()
    
    print("Step 2: Cleaning text...")
    text = clean_text(text)
    print()
    
    print("Step 3: Creating tokenizer...")
    tokenizer = create_tokenizer(text)
    vocab_size = len(tokenizer.word_index) + 1
    print()
    
    print("Step 4: Creating sequences...")
    X, y, max_sequence_length = create_sequences(text, tokenizer, sequence_length)
    print()
    
    print("Step 5: Saving tokenizer...")
    save_tokenizer(tokenizer, tokenizer_save_path)
    print()
    
    print("="*60)
    print("PREPROCESSING COMPLETE!")
    print("="*60)
    print(f"\nSummary:")
    print(f"  - Vocabulary size: {vocab_size}")
    print(f"  - Sequence length: {max_sequence_length}")
    print(f"  - Training samples: {len(X)}")
    print(f"  - Input shape: {X.shape}")
    print(f"  - Output shape: {y.shape}")
    print()
    
    return X, y, tokenizer, max_sequence_length, vocab_size


def prepare_input_sequence(text, tokenizer, max_sequence_length):
    """Prepare user input text for prediction."""
    text = clean_text(text)
    token_list = tokenizer.texts_to_sequences([text])[0]
    
    if len(token_list) == 0:
        raise ValueError("Input text contains no recognized words!")
    
    if len(token_list) >= max_sequence_length:
        token_list = token_list[-(max_sequence_length-1):]
    
    token_list = pad_sequences([token_list], 
                               maxlen=max_sequence_length-1, 
                               padding='pre')
    
    return token_list
