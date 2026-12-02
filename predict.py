"""
Prediction Module for Next Word Prediction
===========================================
This module loads the trained LSTM model and makes predictions.

Author: Data Science Student
Purpose: Educational project for learning deep learning predictions
"""

import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


class NextWordPredictor:
    """
    A class to handle next word predictions using the trained LSTM model.
    
    What This Class Does (Simple English):
    --------------------------------------
    1. Loads the trained model from file
    2. Loads the tokenizer (word-to-number mappings)
    3. Takes your input sentence
    4. Predicts what word should come next
    5. Shows you the top predictions with confidence scores
    """
    
    def __init__(self, model_path='models/lstm_model.keras', 
                 tokenizer_path='models/tokenizer.pkl',
                 config_path='models/model_config.pkl'):
        """
        Initialize the predictor by loading all necessary files.
        
        Parameters:
        -----------
        model_path : str
            Path to the saved LSTM model
        tokenizer_path : str
            Path to the saved tokenizer
        config_path : str
            Path to the saved configuration
        """
        print("\n" + "="*70)
        print(" INITIALIZING NEXT WORD PREDICTOR ".center(70, "="))
        print("="*70 + "\n")
        
        # Load the trained model
        print("Loading trained LSTM model...")
        try:
            self.model = load_model(model_path)
            print(f"[OK] Model loaded from {model_path}")
        except Exception as e:
            raise Exception(f"Failed to load model: {str(e)}")
        
        # Load the tokenizer
        print("\nLoading tokenizer...")
        try:
            with open(tokenizer_path, 'rb') as f:
                self.tokenizer = pickle.load(f)
            print(f"[OK] Tokenizer loaded from {tokenizer_path}")
        except Exception as e:
            raise Exception(f"Failed to load tokenizer: {str(e)}")
        
        # Load configuration
        print("\nLoading model configuration...")
        try:
            with open(config_path, 'rb') as f:
                config = pickle.load(f)
            self.vocab_size = config['vocab_size']
            self.sequence_length = config['sequence_length']
            print(f"[OK] Configuration loaded")
            print(f"  - Vocabulary size: {self.vocab_size}")
            print(f"  - Sequence length: {self.sequence_length}")
        except Exception as e:
            raise Exception(f"Failed to load configuration: {str(e)}")
        
        # Get word index (word -> number mapping)
        self.word_index = self.tokenizer.word_index
        
        # Create reverse index (number -> word mapping)
        # This is used to convert predicted numbers back to words
        self.index_word = {index: word for word, index in self.word_index.items()}
        
        print("\n" + "="*70)
        print(" PREDICTOR READY! ".center(70, "="))
        print("="*70 + "\n")
    
    
    def preprocess_text(self, text):
        """
        Preprocess input text the same way as during training.
        
        What This Does (Simple English):
        --------------------------------
        1. Converts text to lowercase
        2. Removes extra spaces
        3. Prepares text for tokenization
        
        Parameters:
        -----------
        text : str
            Input text from user
        
        Returns:
        --------
        str
            Cleaned text
        """
        # Convert to lowercase
        text = text.lower()
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        # Remove trailing punctuation for better predictions
        text = text.strip()
        
        return text
    
    
    def encode_text(self, text):
        """
        Convert text to numerical sequence.
        
        What This Does (Simple English):
        --------------------------------
        1. Takes your input sentence
        2. Splits it into words
        3. Converts each word to its assigned number
        4. Unknown words are marked with a special token
        
        Example:
        --------
        Input: "machine learning is"
        Output: [45, 12, 8]
        
        Parameters:
        -----------
        text : str
            Input text
        
        Returns:
        --------
        list
            List of token IDs
        """
        # Preprocess the text
        text = self.preprocess_text(text)
        
        # Convert text to sequence of tokens
        token_list = self.tokenizer.texts_to_sequences([text])[0]
        
        return token_list
    
    
    def prepare_sequence(self, text):
        """
        Prepare input sequence for model prediction.
        
        What This Does (Simple English):
        --------------------------------
        1. Converts text to numbers
        2. Takes only the last N words (where N = sequence_length - 1)
        3. Adds padding (zeros) if needed
        4. Makes the sequence the right size for the model
        
        Why Padding?
        - The model expects input of fixed length
        - If input is shorter, we add zeros at the beginning
        
        Parameters:
        -----------
        text : str
            Input text
        
        Returns:
        --------
        numpy.ndarray
            Padded sequence ready for prediction
        """
        # Convert text to tokens
        token_list = self.encode_text(text)
        
        # Handle empty input
        if len(token_list) == 0:
            return None
        
        # Take only the last (sequence_length - 1) tokens
        # -1 because we need space for the predicted word
        if len(token_list) >= self.sequence_length - 1:
            token_list = token_list[-(self.sequence_length - 1):]
        
        # Pad the sequence to the required length
        token_list = pad_sequences(
            [token_list], 
            maxlen=self.sequence_length - 1,
            padding='pre'  # Add zeros at the beginning
        )
        
        return token_list
    
    
    def predict_next_word(self, text, top_n=5):
        """
        Predict the next word(s) for the given input text.
        
        IMPROVED: Filters common stop words and boosts contextually relevant predictions.
        
        Parameters:
        -----------
        text : str
            Input text sequence
        top_n : int
            Number of top predictions to return (default: 5)
        
        Returns:
        --------
        list of tuples
            List of (word, probability) pairs
        """
        # Prepare the input sequence
        sequence = self.prepare_sequence(text)
        
        # Handle empty input
        if sequence is None or len(text.strip()) == 0:
            return []
        
        # Check if input contains unknown words
        token_list = self.encode_text(text)
        words_in_text = text.lower().split()
        
        # Count how many words were recognized
        recognized_words = len(token_list)
        total_words = len(words_in_text)
        
        # If no words were recognized, return empty with warning flag
        if recognized_words == 0:
            return [("UNKNOWN_INPUT", 0.0)]
        
        # Get model predictions
        predictions = self.model.predict(sequence, verbose=0)[0]
        
        # IMPROVED: Define common stop words to deprioritize
        # These words are too common and rarely informative
        stop_words = {'and', 'to', 'the', 'of', 'for', 'in', 'a', 'is', 'that', 'on'}
        
        # Get top predictions (fetch more than needed since we'll filter)
        top_indices = np.argsort(predictions)[-(top_n * 3):][::-1]
        
        # Separate stop words and content words
        content_words = []
        stop_word_predictions = []
        
        for idx in top_indices:
            if idx in self.index_word:
                word = self.index_word[idx]
                probability = predictions[idx]
                
                if word in stop_words:
                    stop_word_predictions.append((word, probability))
                else:
                    content_words.append((word, probability))
        
        # Prioritize content words, but include stop words if needed
        results = content_words[:top_n]
        
        # If we don't have enough content words, add top stop words
        if len(results) < top_n:
            needed = top_n - len(results)
            results.extend(stop_word_predictions[:needed])
        
        return results[:top_n]
    
    
    def check_vocabulary_coverage(self, text):
        """
        Check how many words in the input are in the model's vocabulary.
        
        Returns:
        --------
        dict
            Dictionary with coverage statistics
        """
        words = text.lower().split()
        known_words = []
        unknown_words = []
        
        for word in words:
            if word in self.word_index:
                known_words.append(word)
            else:
                unknown_words.append(word)
        
        return {
            'total_words': len(words),
            'known_words': len(known_words),
            'unknown_words': len(unknown_words),
            'coverage_pct': (len(known_words) / len(words) * 100) if len(words) > 0 else 0,
            'unknown_word_list': unknown_words
        }
    
    
    def predict_next_word_simple(self, text):
        """
        Predict just the single most likely next word.
        
        Parameters:
        -----------
        text : str
            Input text
        
        Returns:
        --------
        str
            The most likely next word
        """
        predictions = self.predict_next_word(text, top_n=1)
        
        if predictions:
            return predictions[0][0]  # Return just the word
        else:
            return None
    
    
    def generate_sentence(self, seed_text, num_words=10, temperature=1.0):
        """
        Generate a complete sentence by predicting one word at a time.
        
        What This Does (Simple English):
        --------------------------------
        1. Starts with your seed text
        2. Predicts the next word
        3. Adds that word to the sentence
        4. Repeats until desired length
        5. Tries to avoid repetition
        
        Temperature Parameter:
        - 1.0 = Normal predictions (default)
        - <1.0 = More conservative, safer predictions
        - >1.0 = More creative, random predictions
        
        Parameters:
        -----------
        seed_text : str
            Starting text
        num_words : int
            Number of words to generate
        temperature : float
            Randomness in prediction (default: 1.0)
        
        Returns:
        --------
        str
            Generated sentence
        """
        # Start with the seed text
        generated_text = seed_text
        current_text = seed_text
        
        # Keep track of recent words to avoid repetition
        recent_words = []
        max_recent = 3  # Remember last 3 words
        
        print(f"\nGenerating {num_words} words from: '{seed_text}'")
        print("-" * 70)
        
        # Generate words one by one
        for i in range(num_words):
            # Prepare sequence
            sequence = self.prepare_sequence(current_text)
            
            if sequence is None:
                break
            
            # Get predictions
            predictions = self.model.predict(sequence, verbose=0)[0]
            
            # Apply temperature (adjust randomness)
            predictions = np.log(predictions + 1e-7) / temperature
            predictions = np.exp(predictions)
            predictions = predictions / np.sum(predictions)
            
            # Get top 10 predictions to choose from
            top_indices = np.argsort(predictions)[-10:][::-1]
            
            # Try to pick a word that wasn't recently used
            predicted_word = None
            for idx in top_indices:
                if idx in self.index_word:
                    word = self.index_word[idx]
                    # Skip if word was used very recently
                    if word not in recent_words:
                        predicted_word = word
                        break
            
            # If all top words were recent, just take the best one
            if predicted_word is None and top_indices[0] in self.index_word:
                predicted_word = self.index_word[top_indices[0]]
            
            # If we couldn't predict anything, stop
            if predicted_word is None:
                break
            
            # Add to generated text
            generated_text += " " + predicted_word
            current_text += " " + predicted_word
            
            # Update recent words list
            recent_words.append(predicted_word)
            if len(recent_words) > max_recent:
                recent_words.pop(0)
            
            # Print progress
            print(f"Step {i+1}: + '{predicted_word}'")
        
        print("-" * 70)
        
        return generated_text
    
    
    def interactive_prediction(self, text):
        """
        Interactive prediction with detailed output.
        
        Shows:
        - Input text
        - Top 5 predictions with confidence scores
        - Formatted output
        
        Parameters:
        -----------
        text : str
            Input text
        """
        print("\n" + "="*70)
        print(" NEXT WORD PREDICTION ".center(70, "="))
        print("="*70 + "\n")
        
        print(f"Input Text: \"{text}\"")
        print("-" * 70)
        
        # Get predictions
        predictions = self.predict_next_word(text, top_n=5)
        
        if not predictions:
            print("\n[!] Cannot make prediction.")
            print("    - Input may be empty")
            print("    - Or all words are unknown\n")
            return
        
        print("\nTop 5 Predictions:")
        print("-" * 70)
        
        for i, (word, prob) in enumerate(predictions, 1):
            # Create a visual probability bar
            bar_length = 30
            filled = int(bar_length * prob)
            bar = "#" * filled + "-" * (bar_length - filled)
            
            print(f"{i}. {word:<15} [{bar}] {prob*100:>6.2f}%")
        
        print("\n" + "="*70 + "\n")
        
        return predictions


def test_predictor():
    """
    Test the predictor with various example sentences.
    
    This function demonstrates how the predictor works with different inputs.
    """
    print("\n" + "="*70)
    print(" TESTING NEXT WORD PREDICTOR ".center(70, "="))
    print("="*70 + "\n")
    
    # Initialize predictor
    try:
        predictor = NextWordPredictor()
    except Exception as e:
        print(f"Error initializing predictor: {str(e)}")
        return
    
    # Test cases - various input phrases
    test_cases = [
        "machine learning",
        "artificial intelligence",
        "neural networks",
        "data science",
        "deep learning",
        "training data",
        "model accuracy",
        "python is",
        "algorithms can",
        "feature engineering"
    ]
    
    print("Testing with sample phrases from the training corpus...")
    print("="*70 + "\n")
    
    # Test each case
    for i, test_text in enumerate(test_cases, 1):
        print(f"\nTest Case {i}/{len(test_cases)}")
        predictor.interactive_prediction(test_text)
        
        # Small delay between tests for readability
        import time
        time.sleep(0.5)
    
    # Test sentence generation
    print("\n" + "="*70)
    print(" TESTING SENTENCE GENERATION ".center(70, "="))
    print("="*70 + "\n")
    
    generation_tests = [
        ("machine learning", 8),
        ("neural networks", 10),
        ("data science", 7)
    ]
    
    for seed_text, num_words in generation_tests:
        print(f"\nSeed: '{seed_text}' | Generating {num_words} words")
        print("="*70)
        
        generated = predictor.generate_sentence(seed_text, num_words=num_words)
        
        print(f"\n[RESULT] {generated}\n")
        print("="*70)
    
    print("\n" + "="*70)
    print(" ALL TESTS COMPLETE! ".center(70, "="))
    print("="*70 + "\n")


def main():
    """
    Main function for command-line usage.
    """
    print("\n" + "="*70)
    print(" NEXT WORD PREDICTION - INTERACTIVE MODE ".center(70, "="))
    print("="*70 + "\n")
    
    # Initialize predictor
    try:
        predictor = NextWordPredictor()
    except Exception as e:
        print(f"\nError: {str(e)}")
        print("Please make sure you have trained the model first!")
        return
    
    print("\nWelcome to Next Word Prediction!")
    print("Type a phrase and get word predictions.")
    print("Commands:")
    print("  - Type 'quit' or 'exit' to stop")
    print("  - Type 'generate:your text' to generate a sentence")
    print("  - Type 'test' to run all test cases")
    print()
    
    # Interactive loop
    while True:
        try:
            # Get user input
            user_input = input("Enter text: ").strip()
            
            # Check for exit
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("\nGoodbye!")
                break
            
            # Check for test command
            if user_input.lower() == 'test':
                test_predictor()
                continue
            
            # Check for generate command
            if user_input.lower().startswith('generate:'):
                seed_text = user_input[9:].strip()
                if seed_text:
                    generated = predictor.generate_sentence(seed_text, num_words=10)
                    print(f"\n[GENERATED] {generated}\n")
                else:
                    print("\n[!] Please provide seed text after 'generate:'\n")
                continue
            
            # Skip empty input
            if not user_input:
                continue
            
            # Make prediction
            predictor.interactive_prediction(user_input)
        
        except KeyboardInterrupt:
            print("\n\nInterrupted. Goodbye!")
            break
        except Exception as e:
            print(f"\nError: {str(e)}\n")


if __name__ == "__main__":
    # Run tests automatically
    test_predictor()
    
    # Then start interactive mode
    print("\n\nStarting interactive mode...")
    print("Press Ctrl+C to exit at any time.\n")
    
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nGoodbye!")
