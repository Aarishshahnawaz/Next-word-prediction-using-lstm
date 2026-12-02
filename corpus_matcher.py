"""
Corpus-Based Next Word Prediction and Sentence Continuation
============================================================
This module provides EXACT matching from the actual corpus.txt file.

Author: Data Science Student
Purpose: Return actual words and sentences from the training corpus
"""

import re
from typing import List, Tuple, Optional


class CorpusMatcher:
    """
    Finds exact matches in the corpus and returns actual next words and continuations.
    """
    
    def __init__(self, corpus_path='data/corpus.txt'):
        """
        Initialize the corpus matcher.
        
        Parameters:
        -----------
        corpus_path : str
            Path to the corpus.txt file
        """
        self.corpus_path = corpus_path
        self.original_corpus = ""
        self.normalized_corpus = ""
        self.sentences = []
        
        self._load_corpus()
    
    def _load_corpus(self):
        """Load and prepare the corpus for matching."""
        try:
            with open(self.corpus_path, 'r', encoding='utf-8') as f:
                self.original_corpus = f.read()
            
            # Create normalized version for matching (lowercase, normalized whitespace)
            self.normalized_corpus = ' '.join(self.original_corpus.lower().split())
            
            # Split into sentences (preserve original text)
            # Split by . ! ? followed by space and capital letter
            sentence_pattern = r'(?<=[.!?])\s+(?=[A-Z])'
            self.sentences = re.split(sentence_pattern, self.original_corpus)
            
            # Also split by newlines for better sentence detection
            all_sentences = []
            for block in self.sentences:
                # Split by period followed by space
                sents = re.split(r'\.\s+', block)
                for sent in sents:
                    sent = sent.strip()
                    if sent and len(sent) > 10:  # Ignore very short fragments
                        # Add period back if it doesn't end with punctuation
                        if not sent[-1] in '.!?':
                            sent += '.'
                        all_sentences.append(sent)
            
            self.sentences = all_sentences
            
            print(f"[CorpusMatcher] Loaded corpus:")
            print(f"  - {len(self.original_corpus)} characters")
            print(f"  - {len(self.sentences)} sentences")
            
        except FileNotFoundError:
            raise FileNotFoundError(f"Corpus file not found: {self.corpus_path}")
        except Exception as e:
            raise Exception(f"Error loading corpus: {str(e)}")
    
    def _normalize_text(self, text: str) -> str:
        """Normalize text for matching (lowercase, whitespace)."""
        return ' '.join(text.lower().split())
    
    def find_exact_matches(self, input_text: str) -> List[dict]:
        """
        Find all exact matches of input_text in the corpus.
        
        Returns list of matches with:
        - matched_text: The exact matching text from corpus
        - next_word: The word immediately following the match
        - continuation: The remaining text until end of sentence
        - full_sentence: The complete sentence containing the match
        - position: Character position in corpus
        
        Parameters:
        -----------
        input_text : str
            The user's input text to match
        
        Returns:
        --------
        List[dict]
            List of matching results
        """
        if not input_text or not input_text.strip():
            return []
        
        # Normalize input for matching
        normalized_input = self._normalize_text(input_text)
        
        # Ensure input ends with word boundary for matching
        # We want "Natural language processing" not to match middle of "preprocessing"
        search_pattern = normalized_input
        
        matches = []
        
        # Search in original corpus to preserve formatting
        # Convert to lowercase for case-insensitive matching
        corpus_lower = self.original_corpus.lower()
        
        search_pos = 0
        while True:
            pos = corpus_lower.find(normalized_input.lower(), search_pos)
            if pos == -1:
                break
            
            # Verify this is a word boundary match (not middle of a word)
            # Check character before match
            if pos > 0:
                char_before = corpus_lower[pos - 1]
                if char_before.isalnum():  # Previous char is part of a word
                    search_pos = pos + 1
                    continue
            
            # Found a valid match - extract next word and continuation
            end_pos = pos + len(normalized_input)
            
            # Get remaining text after the match from ORIGINAL corpus
            remaining_text = self.original_corpus[end_pos:]
            
            # Extract next word (first word after any whitespace)
            next_word_match = re.match(r'^\s*([A-Za-z]+)', remaining_text)
            next_word = next_word_match.group(1) if next_word_match else None
            
            # Find the sentence boundary (next period, exclamation, or question mark)
            sentence_end_match = re.search(r'[.!?]', remaining_text)
            if sentence_end_match:
                continuation_text = remaining_text[:sentence_end_match.start()].strip()
            else:
                # No sentence end found, take remaining text
                continuation_text = remaining_text[:200].strip()  # Limit to 200 chars
            
            # Find the full sentence containing this match
            # Look backward to find sentence start
            before_text = corpus_lower[:pos]
            sentence_start_matches = list(re.finditer(r'[.!?]\s+', before_text))
            if sentence_start_matches:
                sentence_start_pos = sentence_start_matches[-1].end()
            else:
                # Look for paragraph start (double newline or start of file)
                para_matches = list(re.finditer(r'\n\n', before_text))
                if para_matches:
                    sentence_start_pos = para_matches[-1].end()
                else:
                    sentence_start_pos = 0
            
            # Look forward to find sentence end
            sentence_end_match = re.search(r'[.!?]', remaining_text)
            if sentence_end_match:
                sentence_end_pos = end_pos + sentence_end_match.end()
            else:
                sentence_end_pos = min(end_pos + 200, len(self.original_corpus))
            
            full_sentence = self.original_corpus[sentence_start_pos:sentence_end_pos].strip()
            
            matches.append({
                'matched_text': input_text,  # Use original input, not normalized
                'next_word': next_word,
                'continuation': continuation_text,
                'full_sentence': full_sentence,
                'position': pos,
                'has_continuation': bool(next_word or continuation_text)
            })
            
            search_pos = pos + 1  # Move to next position for more matches
        
        return matches
    
    def _find_original_position(self, normalized_pos: int) -> int:
        """
        Find approximate position in original corpus from normalized position.
        This is a rough approximation since normalization removes whitespace.
        """
        # Simple approximation: same position
        # For more accuracy, could build a mapping during normalization
        return min(normalized_pos, len(self.original_corpus) - 1)
    
    def predict_next_word(self, input_text: str, top_n: int = 5) -> List[Tuple[str, float]]:
        """
        Predict next word(s) based on exact corpus matches.
        
        Returns list of (word, confidence) tuples.
        Confidence is 1.0 for exact matches, 0.0 for no match.
        
        Parameters:
        -----------
        input_text : str
            User's input text
        top_n : int
            Maximum number of predictions to return (default: 5)
        
        Returns:
        --------
        List[Tuple[str, float]]
            List of (next_word, confidence) pairs
        """
        matches = self.find_exact_matches(input_text)
        
        if not matches:
            return []
        
        # Extract unique next words
        next_words = {}
        for match in matches:
            if match['next_word']:
                word = match['next_word']
                # Count occurrences for ranking
                next_words[word] = next_words.get(word, 0) + 1
        
        # Convert to list of tuples with confidence
        # Confidence = number of times this word appears / total matches
        total_matches = len(matches)
        results = [
            (word, count / total_matches)
            for word, count in sorted(next_words.items(), key=lambda x: x[1], reverse=True)
        ]
        
        # Return top_n results
        return results[:top_n]
    
    def generate_continuation(self, input_text: str, max_results: int = 3, max_words: int = None) -> List[str]:
        """
        Generate sentence continuations based on exact corpus matches.
        
        Returns list of possible continuations from the actual corpus.
        
        Parameters:
        -----------
        input_text : str
            User's input text
        max_results : int
            Maximum number of continuations to return (default: 3)
        max_words : int
            Maximum words in each continuation (optional, for compatibility)
            Note: Returns full continuations from corpus regardless of this parameter
        
        Returns:
        --------
        List[str]
            List of continuation strings from corpus
        """
        matches = self.find_exact_matches(input_text)
        
        if not matches:
            return []
        
        # Remove duplicates and limit results
        unique_continuations = []
        seen_continuations = set()
        
        for match in matches:
            if match['continuation'] and match['continuation'] not in seen_continuations:
                continuation_text = match['continuation']
                
                # Optionally truncate by max_words if specified
                if max_words:
                    words = continuation_text.split()
                    if len(words) > max_words:
                        continuation_text = ' '.join(words[:max_words]) + '...'
                
                unique_continuations.append(continuation_text)
                seen_continuations.add(match['continuation'])
                
                if len(unique_continuations) >= max_results:
                    break
        
        return unique_continuations
    
    def find_similar_phrases(self, input_text: str, max_results: int = 5) -> List[str]:
        """
        Find similar phrases in corpus when no exact match exists.
        
        Uses partial matching on the last few words of input.
        
        Parameters:
        -----------
        input_text : str
            User's input text
        max_results : int
            Maximum number of similar phrases to return
        
        Returns:
        --------
        List[str]
            List of similar sentences from corpus
        """
        # Try matching last 3 words, then last 2 words, then last 1 word
        words = input_text.lower().split()
        
        for n in range(min(3, len(words)), 0, -1):
            partial_input = ' '.join(words[-n:])
            
            # Find sentences containing this partial input
            similar = []
            for sentence in self.sentences:
                if partial_input in sentence.lower():
                    similar.append(sentence.strip())
                    if len(similar) >= max_results:
                        break
            
            if similar:
                return similar
        
        return []


# Testing code
if __name__ == "__main__":
    print("\n" + "="*70)
    print(" CORPUS MATCHER TEST ".center(70, "="))
    print("="*70 + "\n")
    
    matcher = CorpusMatcher()
    
    # Test 1: Exact match
    test_input = "Natural language processing"
    print(f"Test Input: '{test_input}'")
    print("-" * 70)
    
    matches = matcher.find_exact_matches(test_input)
    print(f"Found {len(matches)} match(es):\n")
    for i, match in enumerate(matches, 1):
        print(f"Match {i}:")
        print(f"  Next word: {match['next_word']}")
        print(f"  Continuation: {match['continuation']}")
        print(f"  Full sentence: {match['full_sentence'][:100]}...")
        print()
    
    # Test 2: Next word prediction
    print("\n" + "="*70)
    print(" NEXT WORD PREDICTION TEST ".center(70, "="))
    print("="*70 + "\n")
    
    next_words = matcher.predict_next_word(test_input)
    print(f"Predicted next words for '{test_input}':")
    for word, confidence in next_words:
        print(f"  - {word} (confidence: {confidence:.2f})")
    
    # Test 3: Generate continuation
    print("\n" + "="*70)
    print(" SENTENCE CONTINUATION TEST ".center(70, "="))
    print("="*70 + "\n")
    
    continuations = matcher.generate_continuation(test_input)
    print(f"Generated continuations for '{test_input}':")
    for i, cont in enumerate(continuations, 1):
        print(f"\n{i}. {cont['continuation']}")
