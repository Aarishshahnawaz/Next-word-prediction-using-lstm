"""
Next Word Prediction - Streamlit Web Application
================================================
Clean, professional interface for corpus-based next word prediction.

Author: Data Science Student
Purpose: Educational ML project demonstration
"""

# Suppress TensorFlow warnings
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import streamlit as st
import json
import pickle
from predict import NextWordPredictor
from corpus_matcher import CorpusMatcher


# ==================== PAGE CONFIGURATION ====================
st.set_page_config(
    page_title="Next Word Prediction | LSTM",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================== CUSTOM CSS STYLING ====================
def load_custom_css():
    """Apply clean, professional styling with proper contrast."""
    st.markdown("""
        <style>
        /* Import clean font */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
        
        /* Base styles with proper font */
        * {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
        }
        
        /* Main app background - light neutral */
        .stApp {
            background: #F7F7F2 !important;
        }
        
        /* Content container */
        .main .block-container {
            padding: 2rem 2rem !important;
            max-width: 900px !important;
            margin: 0 auto !important;
        }
        
        /* Sidebar - dark navy with white text */
        [data-testid="stSidebar"] {
            background: #20324A !important;
        }
        
        [data-testid="stSidebar"] * {
            color: #FFFFFF !important;
        }
        
        [data-testid="stSidebar"] .css-17lntkn {
            color: #FFFFFF !important;
        }
        
        /* Sidebar radio buttons */
        [data-testid="stSidebar"] label {
            color: #FFFFFF !important;
        }
        
        /* Headers - dark text on light background */
        h1 {
            color: #20324A !important;
            font-weight: 700 !important;
            font-size: 2.5rem !important;
            line-height: 1.2 !important;
            margin-bottom: 1rem !important;
        }
        
        h2 {
            color: #20324A !important;
            font-weight: 600 !important;
            font-size: 1.8rem !important;
            margin-top: 2rem !important;
            margin-bottom: 1rem !important;
        }
        
        h3 {
            color: #20324A !important;
            font-weight: 600 !important;
            font-size: 1.3rem !important;
        }
        
        /* Body text - dark on light */
        p {
            color: #263238 !important;
            line-height: 1.6 !important;
        }
        
        /* Specific text elements */
        .stMarkdown {
            color: #263238 !important;
        }
        
        /* Labels - readable dark text */
        label {
            color: #263238 !important;
            font-weight: 600 !important;
        }
        
        /* Buttons - accessible colors */
        .stButton > button {
            background: #4D8B86 !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 8px !important;
            padding: 0.65rem 1.5rem !important;
            font-weight: 600 !important;
            font-size: 14px !important;
            transition: all 0.2s ease !important;
        }
        
        .stButton > button:hover {
            background: #3a6b67 !important;
        }
        
        .stButton > button:active {
            background: #2d534f !important;
        }
        
        /* Text inputs - white background, dark text */
        .stTextArea textarea,
        .stTextInput input {
            border: 2px solid #E1E5E8 !important;
            border-radius: 8px !important;
            font-size: 15px !important;
            color: #263238 !important;
            background-color: #FFFFFF !important;
            padding: 0.75rem !important;
        }
        
        .stTextArea textarea::placeholder,
        .stTextInput input::placeholder {
            color: #5F6B73 !important;
        }
        
        .stTextArea textarea:focus,
        .stTextInput input:focus {
            border-color: #4D8B86 !important;
            box-shadow: 0 0 0 3px rgba(77, 139, 134, 0.1) !important;
            outline: none !important;
        }
        
        /* Success messages - green with dark text */
        .stSuccess {
            background-color: #D1FAE5 !important;
            color: #065F46 !important;
            border-left: 4px solid #10B981 !important;
        }
        
        /* Warning messages - yellow with dark text */
        .stWarning {
            background-color: #FEF3C7 !important;
            color: #92400E !important;
            border-left: 4px solid #F59E0B !important;
        }
        
        /* Info messages - blue with dark text */
        .stInfo {
            background-color: #DBEAFE !important;
            color: #1E3A8A !important;
            border-left: 4px solid #3B82F6 !important;
        }
        
        /* Error messages - red with dark text */
        .stError {
            background-color: #FEE2E2 !important;
            color: #991B1B !important;
            border-left: 4px solid #EF4444 !important;
        }
        
        /* Expander - proper contrast */
        .streamlit-expanderHeader {
            background-color: #FFFFFF !important;
            color: #263238 !important;
            border: 1px solid #E1E5E8 !important;
        }
        
        .streamlit-expanderContent {
            background-color: #FFFFFF !important;
            border: 1px solid #E1E5E8 !important;
        }
        
        /* Cards for results */
        .custom-card {
            background: #FFFFFF !important;
            border-radius: 12px !important;
            padding: 1.5rem !important;
            box-shadow: 0 1px 3px rgba(0,0,0,0.05) !important;
            border: 1px solid #E1E5E8 !important;
            margin: 1rem 0 !important;
        }
        
        .result-card {
            background: #FFFFFF !important;
            border: 2px solid #E1E5E8 !important;
            border-radius: 12px !important;
            padding: 1.5rem !important;
            margin: 1rem 0 !important;
        }
        
        .result-word {
            color: #20324A !important;
            font-size: 24px !important;
            font-weight: 700 !important;
            margin: 0.5rem 0 !important;
        }
        
        /* Hide Streamlit branding */
        #MainMenu {
            visibility: hidden !important;
        }
        
        footer {
            visibility: hidden !important;
        }
        
        header {
            visibility: hidden !important;
        }
        
        /* Spinner - themed color and no background flash */
        .stSpinner > div {
            border-top-color: #4D8B86 !important;
        }
        
        /* Loading spinner container - prevent white flash */
        div[data-testid="stSpinner"] {
            background-color: transparent !important;
        }
        
        /* Prevent white background during loading */
        .stApp > div:first-child {
            background-color: #F7F7F2 !important;
        }
        
        /* Status container during loading */
        .stStatus {
            background-color: transparent !important;
        }
        
        .stStatus > div {
            background-color: #FFFFFF !important;
            border: 1px solid #E1E5E8 !important;
            color: #263238 !important;
        }
        
        /* Tabs - proper contrast */
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px !important;
        }
        
        .stTabs [data-baseweb="tab"] {
            background-color: #FFFFFF !important;
            color: #263238 !important;
            border: 1px solid #E1E5E8 !important;
        }
        
        .stTabs [aria-selected="true"] {
            background-color: #4D8B86 !important;
            color: #FFFFFF !important;
        }
        
        /* LSTM Lab specific styling */
        .lstm-info-box {
            background-color: #FEF3C7 !important;
            border-left: 4px solid #D9A441 !important;
            padding: 1.5rem !important;
            border-radius: 8px !important;
            margin: 1rem 0 !important;
        }
        
        .lstm-info-box p {
            color: #263238 !important;
            line-height: 1.6 !important;
            margin: 0.5rem 0 !important;
        }
        
        .lstm-info-box strong {
            color: #92400E !important;
        }
        
        /* LSTM prediction results */
        .lstm-prediction-item {
            background-color: #FFFFFF !important;
            border: 1px solid #E1E5E8 !important;
            padding: 1rem !important;
            border-radius: 8px !important;
            margin: 0.5rem 0 !important;
        }
        
        /* Model Info page */
        .model-info-section {
            background-color: #FFFFFF !important;
            padding: 1.5rem !important;
            border-radius: 12px !important;
            border: 1px solid #E1E5E8 !important;
            margin: 1rem 0 !important;
        }
        
        .model-info-section h2,
        .model-info-section h3 {
            color: #20324A !important;
        }
        
        .model-info-section p,
        .model-info-section li {
            color: #263238 !important;
        }
        
        /* Responsive design */
        @media (max-width: 768px) {
            .main .block-container {
                padding: 1.5rem 1rem !important;
            }
            
            h1 {
                font-size: 2rem !important;
            }
            
            h2 {
                font-size: 1.5rem !important;
            }
        }
        </style>
    """, unsafe_allow_html=True)


# ==================== CACHING FUNCTIONS ====================
@st.cache_resource(show_spinner=True)
def load_predictor():
    """Load the LSTM predictor."""
    try:
        predictor = NextWordPredictor()
        return predictor
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None


@st.cache_resource(show_spinner=True)
def load_corpus_matcher():
    """Load the corpus matcher."""
    try:
        matcher = CorpusMatcher()
        return matcher
    except Exception as e:
        st.error(f"Error loading corpus matcher: {str(e)}")
        return None


# ==================== SIDEBAR NAVIGATION ====================
def sidebar_navigation():
    """Create sidebar navigation."""
    with st.sidebar:
        st.markdown("## Navigation")
        page = st.radio(
            "Choose a page:",
            ["🏠 Home", "🧪 LSTM Model Lab", "📊 Model Info"],
            label_visibility="collapsed"
        )
        
        st.markdown("---")
        
        st.markdown("""
        ### About
        An educational ML project demonstrating next-word prediction 
        using corpus-based matching and LSTM neural networks.
        
        **Dataset:** 3,485 words  
        **Domain:** AI/ML/Data Science
        """)
    
    return page


# ==================== HOME PAGE ====================
def show_home_page(corpus_matcher):
    """Main page - corpus-based predictions only."""
    
    st.markdown("""
    <div style='text-align: center; padding: 1.5rem 0 2rem 0;'>
        <h1>Next Word Prediction</h1>
        <p style='font-size: 1.1rem; color: #5F6B73;'>
            Accurate predictions from your training corpus
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class='custom-card'>
        <h3 style='margin-top: 0; color: #263238 !important; font-size: 1.1rem;'>Enter Your Text</h3>
    </div>
    """, unsafe_allow_html=True)
    
    if 'input_text' not in st.session_state:
        st.session_state.input_text = ""
    
    input_text = st.text_area(
        "Type your text here:",
        value=st.session_state.input_text,
        height=100,
        placeholder="Example: Natural language processing",
        label_visibility="collapsed"
    )
    
    st.session_state.input_text = input_text
    
    col1, col2, col3, col4 = st.columns([2, 2, 1, 1])
    
    with col1:
        predict_button = st.button("🔮 Predict Next Word", use_container_width=True)
    
    with col2:
        generate_button = st.button("✨ Generate Continuation", use_container_width=True)
    
    with col3:
        if st.button("🗑️ Clear", use_container_width=True):
            st.session_state.input_text = ""
            st.rerun()
    
    with st.expander("💡 Try these examples"):
        st.markdown("""
        - `Natural language processing`
        - `Machine learning`
        - `Text preprocessing`
        - `Neural networks`
        """)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    # ==================== PREDICTION LOGIC ====================
    if predict_button:
        if not input_text.strip():
            st.warning("⚠️ Please enter some text first!")
        else:
            with st.spinner("🔍 Searching corpus..."):
                corpus_matches = corpus_matcher.find_exact_matches(input_text)
                corpus_predictions = corpus_matcher.predict_next_word(input_text, top_n=3)
            
            if corpus_matches:
                st.success(f"✅ Found {len(corpus_matches)} exact match(es) in corpus")
                
                if corpus_predictions:
                    st.markdown("### Next Word Predictions")
                    
                    pred_cols = st.columns(min(3, len(corpus_predictions)))
                    
                    for i, (word, confidence) in enumerate(corpus_predictions):
                        if word:
                            with pred_cols[i]:
                                st.markdown(f"""
                                <div class="result-card">
                                    <div style="color: #5F6B73; font-size: 12px; font-weight: 600;">
                                        PREDICTION {i+1}
                                    </div>
                                    <div class="result-word">{word}</div>
                                    <div style="color: #5F6B73; font-size: 14px;">
                                        {confidence*100:.0f}% occurrence
                                    </div>
                                </div>
                                """, unsafe_allow_html=True)
                
                st.markdown("### Matching Contexts")
                
                for idx, match in enumerate(corpus_matches[:3], 1):
                    with st.expander(f"Context {idx}: {'→ ' + match['next_word'] if match['next_word'] else '(end of sentence)'}", expanded=(idx==1)):
                        st.markdown(f"""
                        <div style='background: #F7F7F2; padding: 1rem; border-radius: 8px; border-left: 4px solid #4D8B86;'>
                            <p style='margin: 0; line-height: 1.6;'>
                                <strong>Full sentence:</strong><br>
                                {match['full_sentence']}
                            </p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        if match['continuation']:
                            st.markdown(f"**Continuation:** {match['continuation']}")
                
                if len(corpus_matches) > 3:
                    st.info(f"💡 {len(corpus_matches) - 3} more match(es) found. Showing top 3.")
                    
            else:
                st.warning("⚠️ **No Exact Match Found**")
                st.markdown("""
                Your phrase does not appear in the training corpus.
                
                **Suggestions:**
                - Try a shorter phrase (2-3 words)
                - Use AI/ML related terms
                - Check the examples above
                """)
                
                similar = corpus_matcher.find_similar_phrases(input_text, max_results=3)
                if similar:
                    st.markdown("**Similar phrases in corpus:**")
                    for phrase in similar:
                        st.markdown(f"• *{phrase}*")
    
    # ==================== SENTENCE CONTINUATION ====================
    if generate_button:
        if not input_text.strip():
            st.warning("⚠️ Please enter some seed text first!")
        else:
            with st.spinner("🔍 Searching corpus..."):
                continuations = corpus_matcher.generate_continuation(input_text, max_results=3, max_words=15)
            
            if continuations:
                st.success(f"✅ Found {len(continuations)} continuation(s)")
                
                st.markdown("### Sentence Continuations")
                
                for idx, continuation in enumerate(continuations, 1):
                    full_text = input_text + " " + continuation
                    
                    st.markdown(f"""
                    <div class='custom-card' style='border: 2px solid #4D8B86;'>
                        <div style="color: #5F6B73; font-size: 12px; font-weight: 600; margin-bottom: 0.5rem;">
                            CONTINUATION {idx}
                        </div>
                        <p style='font-size: 16px; margin: 0; line-height: 1.6;'>
                            {full_text}
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    if st.button(f"Use Continuation {idx}", key=f"use_cont_{idx}"):
                        st.session_state.input_text = full_text
                        st.rerun()
            else:
                st.warning("⚠️ **No Continuation Found**")


# ==================== LSTM MODEL LAB ====================
def show_lstm_lab(predictor):
    """LSTM Model Lab - experimental LSTM predictions."""
    
    st.markdown("""
    <div style='text-align: center; padding: 1.5rem 0 2rem 0;'>
        <h1 style='color: #20324A;'>🧪 LSTM Model Lab</h1>
        <p style='font-size: 1.1rem; color: #5F6B73;'>
            Educational demonstration of LSTM neural network predictions
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Info box with better styling
    st.markdown("""
    <div style='background-color: #FEF3C7; border-left: 4px solid #D9A441; padding: 1.5rem; border-radius: 8px; margin: 1.5rem 0;'>
        <p style='color: #263238; line-height: 1.6; margin: 0;'>
            <strong style='color: #92400E;'>Important:</strong> The model was trained on only <strong>3,485 words</strong>, 
            which is very small for LSTM training. As a result, predictions tend to be generic and based on word 
            frequency rather than deep context understanding.
        </p>
        <p style='color: #263238; line-height: 1.6; margin: 0.75rem 0 0 0; font-style: italic;'>
            This is included as an educational feature to understand how LSTM models work and their limitations with small datasets.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Input section with better styling
    st.markdown("""
    <div class='custom-card'>
        <h3 style='margin-top: 0; color: #263238 !important; font-size: 1.1rem;'>Enter Text for LSTM Prediction</h3>
    </div>
    """, unsafe_allow_html=True)
    
    input_text = st.text_input("Enter text:", label_visibility="collapsed", placeholder="Example: Machine learning is")
    
    if st.button("🔮 Get LSTM Predictions", use_container_width=True):
        if not input_text.strip():
            st.warning("⚠️ Please enter some text!")
        else:
            with st.spinner("🔄 Processing with LSTM model..."):
                coverage = predictor.check_vocabulary_coverage(input_text)
            
            if coverage['known_words'] == 0:
                st.error("❌ No words recognized by the model.")
            else:
                # Vocabulary coverage
                st.markdown(f"""
                <div style='background-color: #DBEAFE; border-left: 4px solid #3B82F6; padding: 1rem; border-radius: 8px; margin: 1rem 0;'>
                    <p style='color: #1E3A8A; margin: 0;'>
                        <strong>Vocabulary Coverage:</strong> {coverage['coverage_pct']:.0f}% 
                        ({coverage['known_words']}/{coverage['total_words']} words recognized)
                    </p>
                </div>
                """, unsafe_allow_html=True)
                
                predictions = predictor.predict_next_word(input_text, top_n=5)
                
                if predictions and predictions[0][0] != "UNKNOWN_INPUT":
                    st.markdown("### LSTM Predictions")
                    
                    # Display predictions in clean cards
                    for i, (word, prob) in enumerate(predictions, 1):
                        st.markdown(f"""
                        <div style='background-color: #FFFFFF; border: 1px solid #E1E5E8; padding: 1rem; 
                                    border-radius: 8px; margin: 0.5rem 0; display: flex; justify-content: space-between; align-items: center;'>
                            <div>
                                <span style='color: #5F6B73; font-size: 0.9rem;'>{i}.</span>
                                <span style='color: #20324A; font-weight: 700; font-size: 1.1rem; margin-left: 0.5rem;'>{word}</span>
                            </div>
                            <div style='color: #4D8B86; font-weight: 600;'>{prob*100:.2f}%</div>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    # Educational note with better styling
                    st.markdown("""
                    <div style='background-color: #FEF3C7; border-left: 4px solid #D9A441; padding: 1.5rem; 
                                border-radius: 8px; margin: 1.5rem 0;'>
                        <p style='color: #263238; margin: 0 0 1rem 0;'>
                            <strong style='color: #92400E;'>Why are these predictions generic?</strong>
                        </p>
                        <p style='color: #263238; line-height: 1.6; margin: 0.5rem 0;'>
                            With only 3,485 training words, the LSTM hasn't learned deep contextual 
                            patterns. It tends to predict frequent words like "data", "models", "learning".
                        </p>
                        <p style='color: #263238; margin: 1rem 0 0 0;'>
                            <strong style='color: #92400E;'>To improve:</strong>
                        </p>
                        <ul style='color: #263238; margin: 0.5rem 0 0 1.5rem; line-height: 1.8;'>
                            <li>Train on 10,000+ words</li>
                            <li>Use pre-trained embeddings</li>
                            <li>Increase model capacity</li>
                        </ul>
                    </div>
                    """, unsafe_allow_html=True)


# ==================== MODEL INFO PAGE ====================
def show_model_info():
    """Display model information."""
    st.markdown("""
    <div style='text-align: center; padding: 1.5rem 0 2rem 0;'>
        <h1 style='color: #20324A;'>📊 Model Information</h1>
        <p style='font-size: 1.1rem; color: #5F6B73;'>
            Technical details about the LSTM model and dataset
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Dataset section
    st.markdown("""
    <div style='background-color: #FFFFFF; padding: 1.5rem; border-radius: 12px; border: 1px solid #E1E5E8; margin: 1rem 0;'>
        <h2 style='color: #20324A; margin-top: 0;'>Dataset</h2>
        <ul style='color: #263238; line-height: 1.8;'>
            <li><strong>Total Words:</strong> 3,485</li>
            <li><strong>Domain:</strong> AI/ML/Data Science</li>
            <li><strong>Vocabulary:</strong> ~1,438 unique words</li>
            <li><strong>Sentences:</strong> 345</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
    
    # Architecture section
    st.markdown("""
    <div style='background-color: #FFFFFF; padding: 1.5rem; border-radius: 12px; border: 1px solid #E1E5E8; margin: 1rem 0;'>
        <h2 style='color: #20324A; margin-top: 0;'>LSTM Architecture</h2>
        <ul style='color: #263238; line-height: 1.8;'>
            <li><strong>Embedding:</strong> 100 dimensions</li>
            <li><strong>LSTM Units:</strong> 150</li>
            <li><strong>Dropout:</strong> 20%</li>
            <li><strong>Sequence Length:</strong> 10 words</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
    
    # Performance section
    st.markdown("""
    <div style='background-color: #FFFFFF; padding: 1.5rem; border-radius: 12px; border: 1px solid #E1E5E8; margin: 1rem 0;'>
        <h2 style='color: #20324A; margin-top: 0;'>Performance</h2>
        <ul style='color: #263238; line-height: 1.8;'>
            <li><strong>Training Accuracy:</strong> ~15%</li>
            <li><strong>Validation Accuracy:</strong> ~4.5%</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
    
    # Explanation section
    st.markdown("""
    <div style='background-color: #FEF3C7; border-left: 4px solid #D9A441; padding: 1.5rem; border-radius: 8px; margin: 1rem 0;'>
        <h3 style='color: #92400E; margin-top: 0;'>Why Low Accuracy?</h3>
        <p style='color: #263238; line-height: 1.6;'>
            The dataset is very small (3,485 words total). Professional LSTM models 
            typically train on millions of words. This model is for educational purposes.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    # Corpus feature section
    st.markdown("""
    <div style='background-color: #D1FAE5; border-left: 4px solid #10B981; padding: 1.5rem; border-radius: 8px; margin: 1rem 0;'>
        <h3 style='color: #065F46; margin-top: 0;'>Corpus-Based Predictions</h3>
        <p style='color: #065F46; line-height: 1.6;'>
            The main feature uses exact corpus matching, which provides accurate, verifiable 
            predictions directly from the training data.
        </p>
    </div>
    """, unsafe_allow_html=True)


# ==================== MAIN APPLICATION ====================
def main():
    """Main application entry point."""
    load_custom_css()
    
    page = sidebar_navigation()
    
    if page == "🏠 Home":
        corpus_matcher = load_corpus_matcher()
        
        if corpus_matcher:
            show_home_page(corpus_matcher)
        else:
            st.error("Failed to load corpus matcher")
    
    elif page == "🧪 LSTM Model Lab":
        predictor = load_predictor()
        
        if predictor:
            show_lstm_lab(predictor)
        else:
            st.error("Failed to load LSTM model")
    
    elif page == "📊 Model Info":
        show_model_info()


if __name__ == "__main__":
    main()
