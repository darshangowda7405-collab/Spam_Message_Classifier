import re

# A basic suffix-stripping stemmer that is exactly reproducible in JavaScript.
# It handles simple English plurals, past tense, continuous tense, etc.
def stem_word(word):
    if len(word) <= 3:
        return word
    
    # Plurals
    if word.endswith('ies'):
        return word[:-3] + 'y'
    if word.endswith('sses'):
        return word[:-2]
    if word.endswith('ss'):
        return word
    if word.endswith('s') and not word.endswith('us') and not word.endswith('is') and not word.endswith('as'):
        return word[:-1]
    
    # Past/Continuous tense
    if word.endswith('ied'):
        return word[:-3] + 'y'
    if word.endswith('ed'):
        return word[:-2]
    if word.endswith('ing'):
        return word[:-3]
    
    # Suffixes
    if word.endswith('ly'):
        return word[:-2]
    if word.endswith('ment'):
        return word[:-4]
        
    return word

# A list of standard English stopwords to filter out noisy terms.
STOPWORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your", "yours", 
    "yourself", "yourselves", "he", "him", "his", "himself", "she", "her", "hers", 
    "herself", "it", "its", "itself", "they", "them", "their", "theirs", "themselves", 
    "what", "which", "who", "whom", "this", "that", "these", "those", "am", "is", "are", 
    "was", "were", "be", "been", "being", "have", "has", "had", "having", "do", "does", 
    "did", "doing", "a", "an", "the", "and", "but", "if", "or", "because", "as", "until", 
    "while", "of", "at", "by", "for", "with", "about", "against", "between", "into", 
    "through", "during", "before", "after", "above", "below", "to", "from", "up", "down", 
    "in", "out", "on", "off", "over", "under", "again", "further", "then", "once", 
    "here", "there", "when", "where", "why", "how", "all", "any", "both", "each", "few", 
    "more", "most", "other", "some", "such", "no", "nor", "not", "only", "own", "same", 
    "so", "than", "too", "very", "s", "t", "can", "will", "just", "don", "should", "now"
}

def clean_text(text):
    """
    Standard text preprocessing pipeline:
    1. Handle missing/null values
    2. Lowercase conversion
    3. Remove URLs
    4. Remove email addresses
    5. Remove numbers
    6. Remove special symbols and punctuation (retaining only a-z and spaces)
    7. Tokenize by whitespace
    8. Remove stopwords
    9. Stem tokens using custom stem_word function
    10. Rejoin tokens with spaces
    """
    if not isinstance(text, str):
        return ""
    
    # Lowercase conversion
    cleaned = text.lower()
    
    # Remove URLs
    cleaned = re.sub(r'https?://\S+|www\.\S+', '', cleaned)
    
    # Remove email addresses
    cleaned = re.sub(r'\S+@\S+', '', cleaned)
    
    # Remove numbers
    cleaned = re.sub(r'\d+', '', cleaned)
    
    # Remove special symbols and punctuation (keep letters and spaces)
    cleaned = re.sub(r'[^a-zA-Z\s]', '', cleaned)
    
    # Tokenize
    tokens = cleaned.split()
    
    # Filter stopwords and apply stemming
    processed_tokens = [stem_word(w) for w in tokens if w not in STOPWORDS]
    
    # Rejoin tokens into a single clean string
    return " ".join(processed_tokens)
