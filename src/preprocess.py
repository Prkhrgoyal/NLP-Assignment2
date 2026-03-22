import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download('stopwords')
nltk.download('wordnet')

stopwords = set(stopwords.words('english'))
lemmarizer= WordNetLemmatizer()


#Basic Cleaning
def basic_clean(text):
    text=str(text).lower()
    text=text.encode("ascii","ignore").decode()
    text = re.sub(r"[^\w\s]", "", text)
    return text

#Advance Cleaning
def advance_clean(text):
    words=text.split()
    words= [
        lemmarizer.lemmatize(word) 
        for word in words
        if word not in stopwords
    ]
    return " ".join(words)
# Replace numbers

def replace_number(text):
    words=text.split()
    newwords=[]
    for word in words:
        word=word.replace(",", "")
        if re.fullmatch(r"(19|20)\d{2}", word):
            newwords.append("<YEAR>")
        elif word.isdigit() and len(word) >= 5:
            newwords.append("<BIG_NUM>")
        elif word.isdigit():
            newwords.append("<NUM>")
        else:
            newwords.append(word)

    return " ".join(newwords)


# Remove extra space

def remove_space(text):
    return re.sub(r"\s+"," ", text).strip()


# Add SOS/EOS tokens
def add_tokens(text):
    return f"<sos> {text} <eos>"


#Full pipeline
def preprocess(text, is_title=False):
    text=basic_clean(text)
    text=advance_clean(text)
    text=replace_number(text)
    text=remove_space(text)
    
    if is_title:
        text=add_tokens(text)
    
    return text