import json
import gensim.downloader as api

words_list = [
    # Animals
    "cat", "dog", "horse", "cow", "lion", "tiger", "bear", "wolf", "monkey", "elephant",
    
    # Fruits & Vegetables
    "apple", "banana", "orange", "lemon", "grape", "strawberry", "peach", "potato", "tomato", "onion",
    
    # Transport
    "car", "bicycle", "motorcycle", "truck", "bus", "train", "airplane", "boat", "ship", "helicopter",
    
    # Buildings & Structures
    "house", "castle", "palace", "cottage", "tower", "bridge", "hotel", "school", "hospital", "church"
]

# Load big models locally once
glove = api.load("glove-wiki-gigaword-300")
fasttext = api.load("fasttext-wiki-news-subwords-300")

# Extract only what you need
extracted_data = {
    "words": words_list,
    "glove": [glove[word].tolist() for word in words_list],
    "fasttext": [fasttext[word].tolist() for word in words_list]
}

# Save a tiny text file (few kilobytes!)
with open("tutorial_embeddings.json", "w") as f:
    json.dump(extracted_data, f)