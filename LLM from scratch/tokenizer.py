"""
  *This script reads the content of a text file named 'the-verdict.txt' and performs the following tasks:
  * 1. Opens the file in read mode with UTF-8 encoding.
  * 2. Reads the entire content of the file into a string.
  * 3. Prints the total number of characters in the file.
  * 4. Displays the first 99 characters of the file content.

  ?# Goal:
  ? The goal is to tokenize the data into strings and characters, which can later be turned into embeddings for use in a Large Language Model (LLM).
"""
with open("the-verdict.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()
print("Total number of characters:", len(raw_text))
print(raw_text[:99]) 

"""
^ TOKENIZATION:
  * The text is split into tokens based on punctuation and whitespace using a regular expression.
  * Each token is stripped of leading and trailing whitespace, and empty tokens are removed.
"""
import re
preprocessed_text = re.split(r'([,.:;?_!"()\']|--|\s)', raw_text)
preprocessed_text = [item.strip() for item in preprocessed_text if item.strip()] 

"""
^ CREATING TOKEN IDS:
  * A dictionary is created to map each unique token to a unique integer ID(index in this case).
  * This mapping is essential for converting tokens into numerical representations that can be processed by machine learning
"""
all_words = sorted(set(preprocessed_text)) + ["<|endoftext|>", "<|unk|>"]  # Add special token for end of text
vocab_size = len(all_words)
print("Vocabulary size:", vocab_size)
vocab = {word: i for i, word in enumerate(all_words)}

"""
& A class to handle tokenization and detokenization of text.
& It uses a vocabulary to map tokens to integer IDs and vice versa.
"""
class SimpleTokenizer:
    """
      & Initialize the Tokenizer with a vocabulary.
      ? param vocab: A dictionary mapping tokens to integer IDs.
    """
    def __init__(self, vocab: dict[str, int]):
        self.str_to_int = vocab
        self.int_to_str = {i: word for word, i in vocab.items()}
    """
      & Convert a string of text into a list of integer IDs.
      ?param text: The input text to tokenize.
      ?return: A list of integer IDs representing the tokens.
    """
    def encode(self, text: str) -> list[int]:
        preprocessed_text = re.split(r'([,.:;?_!"()\']|--|\s)', text)
        preprocessed_text = [item.strip() for item in preprocessed_text if item.strip()] 
        preprocessed_text = [word if word in self.str_to_int else "<|unk|>" for word in preprocessed_text]
        ids = [self.str_to_int[word] for word in preprocessed_text]
        return ids
    """
      & Convert a list of integer IDs back into a string of text.
      ?param ids: A list of integer IDs representing tokens.
      ?return: The decoded text.
    """
    def decode(self, ids: list[int]) -> str:
        text = ' '.join([self.int_to_str[i] for i in ids])
        #? Remove extra spaces before punctuation
        text = re.sub(r'\s+([,.:;?_!"()\'])', r'\1', text)
        return text
        
"""
! Problems with simple Tokenization:
  * It can lead to a very large vocabulary size for a large corpus.
  * Cant deal with words out of vocabulary
  * Cant capture semantic relationships between similar words
"""

"""
^ Byte Pair Encoding (BPE):
  * BPE works by iteratively merging the most frequent pairs of tokens in the training data.
  * This allows it to learn common subword units (like "ing", "ed", "un") that can be combined to form new words.
"""
import tiktoken
tokenizer = tiktoken.get_encoding("gpt2")
with open("the-verdict.txt", "r", encoding="utf-8") as f:
    raw_text = f.read()
enc_text = tokenizer.encode(raw_text)
print("Integers:", len(enc_text))
dec_text = tokenizer.decode(enc_text)
print("String:", dec_text[:99])

enc_sample = enc_text[50:]
context_size = 4
x = enc_sample[:context_size]
y = enc_sample[1:context_size + 1]

import torch
from torch.utils.data import Dataset, DataLoader
class GPTDatasetV1(Dataset):
    def __init__(self, txt: str, tokenizer: tiktoken.Encoding, max_length: int, stride: int):
        self.input_ids = []
        self.target_ids = []

        token_ids = tokenizer.encode(txt, allowed_special={"<|endoftext|>"})

        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i:i+max_length]
            target_chunk = token_ids[i+1:i+max_length+1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))
    def __len__(self):
        return len(self.input_ids)
    def __getitem__(self, index):
        return self.input_ids[index], self.target_ids[index]

def create_dataloader_v1(txt: str, batch_size=4, max_length= 256, stride=128, shuffle=True, drop_last=True, num_workers=0):
    tokenizer = tiktoken.get_encoding("gpt2")
    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last, num_workers=num_workers)
    return dataloader

dataloader = create_dataloader_v1(raw_text, batch_size=8, max_length=4, stride=4)
data_iter = iter(dataloader)
first_batch = next(data_iter)
print("First batch ", first_batch)