# RNN Character Prediction Model

A character-level RNN trained on "War and Peace" to predict and generate text sequences.

## Project Overview

This project implements a character-level Recurrent Neural Network (RNN) that learns to predict the next character in a sequence. The model is trained on text data and can generate new text based on an initial prompt using temperature-controlled sampling.

## Architecture

The model consists of:
- **Embedding layer**: Converts character indices to dense vectors (embedding dimension: 64)
- **RNN layer**: Processes sequences with hidden state dimension of 256
- **Output projection**: Maps hidden states to vocabulary logits for character prediction

Key parameters:
- Sequence length: 10 characters
- Stride: 1 (overlapping sequences)
- Embedding dimension: 64
- Hidden size: 256
- Learning rate: 0.0005
- Batch size: 128
- Epochs: 3

## How to Run

### Prerequisites
```bash
pip install torch tqdm
```

### Training
1. Edit `rnn_complete.py` to select your dataset:
   - Currently set to the alphabet repeated 100 times (for testing)
   - Uncomment `sequence = read_file("warandpeace.txt")` to train on War and Peace

2. Adjust hyperparameters in the script as needed

3. Run the model:
```bash
python rnn_complete.py
```

### Text Generation
After training completes, the script enters an interactive mode where you can:
- Enter starting text
- Specify how many characters to generate
- Adjust temperature (>1 for more random, <1 for more deterministic)

Example:
```
Enter the initial text (n characters, or 'exit' to quit): the quick
Enter the number of characters to generate: 50
Enter the temperature value (1.0 is default, >1 is more random): 1.2
Generated text: the quick brown fox jumps over the lazy dog...
```

## Model Performance

The model trains on a 90:10 train/test split and reports:
- Training loss after each epoch
- Test loss and character-level accuracy on the validation set
