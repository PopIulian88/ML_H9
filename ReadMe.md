# Question Answering with a Transformer

This project uses a pre-trained **Transformer** model to do **Question Answering (QA)**: we give it a short text (the *context*) and a question, and it finds the answer inside the text.

Run: `python main.py` (needs `torch` and `transformers<5`; the model is downloaded automatically on the first run).

## The model

**`distilbert-base-cased-distilled-squad`**
- **BERT** is a Transformer *encoder*: it reads the whole text at once and uses **self-attention** to understand how the words relate to each other.
- **DistilBERT** is a smaller and faster version of BERT (about 40% smaller, 60% faster) that keeps most of its accuracy.
- **SQuAD** is a dataset of questions and answers over Wikipedia texts. The model was fine-tuned on it, so it is already trained for QA and we do not train anything ourselves.

## How the code works (`main.py`)

1. **Load the model** – `pipeline("question-answering", model=...)` from Hugging Face `transformers` downloads the model and wraps everything (tokenization, model, post-processing) in one object.
2. **Define a context** – a short paragraph about the Transformer architecture.
3. **Ask questions** – for each question, `qa(question=..., context=...)` is called.
4. **Print the result** – the answer and a confidence score between 0 and 1.

## How the model finds the answer

The question and the context are given together to the model. For every word in the context, the model predicts two scores: how likely it is that the answer **starts** there and how likely it is that it **ends** there. The best start/end pair is returned as the answer. The answer is always a piece of text copied from the context (*extractive* QA), not a newly generated sentence.

## Example output

```
Q: When was the Transformer introduced?
A: 2017 (confidence: 0.98)

Q: What does the Transformer use instead of recurrence?
A: self-attention (confidence: 1.00)

Q: Which models are based on the Transformer?
A: BERT and GPT (confidence: 0.99)
```

## Task choice

The task is **Question Answering** (not sentiment analysis), as required by the assignment.
