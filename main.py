from transformers import pipeline

# Question answering model: DistilBERT fine-tuned on SQuAD
qa = pipeline("question-answering", model="distilbert-base-cased-distilled-squad")

context = (
    "The Transformer is a neural network architecture introduced in 2017 in the paper "
    "'Attention Is All You Need'. It relies on self-attention instead of recurrence, "
    "which allows sequences to be processed in parallel. Models such as BERT and GPT "
    "are based on the Transformer."
)

questions = [
    "When was the Transformer introduced?",
    "What does the Transformer use instead of recurrence?",
    "Which models are based on the Transformer?",
]

for question in questions:
    result = qa(question=question, context=context)
    print(f"Q: {question}")
    print(f"A: {result['answer']} (confidence: {result['score']:.2f})\n")
