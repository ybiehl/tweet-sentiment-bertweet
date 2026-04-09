"""Fine-tune vinai/bertweet-large on the generated CSV dataset with checkpoint auto-resume."""

import gc
import os
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer, \
    DataCollatorWithPadding, AutoConfig


def check_available_memory():
    """Return currently allocated GPU memory in GB (CUDA only; returns 0 on CPU)."""
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1024 ** 3
    return 0.0


def clear_memory():
    """Release unused GPU memory and run the Python garbage collector."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()


clear_memory()

SCRIPT_DIR = Path(__file__).parent

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Using device: {device}")

if device.type == "cuda":
    torch.cuda.empty_cache()
    print(f"GPU Name: {torch.cuda.get_device_name()}")
    print(f"Memory Usage - Allocated: {torch.cuda.memory_allocated() / 1024 ** 3:.2f} GB")
    print(f"Memory Usage - Cached: {torch.cuda.memory_reserved() / 1024 ** 3:.2f} GB")
else:
    print("No GPU available, using CPU instead.")

# Load your generated dataset
dataset = load_dataset('csv', data_files={
    'train': str(SCRIPT_DIR / 'bert_train.csv'),
    'test': str(SCRIPT_DIR / 'bert_test.csv'),
})

config = AutoConfig.from_pretrained("vinai/bertweet-large")
config.hidden_dropout_prob = 0.1  # Set the dropout probability
config.attention_probs_dropout_prob = 0.1  # Set the dropout probability for attention layers

# Load the tokenizer
tokenizer = AutoTokenizer.from_pretrained("vinai/bertweet-large")


# Tokenize the dataset
def tokenize_function(examples):
    """Tokenize a batch of tweet strings to fixed-length padded sequences."""
    return tokenizer(examples['tweet'], padding="max_length", truncation=True, max_length=128)


tokenized_datasets = dataset.map(tokenize_function, batched=True)

# Load the model
model = AutoModelForSequenceClassification.from_pretrained("vinai/bertweet-large", num_labels=2)

model.gradient_checkpointing_enable()
model = model.to(device)


def compute_metrics(eval_pred):
    """Compute accuracy from Trainer evaluation predictions.

    Args:
        eval_pred: EvalPrediction namedtuple with .predictions and .label_ids.

    Returns:
        Dict with key 'accuracy'.
    """
    predictions, labels = eval_pred
    predictions = predictions.argmax(axis=1)
    return {"accuracy": (predictions == labels).mean()}


# Set up data collator
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# Define training arguments
training_args = TrainingArguments(
    output_dir="./results",
    overwrite_output_dir=True,
    eval_strategy="steps",
    eval_steps=1000,
    # warmup_steps=500,

    learning_rate=1e-5,
    per_device_train_batch_size=32,
    per_device_eval_batch_size=8,
    num_train_epochs=2,

    metric_for_best_model="accuracy",
    save_steps=500,
    save_total_limit=1,
    max_grad_norm=20,
    greater_is_better=True,
    weight_decay=0.01,
    fp16=True,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["test"],
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics
)


def get_latest_checkpoint(output_dir):
    """Return the path of the most recently created checkpoint directory, or None.

    Args:
        output_dir: Directory that contains checkpoint-* subdirectories.

    Returns:
        Absolute path string of the latest checkpoint, or None if none exist.
    """
    checkpoints = [os.path.join(output_dir, d) for d in os.listdir(output_dir) if d.startswith("checkpoint-")]
    if not checkpoints:
        return None
    latest_checkpoint = max(checkpoints, key=os.path.getctime)
    return latest_checkpoint


# restarts training from last saved checkpoint if cluster GPU went out of memory
max_retries = 10
retry_count = 0

while retry_count < max_retries:
    try:
        latest_checkpoint = get_latest_checkpoint(training_args.output_dir)
        if latest_checkpoint:
            print(f"Resuming from checkpoint: {latest_checkpoint}")
            trainer.train(resume_from_checkpoint=latest_checkpoint)
        else:
            print("Starting training from scratch.")
            trainer.train()
        break  # Exit loop if training completes successfully
    except torch.cuda.OutOfMemoryError as e:
        print(f"Caught CUDA OOM error: {e}")
        clear_memory()
        retry_count += 1
        if retry_count >= max_retries:
            print("Exceeded maximum retries, exiting.")
            raise e  # Re-raise exception if maximum retries are exceeded
        else:
            print(f"Retrying training from last checkpoint ({retry_count}/{max_retries})")

print(f"Memory used: {check_available_memory()} GB")

clear_memory()

# Evaluate the model after complete training
results = trainer.evaluate()
print(results)

# Save the model
model.save_pretrained("./fine-tuned-bertweet-large")
tokenizer.save_pretrained("./fine-tuned-bertweet-large")
