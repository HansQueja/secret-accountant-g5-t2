"""
inference.py

Run this AFTER training:
    python task2_secret_accountant.py   # produces task2_weights.npz
    python task2_inference.py           # loads weights, runs inference

Two modes
1. Batch mode  — predicts on a list of hard-coded examples and prints a table.
2. Interactive — prompts you to type "A+B" expressions and shows predictions
                 until you type 'quit'.

Usage
    # Batch mode (default):
    python task2_inference.py

    # Interactive mode:
    python task2_inference.py --interactive
"""

import sys
import numpy as np

from rnn_core import Vocabulary, Seq2Seq, load_model


# ============================================================
# Vocabulary building
# ============================================================

def build_vocabs():
    enc_tokens = list('0123456789') + ['+']
    dec_tokens = list('0123456789') + ['<SOS>', '<EOS>']
    return Vocabulary(enc_tokens), Vocabulary(dec_tokens)


# ============================================================
# Inference helpers
# ============================================================

WEIGHTS_PATH = "task2_weights.npz"
HIDDEN_SIZE  = 128 


def predict_sum(model, enc_vocab, dec_vocab, a: int, b: int) -> str:
    """
    Run the model on a single addition pair and return the predicted sum string.

    Args:
        model     : loaded Seq2Seq instance
        enc_vocab : encoder Vocabulary
        dec_vocab : decoder Vocabulary
        a, b      : integer operands (each 0-49)

    Returns:
        predicted sum string, e.g. '8', '23', '198'
    """
    input_str = f"{a}+{b}"          # no zero-padding
    enc_input = enc_vocab.encode(list(input_str))
    sos_vec   = dec_vocab.one_hot('<SOS>')
    eos_idx   = dec_vocab.tok2idx['<EOS>']

    pred_ids = model.predict(enc_input, sos_vec, eos_idx, max_len=6)
    return ''.join(dec_vocab.decode(pred_ids))


def run_batch(model, enc_vocab, dec_vocab):
    """Print a prediction table covering all three input/output length combinations."""
    examples = [
        (3,   5),    # "3+5"   -> "8"  
        (0,   9),    # "0+9"   -> "9"
        (3,  15),    # "3+15"  -> "18" 
        (11,  7),    # "11+7"  -> "18"
        (15,  8),    # "15+8"  -> "23"
        (15, 49),    # "15+49" -> "64" 
        (20, 20),    # "20+20" -> "40"
        (16, 1),    
        (49, 49),    
        (7,  37), 
    ]

    print("\n--- Batch inference ---")
    print(f"  {'Input':<10} {'Expected':<10} {'Predicted':<12} {'OK?'}")
    print("  " + "-" * 40)

    n_correct = 0
    for a, b in examples:
        expected  = str(a + b)
        predicted = predict_sum(model, enc_vocab, dec_vocab, a, b)
        mark      = "✓" if predicted == expected else "✗"
        if predicted == expected:
            n_correct += 1
        label = f"{a}+{b}"
        print(f"  {label:<10} {expected:<10} {predicted:<14} {mark}")

    print(f"\n  Accuracy: {n_correct}/{len(examples)}")


def run_interactive(model, enc_vocab, dec_vocab):
    """
    Prompt the user to type addition expressions and show the model's answer.

    Accepted formats: "3+5", "03+05", "3 + 5"
    Type 'quit' or 'exit' to stop.
    """
    print("\n--- Interactive inference ---")
    print("  Enter an addition expression (e.g. '15+8' or '3 + 5').")
    print("  Type 'quit' to exit.\n")

    while True:
        raw = input("  > ").strip()

        if raw.lower() in ('quit', 'exit', 'q'):
            print("  Goodbye!")
            break

        # Parse input — accept "A+B" or "A + B"
        raw_clean = raw.replace(' ', '')
        if '+' not in raw_clean:
            print("  Format not recognised. Use 'A+B', e.g. '15+8'.")
            continue

        parts = raw_clean.split('+')
        if len(parts) != 2:
            print("  Please enter exactly one '+' operator.")
            continue

        try:
            a, b = int(parts[0]), int(parts[1])
        except ValueError:
            print("  Both operands must be integers.")
            continue

        if not (0 <= a <= 49 and 0 <= b <= 49):
            print("  Operands must be between 0 and 49.")
            continue

        expected  = str(a + b)
        predicted = predict_sum(model, enc_vocab, dec_vocab, a, b)
        mark      = "✓" if predicted == expected else "✗"

        print(f"  {a}+{b} = {predicted}   (correct: {expected})  {mark}\n")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("=" * 55)
    print("  Task 2: Secret Accountant — Inference")
    print("=" * 55)

    # --- Rebuild vocabularies ---
    enc_vocab, dec_vocab = build_vocabs()

    # --- Load trained weights ---
    encoder, decoder = load_model(
        path        = WEIGHTS_PATH,
        input_size  = enc_vocab.size,
        hidden_size = HIDDEN_SIZE,
        output_size = dec_vocab.size,
    )
    model = Seq2Seq(encoder, decoder)

    # --- Choose mode ---
    if '--interactive' in sys.argv:
        run_interactive(model, enc_vocab, dec_vocab)
    else:
        run_batch(model, enc_vocab, dec_vocab)
        print("\n  Tip: run with --interactive for custom inputs.")