"""
main.py for the secret accountant task

Overview:
The encoder reads an addition string like "03+05".
The decoder outputs the two-digit sum "08".

Vocab
-----
Encoder : digits 0-9, '+', '<PAD>'
Decoder : digits 0-9, '<SOS>', '<EOS>'

Both operands are capped at 49 so the sum is always ≤ 98
and the output is always exactly 2 digits.
"""

import random
import numpy as np

from rnn_core import (
    Vocabulary,
    EncoderRNN,
    DecoderRNN,
    Seq2Seq,
    plot_loss,
    plot_hidden_heatmap,
    save_model,
)


# ============================================================
# Vocabulary Segment 
# ============================================================

def build_vocabs():
    """
    Encoder vocab : '0'-'9', '+', '<PAD>'       (12 tokens)
    Decoder vocab : '0'-'9', '<SOS>', '<EOS>'   (12 tokens)
    """
    enc_tokens = list('0123456789') + ['+', '<PAD>']
    dec_tokens = list('0123456789') + ['<SOS>', '<EOS>']
    return Vocabulary(enc_tokens), Vocabulary(dec_tokens)


# ============================================================
# Synthetic Data Generation
# ============================================================

def generate_data(enc_vocab, dec_vocab, n_samples=1000, max_num=49):
    """
    Generate (enc_input, dec_input, dec_target) triples.

    Example  — 3 + 5 = 8:
        input string  : "03+05"
        enc_input     : one-hot sequence for ['0','3','+','0','5']
        dec_input     : one-hot sequence for ['<SOS>','0','8'] 
        dec_target    : index list for      ['0','8','<EOS>']

    Args:
        enc_vocab  : encoder Vocabulary
        dec_vocab  : decoder Vocabulary
        n_samples  : number of training examples to generate
        max_num    : upper bound for each operand (keeps sum ≤ 98, always 2 digits)

    Returns:
        list of (enc_input, dec_input, dec_target) tuples
    """
    dataset = []

    for _ in range(n_samples):
        a = random.randint(0, max_num)
        b = random.randint(0, max_num)
        s = a + b

        input_str  = f"{a:02d}+{b:02d}"
        output_str = f"{s:02d}"    

        enc_input = enc_vocab.encode(list(input_str))

        dec_input_tokens  = ['<SOS>'] + list(output_str)
        dec_target_tokens = list(output_str) + ['<EOS>']

        dec_input  = dec_vocab.encode(dec_input_tokens)
        dec_target = [dec_vocab.tok2idx[t] for t in dec_target_tokens]

        dataset.append((enc_input, dec_input, dec_target))

    return dataset


# ============================================================
# Model Evaluation segment
# ============================================================

def evaluate(model, test_data, enc_vocab, dec_vocab, n_show=15):
    """
    Run predictions on the test set and report results plus overall accuracy

    Args:
        model     : trained Seq2Seq instance
        test_data : list of (enc_input, dec_input, dec_target) tuples
        enc_vocab : encoder Vocabulary (used to reconstruct input string for display)
        dec_vocab : decoder Vocabulary
        n_show    : number of individual predictions to print
    """
    sos_vec = dec_vocab.one_hot('<SOS>')
    eos_idx = dec_vocab.tok2idx['<EOS>']

    print("\n--- Test predictions ---")
    print(f"  {'Input':<10} {'Expected':<10} {'Predicted':<12} {'OK?'}")
    print("  " + "-" * 40)

    for enc_input, _, dec_target in test_data[:n_show]:
        # Reconstruct the input string for display
        input_str = ''.join(
            enc_vocab.idx2tok[int(np.argmax(v))] for v in enc_input
        )
        pred_ids  = model.predict(enc_input, sos_vec, eos_idx, max_len=5)
        pred_str  = ''.join(dec_vocab.decode(pred_ids))
        true_str  = ''.join(
            dec_vocab.idx2tok[t] for t in dec_target
            if t != eos_idx
        )
        mark = "✓" if pred_str == true_str else "✗"
        print(f"  {input_str:<10} {true_str:<10} {pred_str:<14} {mark}")

    # Accuracy over the full test set
    n_correct = sum(
        1
        for enc_input, _, dec_target in test_data
        if ''.join(dec_vocab.decode(
               model.predict(enc_input, sos_vec, eos_idx, max_len=5)
           )) == ''.join(
               dec_vocab.idx2tok[t] for t in dec_target
               if t != eos_idx
           )
    )
    pct = 100 * n_correct / len(test_data)
    print(f"\n  Test accuracy: {n_correct}/{len(test_data)}  ({pct:.1f}%)")
    return pct


# ============================================================
# Main call 
# ============================================================

if __name__ == "__main__":

    np.random.seed(42)
    random.seed(42)

    # --- Hyperparameters ---
    HIDDEN_SIZE = 64
    EPOCHS      = 100
    LR          = 0.01
    N_TRAIN     = 1000
    N_TEST      = 250

    print("=" * 55)
    print("  Task 2: Secret Accountant — Encoder-Decoder RNN")
    print("=" * 55)

    # --- Vocabularies ---
    enc_vocab, dec_vocab = build_vocabs()
    print(f"\nEncoder vocab ({enc_vocab.size} tokens): {enc_vocab.tokens}")
    print(f"Decoder vocab ({dec_vocab.size} tokens): {dec_vocab.tokens}")

    # --- Data ---
    all_data   = generate_data(enc_vocab, dec_vocab,
                                n_samples=N_TRAIN + N_TEST)
    train_data = all_data[:N_TRAIN]
    test_data  = all_data[N_TRAIN:]

    sample_enc, sample_dec_in, sample_dec_tgt = train_data[0]
    print(f"\nSample pair:")
    print(f"  Encoder input  : {[enc_vocab.idx2tok[int(np.argmax(v))] for v in sample_enc]}")
    print(f"  Decoder input  : {[dec_vocab.idx2tok[int(np.argmax(v))] for v in sample_dec_in]}")
    print(f"  Decoder target : {dec_vocab.decode(sample_dec_tgt)}")
    print(f"\nTrain: {len(train_data)}  |  Test: {len(test_data)}")

    # --- Model ---
    encoder = EncoderRNN(input_size=enc_vocab.size, hidden_size=HIDDEN_SIZE)
    decoder = DecoderRNN(input_size=dec_vocab.size, hidden_size=HIDDEN_SIZE,
                         output_size=dec_vocab.size)
    model   = Seq2Seq(encoder, decoder, lr=LR)

    print(f"\n{encoder}")
    print(f"{decoder}")

    # --- Train ---
    print(f"\nTraining for {EPOCHS} epochs  (lr={LR}, hidden={HIDDEN_SIZE})...")
    losses = model.train(train_data, epochs=EPOCHS, print_every=10)
    print("Training complete.")

    save_model(encoder, decoder, path="task2_weights.npz")

    # --- Evaluate ---
    evaluate(model, test_data, enc_vocab, dec_vocab, n_show=15)

    # --- Visualize ---
    print("\nGenerating plots...")

    plot_loss(
        losses,
        title="Task 2 (Secret Accountant) — Loss vs. Epoch",
        save_path="images/task2_loss_curve.png",
    )

    sample_input_str = "15+08"
    plot_hidden_heatmap(
        encoder,
        enc_vocab.encode(list(sample_input_str)),
        token_labels=list(sample_input_str),
        title=f"Task 2 — Encoder Hidden State  |  input: '{sample_input_str}'",
        save_path="images/task2_hidden_heatmap.png",
    )