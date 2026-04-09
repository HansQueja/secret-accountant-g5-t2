# Secret Accountant
#### Machine Translation: Group 5's Task 2 Laboratory

**Task:** The encoder reads a string such as “15+08” and the decoder outputs the sum “23”. This task adds difficulty because the sequence length may vary, and the decoder must learn when to stop. 

**Procedure**
- Generate addition st rings such as 03+05, 11+07, 15+08;
- Train the model to output the correct sum;
- Test on unseen examples;
- Observe if the model learns both arithmetic structure and stopping condition.

**Deliverables**
- Source code;
- Sample training and test outputs;
- Loss vs. Iteration graph;
- Hidden-state heatmap;
- Short discussion of results

---

## Structure of Repository
The repository is segmented by two main things:
1. RNN Core - contains the general architecture that we can use for tasks and;
2. Task-Dependent Runnable - contains the vocabulary that is needed for the task (in this case, the secret-accountant task).

Here's the folder structure detailing the purpose of each file:

```
rnn_core/
├── __init__.py       ← single import point for everything
├── checkpoint.py     ← loads model weights for inference
├── utils.py          ← softmax, tanh_deriv, clip_grad
├── vocabulary.py     ← Vocabulary class
├── encoder.py        ← EncoderRNN (forward, backward, update)
├── decoder.py        ← DecoderRNN (forward, backward, update, predict)
├── seq2seq.py        ← Seq2Seq wrapper (train_step, train, predict)
└── visualization.py  ← plot_loss, plot_hidden_heatmap

main.py               ← handles the main task
inference.py          ← allows to test model's functionality
```

---

## Training Details
The model was trained given the following parameters:

```
HIDDEN_SIZE = 64
EPOCHS      = 100 (for more accurate results)
LR          = 0.01 (compliant witht he limitations)
N_TRAIN     = 1000 (number of training dataset)
N_TEST      = 250  (number of test dataset)
```

The following details the Loss vs. Epoch graph of the task in 1000 epochs time:

![Loss vs. Epoch](images/task2_loss_curve.png)
Figure 1. The Loss vs. Epoch graph of the training shows significant drops at epoch ~40, without significant changes until 100.

The following are command line logs from the training:
```
=======================================================
  Task 2: Secret Accountant — Encoder-Decoder RNN
=======================================================

Encoder vocab (12 tokens): ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '+', '<PAD>']
Decoder vocab (12 tokens): ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '<SOS>', '<EOS>']

Sample pair:
  Encoder input  : ['4', '0', '+', '0', '7']
  Decoder input  : ['<SOS>', '4', '7']
  Decoder target : ['4', '7', '<EOS>']

Train: 1000  |  Test: 250

EncoderRNN(input_size=12, hidden_size=64, params=4,928)
DecoderRNN(input_size=12, hidden_size=64, output_size=12, params=5,708)

Training for 100 epochs  (lr=0.01, hidden=64)...
  Epoch  10/100  |  avg loss: 2.7629
  Epoch  20/100  |  avg loss: 1.2308
  Epoch  30/100  |  avg loss: 0.6361
  Epoch  40/100  |  avg loss: 1.7400
  Epoch  50/100  |  avg loss: 0.0477
  Epoch  60/100  |  avg loss: 0.0217
  Epoch  70/100  |  avg loss: 0.0142
  Epoch  80/100  |  avg loss: 0.0104
  Epoch  90/100  |  avg loss: 0.0081
  Epoch 100/100  |  avg loss: 0.0066
Training complete.
  Model saved → task2_weights.npz
```

We also had a hidden-state heatmap showing how each hidden state acts with the tahn activation, but will later be discussed in the analysis question segment.

---

## Inference Details

The following are inferences performed using the trained model:
```
=======================================================
  Task 2: Secret Accountant — Inference
=======================================================
  Model loaded ← task2_weights.npz
  EncoderRNN(input_size=12, hidden_size=64, params=4,928)
  DecoderRNN(input_size=12, hidden_size=64, output_size=12, params=5,708)

--- Batch inference ---
  Input      Expected   Predicted    OK?
  ----------------------------------------
  03+05     08         08             ✓
  11+07     18         18             ✓
  15+08     23         23             ✓
  00+00     00         00             ✓
  49+49     98         98             ✓
  20+20     40         40             ✓
  07+03     10         11             ✗
  12+31     43         43             ✓
  00+09     09         10             ✗
  44+05     49         49             ✓

  Accuracy: 8/10
```

We can also perform an interactive test of our model using the `--inference` argument.
```
=======================================================
  Task 2: Secret Accountant — Inference
=======================================================
  Model loaded ← task2_weights.npz
  EncoderRNN(input_size=12, hidden_size=64, params=4,928)
  DecoderRNN(input_size=12, hidden_size=64, output_size=12, params=5,708)

--- Interactive inference ---
  Enter an addition expression (e.g. '15+8' or '3 + 5').
  Type 'quit' to exit.

  > 01+02
  01+02 = 03   (correct: 03)  ✓

  > 48+38
  48+38 = 86   (correct: 86)  ✓

  > 49+49
  49+49 = 98   (correct: 98)  ✓

  > 12+05
  12+05 = 17   (correct: 17)  ✓

  > quit
  Goodbye!
```

---

## Analysis Questions

##### 1. Did the model produce the corret output on test examples?

Yes it did! Although it had two test cases such as `07+03` and `00+09` where it got it wrong by a margin of +-1. It shows that the model still got to the right range of values, but not to the exact value. We could amend it by including them to the training values or increasing the number of epochs, although the current model is sufficiently capable.

##### 2. How fast did the loss decrease?

We initially tested the model with a thousand epochs, but we immediately saw a drop in the first ~40 epochs.

##### 3. What patterns appeared in the hidden-state heatmap?

The following is the hidden-state heatmap for a specific example:

![Loss vs. Epoch](images/task2_hidden_heatmap.png)
Figure 2. Encoder Hidden State valules for each time step, showing how their tahn activation values change. 

Later time steps show a drastic change of values (after taking in the plus operator), which indicates the encoder's crucial decision towards the context token result. This makes sense since the two values after the operator will literally influence the resulting sum of the provided input, and so the hidden states starts to ramp up in their values.

##### 4. What does the result suggest about the strengths and limits of Encoder-Decoder RNNs?

The Encoder-Decoder RNN in this situation was pretty helpful in processing such mathematical strings. It allowed the Encoder-Decoder setup (technically two interconnected RNNs) to focus on two main tasks (which is recognizing patterns and structuring outputs). This setup would be beneficial for more complex problems, as a general RNN would probably be able to perform adequately in this task. 

In general, the Encoder-Decoder RNN in this task was perfectly adequate for the problem at hand.