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
HIDDEN_SIZE = 128
EPOCHS      = 200 (for more accurate results)
LR          = 0.01 (compliant witht he limitations)
N_TRAIN     = 2000 (number of training dataset)
N_TEST      = 500  (number of test dataset)
```

The following details the Loss vs. Epoch graph of the task in 1000 epochs time:

![Loss vs. Epoch](images/task2_loss_curve.png)
Figure 1. The Loss vs. Epoch graph of the training shows significant drops at epoch ~30, without significant changes until 100.

The following are command line logs from the training:
```
=======================================================
  Task 2: Secret Accountant — Encoder-Decoder RNN
=======================================================

Encoder vocab (11 tokens): ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '+']
Decoder vocab (12 tokens): ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '<SOS>', '<EOS>']

Sample pair:
  Encoder input  : ['4', '0', '+', '7']
  Decoder input  : ['<SOS>', '4', '7']
  Decoder target : ['4', '7', '<EOS>']

Train: 2000  |  Test: 500

EncoderRNN(input_size=11, hidden_size=128, params=17,920)
DecoderRNN(input_size=12, hidden_size=128, output_size=12, params=19,596)

Training for 200 epochs  (lr=0.01, hidden=128)...
  Epoch  10/200  |  avg loss: 1.2398
  Epoch  20/200  |  avg loss: 0.4481
  Epoch  30/200  |  avg loss: 0.0190
  Epoch  40/200  |  avg loss: 0.0097
  Epoch  50/200  |  avg loss: 0.0065
  Epoch  60/200  |  avg loss: 0.0049
  Epoch  70/200  |  avg loss: 0.0039
  Epoch  80/200  |  avg loss: 0.0032
  Epoch  90/200  |  avg loss: 0.0027
  Epoch 100/200  |  avg loss: 0.0023
  Epoch 110/200  |  avg loss: 0.0021
  Epoch 120/200  |  avg loss: 0.0018
  Epoch 130/200  |  avg loss: 0.0017
  Epoch 140/200  |  avg loss: 0.0015
  Epoch 150/200  |  avg loss: 0.0014
  Epoch 160/200  |  avg loss: 0.0013
  Epoch 170/200  |  avg loss: 0.0012
  Epoch 180/200  |  avg loss: 0.0011
  Epoch 190/200  |  avg loss: 0.0010
  Epoch 200/200  |  avg loss: 0.0010
Training complete.
  Model saved → task2_weights.npz

--- Test predictions ---
  Input      Expected   Predicted    OK?
  ----------------------------------------
  1+7        8          8              ✓
  10+28      38         38             ✓
  29+0       29         39             ✗
  27+12      39         49             ✗
  44+8       52         52             ✓
  41+19      60         60             ✓
  10+17      27         27             ✓
  5+41       46         46             ✓
  23+16      39         39             ✓
  5+23       28         28             ✓
  42+41      83         83             ✓
  10+3       13         13             ✓
  25+40      65         65             ✓
  19+46      65         65             ✓
  44+48      92         92             ✓

  Test accuracy: 467/500  (93.4%)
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
  EncoderRNN(input_size=11, hidden_size=128, params=17,920)
  DecoderRNN(input_size=12, hidden_size=128, output_size=12, params=19,596)

--- Batch inference ---
  Input      Expected   Predicted    OK?
  ----------------------------------------
  3+5        8          8              ✓
  0+9        9          6              ✗
  3+15       18         18             ✓
  11+7       18         18             ✓
  15+8       23         23             ✓
  15+49      64         64             ✓
  20+20      40         40             ✓
  16+1       17         17             ✓
  49+49      98         98             ✓
  7+37       44         44             ✓

  Accuracy: 9/10
```

We can also perform an interactive test of our model using the `--inference` argument.
```
=======================================================
  Task 2: Secret Accountant — Inference
=======================================================
  Model loaded ← task2_weights.npz
  EncoderRNN(input_size=11, hidden_size=128, params=17,920)
  DecoderRNN(input_size=12, hidden_size=128, output_size=12, params=19,596)

--- Interactive inference ---
  Enter an addition expression (e.g. '15+8' or '3 + 5').
  Type 'quit' to exit.

  > 15+8
  15+8 = 23   (correct: 23)  ✓

  > 3+5
  3+5 = 8   (correct: 8)  ✓

  > 21+9
  21+9 = 30   (correct: 30)  ✓

  > 20+25
  20+25 = 45   (correct: 45)  ✓

  > quit
  Goodbye!
```

---

## Analysis Questions

##### 1. Did the model produce the corret output on test examples?

Yes it did! Although it had some cases where it had a margin of error of ~1-3. It shows that the model still got to the right range of values, but not to the exact value. We could amend it by including them to the training values or increasing the number of epochs, although the current model is sufficiently capable.

##### 2. How fast did the loss decrease?

We initially tested the model with a thousand epochs, but we immediately saw a drop in the first ~30 epochs.

##### 3. What patterns appeared in the hidden-state heatmap?

The following is the hidden-state heatmap for a specific example:

![Loss vs. Epoch](images/task2_hidden_heatmap.png)
Figure 2. Encoder Hidden State valules for each time step, showing how their tahn activation values change. 

Later time steps show a drastic change of values (after taking in the plus operator), which indicates the encoder's crucial decision towards the context token result. This makes sense since the two values after the operator will literally influence the resulting sum of the provided input, and so the hidden states starts to ramp up in their values.

##### 4. What does the result suggest about the strengths and limits of Encoder-Decoder RNNs?

The Encoder-Decoder RNN in this situation was pretty helpful in processing such mathematical strings. It allowed the Encoder-Decoder setup (technically two interconnected RNNs) to focus on two main tasks (which is recognizing patterns and structuring outputs). It also addresses the main issue of a classic RNN when it comes to variable-length inputs. This setup would be beneficial for more complex problems, as a general RNN would probably be able to perform okay, but not as well as this model. 

In general, the Encoder-Decoder RNN in this task was perfectly adequate for the problem at hand.