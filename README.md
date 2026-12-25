# Deep Learning in PyTorch: MLP, CNN, RNN and Seq2Seq

Core deep learning architectures implemented and compared in PyTorch, with key operations rewritten by hand to show how they work.

![LeNet-5 training curves](partie2_cnn/courbes_lenet.png)

## Results

| Part | Task | Data | Result |
|---|---|---|---|
| CNN | Digit classification | MNIST, 10,000 test images | **99.09%** test accuracy (LeNet-5, 44,774 parameters) |
| MLP | Tumour classification | Breast Cancer Wisconsin, 86 test samples | about 92% to 99% test accuracy depending on the run |
| Convolution by hand | Match PyTorch | One image, Sobel filter | Maximum difference below 0.000001 |
| RNN / LSTM / GRU | Sentiment classification | **Synthetic** reviews | LSTM and GRU converge faster and more steadily than a simple RNN |
| Seq2Seq | French to English | 50 sentence pairs | Teaching demo, no meaningful score |

## What is inside

- **`partie1_mlp/`**: data preparation, an MLP with `nn.Sequential`, then a custom `nn.Module` with three weight initialisations compared
- **`partie2_cnn/`**: convolution and pooling by hand, an adapted LeNet-5 with feature maps, and experiments on padding, stride, pooling and filter count
- **`partie3_rnn/`**: tokenisation and vocabulary, RNN/LSTM/GRU with gradient clipping, and an LSTM encoder-decoder with teacher forcing, beam search and BLEU written from scratch

## Getting started

Scripts run on CPU, and use a GPU automatically when available.

```bash
git clone https://github.com/Nourrafaki/-projet-deep-learning.git ./deep-learning
cd deep-learning
pip install -r requirements.txt

cd partie1_mlp && python mlp_custom.py
cd ../partie2_cnn && python conv_manual.py && python cnn_lenet.py
cd ../partie3_rnn && python rnn_models.py && python seq2seq.py
```

MNIST is downloaded automatically on the first run.

## Limitations

- The sentiment data is generated from lists of positive and negative words, so near-perfect scores say nothing about real reviews. Next step: use the real IMDb dataset.
- The Seq2Seq demo is evaluated on sentences that can also appear in its training set, so its BLEU score is not reported.
- Model weights are initialised without a fixed seed, so MLP results vary between runs.

## Author

Nour Charif Rafaki, individual project for the Deep Learning module, EMSI Casablanca, 2025-2026.
