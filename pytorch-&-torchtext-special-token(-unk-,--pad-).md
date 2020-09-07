pytorch & torchtext special token
-----

\<unk\> 토큰의 index는 어떤 것이 좋을지에 대해서 고민중에 **torchtext에서 special token을 다루는 방법**에 대해서 확인했습니다.

### pytorch의 padding_value, [ref](https://pytorch.org/docs/stable/generated/torch.nn.utils.rnn.pad_sequence.html)

먼저, pytorch에서는 padding_value를 0으로 사용합니다.  
```torch.nn.utils.rnn.pad_sequence(sequences, batch_first=False, padding_value=0.0)```

설명에 따르면, padded eletements의 값을 설정하는 것이라고 하고, 그 **기본값은 0**이라고 합니다.  
```
padding_value (float, optional) – value for padded elements. Default: 0.
```

### torchtext의 \<pad\> 토큰 index, [ref](https://github.com/pytorch/text/blob/master/torchtext/vocab.py)

코드를 보면, \<unk\>, \<pad\>가 기본값으로 설정되어 있고, specials_first=True인 경우에는 0, 1 값으로 설정됩니다.  
\<pad\>의 index는 1로 설정됩니다.  

```
def __init__(self, counter, max_size=None, min_freq=1, specials=('<unk>', '<pad>'), ...)

...
        if specials_first:
            self.itos = list(specials)
...
```
https://github.com/pytorch/text/blob/master/torchtext/vocab.py#L34
https://github.com/pytorch/text/blob/master/torchtext/vocab.py#L64-L65

### pytorch의 padding_value 기본값과 torchtext의 \<pad\> index 기본값의 차이

위에서 정리한대로 pytorch와 torchtext간의 \<pad\> 기본값이 다릅니다.  
```
pytorch의 padding_value 기본값 = 0
torchtext의 \<pad\> index = 1
```

**왜 이런 차이가 생기는지 찾아봤지만... 그 이유는 찾지 못했습니다.**  
관련 내용이 있긴 하지만, 제가 원하는 내용은 아니였습니다. [link](https://github.com/pytorch/text/issues/320)  

### 사용방법

torchtext로 data의 iterator까지 만들어 사용한다면, 아래 내용은 필요없습니다만...  

torchtext로 만들고, iterator는 별도로 만든다면 아래를 참고해주세요.  
또는 별도로 vocab을 만들어 사용할 때도 참고해주세요.  

##### vocab 생성

```
<unk>, <pad>의 index를 0, 1로 설정합니다.
```

##### pretrained embedding을 사용할 때(word2vec, GloVe 사용시)

vocab의 값을 pretrained embedding을 통해 설정할 때는 vocab에서 <unk>, <pad> index에 해당하는 값을 지정해줍니다.

```
def build_embeddings(pretrained_embed, vocab, use_cuda):
    embedding_dim = pretrained_embed.vector_size
    embeddings = 1 * np.random.randn(len(vocab) + 2, embedding_dim)  # This will be the embedding matrix, <unk>, <pad>    embeddings[0] = 0  # <unk>
    embeddings[1] = 0  # So that the padding will be ignored

    for word, index in vocab.items():
        if word in pretrained_embed.vocab:
            embeddings[index] = pretrained_embed.word_vec(word)

    embeddings = torch.FloatTensor(embeddings)
    if use_cuda:
        embeddings.cuda()
    return embeddings
```

##### padding 할 때

padding_value를 1로 설정해야 합니다.
```
padded_input = rnn.pad_sequence(input, batch_first=True, padding_value=1)
```