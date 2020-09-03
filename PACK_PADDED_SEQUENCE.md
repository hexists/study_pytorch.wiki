PACK_PADDED_SEQUENCE
-----
### 함수
- torch.nn.utils.rnn.pack_padded_sequence(input, lengths, batch_first=False, enforce_sorted=True)
  - 사용 예: (max_len, batch, hidden)이 입력일 경우입니다.
  - packed_embed = pack_padded_sequence(concatenated_embed, lens, enforce_sorted=False)
- https://pytorch.org/docs/stable/generated/torch.nn.utils.rnn.pack_padded_sequence.html

### 설명
- pytorch lstm(rnn 등)에서 batch 단위로 실행하기 위해서는 pack_padded_sequence를 해야 합니다.
- 개념은 아래 블로그에 잘 설명되어 있습니다.
  - https://simonjisu.github.io/nlp/2018/07/05/packedsequence.html
- 간단히는 batch와 각 데이터의 길이를 함께 전달하여, lstm 실행할 때 길이까지만 계산합니다.

### enforce_sorted=False 설명
- 1.1.0 부터 지원되는 옵션입니다.
- 1.0.0 에서는 해당 옵션이 없습니다.
  - https://pytorch.org/docs/1.0.0/nn.html?highlight=pack_padded_sequence#torch.nn.utils.rnn.pack_padded_sequence
  - https://pytorch.org/docs/1.0.0/_modules/torch/nn/utils/rnn.html#pack_padded_sequence

- enforce_sorted=True인 경우는 입력을 longest부터 넣어주면 되는데, 이 과정을 위해서는 batch를 sorting해야 합니다.
- 공식 문서에 있는 내용입니다. [ONNX, Open Neural Network Exchange](https://yunmorning.tistory.com/17)를 위해서는 sorting이 필요하다고 합니다.
  (ONNX에 대해서는 잘 몰라서 이 부분은 생략합니다.)
  ```
  For unsorted sequences, use enforce_sorted = False. 
  If enforce_sorted is True, the sequences should be sorted by length in a decreasing order, 
  i.e. input[:,0] should be the longest sequence, and input[:,B-1] the shortest one. 
  enforce_sorted = True is only necessary for ONNX export.
  ```

- 1.6.0 코드입니다. enforce_sorted=False일 때, batch를 sorting 하는 코드가 있습니다.
  ```
    if enforce_sorted:
        sorted_indices = None
    else:
        lengths, sorted_indices = torch.sort(lengths, descending=True)
        sorted_indices = sorted_indices.to(input.device)
        batch_dim = 0 if batch_first else 1
        input = input.index_select(batch_dim, sorted_indices)
  ```
- https://pytorch.org/docs/stable/_modules/torch/nn/utils/rnn.html#pack_padded_sequence

- 참고
  - [가장 잘 정리됐다고 생각되는 코드](https://suzyahyah.github.io/pytorch/2019/07/01/DataLoader-Pad-Pack-Sequence.html)
  - https://gist.github.com/Tushar-N/dfca335e370a2bc3bc79876e6270099e
  - https://towardsdatascience.com/taming-lstms-variable-sized-mini-batches-and-why-pytorch-is-good-for-your-health-61d35642972e