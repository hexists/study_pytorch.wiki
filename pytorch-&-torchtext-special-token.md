pytorch & torchtext special token
-----

<unk> 토큰의 index는 어떤 것이 좋을지에 대해서 고민중에 **torchtext에서 special token을 다루는 방법**에 대해서 확인했습니다.

### pytorch의 padding_value

먼저, pytorch에서는 padding_value를 0으로 사용합니다.
torch.nn.utils.rnn.pad_sequence(sequences, batch_first=False, padding_value=0.0)