REPRODUCIBILITY
-----

### 개념

- 실험시 랜덤 변수를 통제하기 위해 필요
- 하이퍼 파라미터 튜닝을 위해서 필요
- 주의: 속도가 느려질 수 있음

### code

아래 코드를 전체 시작 지점에 추가하면 됨
```
torch.manual_seed(random_seed)
torch.cuda.manual_seed(random_seed)
torch.cuda.manual_seed_all(random_seed) # if use multi-GPU
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
np.random.seed(random_seed)
random.seed(random_seed)
```


### reference
- [https://pytorch.org/docs/stable/notes/randomness.html](https://pytorch.org/docs/stable/notes/randomness.html)
- [hoya012님이 정리해 주신 내용](https://hoya012.github.io/blog/reproducible_pytorch/)