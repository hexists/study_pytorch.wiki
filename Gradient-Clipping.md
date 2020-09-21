Gradient Clipping
-----

다른 곳에도 잘 정리되어 있지만, 내가 이해한대로 정리해보는 글

## 개념

**exploding gradient 문제를 해결할 수 있는 방법**

RNN Backpropagation 수행시, time step 마다 기울기가 더해지고, **길이가 긴 입력의 경우 기울기가 너무 커질 수 있음**  
그래서 threshold를 정하고, 이 값보다 커지는 gradient를 norm 값으로 나눠 학습률을 조정한다.  

![참고, Why you should use gradient clipping](https://t1.daumcdn.net/cfile/tistory/99933A3359E3070020)  
[참고, Why you should use gradient clipping](https://t1.daumcdn.net/cfile/tistory/99933A3359E3070020)

```
g ↤ c · g/‖g‖

g: gradient
‖g‖: norm(g)
```
[참고, What is gradient clipping?](https://towardsdatascience.com/what-is-gradient-clipping-b8e815cdfb48)  

방향은 유지하고, 학습률을 조정하는 것이 이 방법의 핵심이다.  

참고로, adam과 같은 동적인 학습률을 갖는 optimizer는 굳이 적용하지 않아도 된다고 한다.  
(adam을 잘 몰라서 이 부분은 일단 패스)  

그리고, exploding gradient 문제가 있는 다른 network에 사용해도 무방하다고 한다.  

## pytorch에서 사용하는 방법

```
torch.nn.utils.clip_grad_norm_(parameters, max_norm, norm_type=2)
```

```
def train_epoch():
    model.train()

    losses, accs = [], []
    for i, vals in enumerate(loader):
        ...

        model.zero_grad()
        scores = model()
        loss = loss_func()

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip) # gradient clipping
        optimizer.step()
```

- grad_clip은 max_norm으로 경험적으로 값을 정해서 쓰는 것 같다(추측)  
  보통 1.x로 설정하는 것 같다.

## 참고
- [gradient clipping 설명](https://kh-kim.gitbook.io/natural-language-processing-with-pytorch/00-cover-6/05-gradient-clipping)
- [Why you should use gradient clipping](https://dhhwang89.tistory.com/90)
- [torch gradient clipping](https://pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html)
- [What is gradient clipping?](https://towardsdatascience.com/what-is-gradient-clipping-b8e815cdfb48)