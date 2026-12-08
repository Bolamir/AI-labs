import Mathplotlib
import NumPy

def func(x):
    y=12*x-7


### а нужно ли считать ощшибку??? (достаточно же просто скользить по градиенту)
def MSE(n,y_true,y_pred):
    temp = 0
    for i,j in zip(y_true,y_pred):
        temp = temp + (i-j)**2
    temp = temp/n
    return temp

def Grad(n, y_true,y_pred,X,w):
    d_w = 0
    d_bias = 0
    for i,j,x_i in zip(y_true,y_pred, X):
        d_w = d_w + (y_true - y_pred)*x_i
        d_bias = d_bias - (y_true - y_pred)
    d_W = d_w*2/n
    d_bias = d_bias*2/n
    return (d_w,d_bias)

class Neuron:
    Weights:list[float]
    Bias: float

    def __init__(self, _Weights:list[float], _Bias:float):
        self.Weights = _Weights
        self.Bias = _Bias

    def f_act(self, X:list[float])->float:
        temp = 0
        for w_i,x_i in zip(self.Weights,X):
            temp = temp + (w_i*x_i)
        temp = temp + self.Bias;
        return temp





    