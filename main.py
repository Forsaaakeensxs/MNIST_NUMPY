import numpy as np
from pathlib import Path
import json

from interface_tkinter import launch
PATH_CONFIG = Path(__file__).parent / "config" / "allconfig.json"

PATH_ISTRAINED = Path(__file__).parent / "config" / "istrained.json"


with open(PATH_CONFIG, "r", encoding='utf-8') as con:
    config = json.load(con)
with open(PATH_ISTRAINED, "r", encoding='utf-8') as tra:
    istrained = json.load(tra)
PATH_W_B = config["PATH_W_B"]
PATH_PREW_B = config["PATH_PREW_B"]
PATH_SELW_B = config["PATH_SELW_B"]
rng = np.random.default_rng(seed=42)


class NN:
    def __init__(self):
        self.in_features = config["IN_NEURONS"]
        self.hidden_features = config["HIDDEN_NEURONS"]
        self.out_features = config["OUT_NEURONS"]
        root_weights = Path(PATH_W_B)
        weights_created = Path(PATH_SELW_B)
        weights_precreated = Path(PATH_PREW_B)
        

        if root_weights.exists():
            
            if weights_precreated.exists():
                saved = np.load(PATH_PREW_B)
            else:
                raise Exception("Error, the weights doesn't exist")
            if istrained["selftrained"]:
                if weights_created.exists():
                    saved = np.load(PATH_SELW_B)
                else:
                    self.w1 = rng.normal(0.0, np.sqrt(2.0 / self.in_features), size=(self.in_features, self.hidden_features)) # [784, 392]
                    self.b1 = np.zeros(shape=(1, self.hidden_features)) # [1, 392]
                    self.w2 = rng.normal(0.0, np.sqrt(1.0 / self.hidden_features), size=(self.hidden_features, self.out_features)) #[392, 10]
                    self.b2 = np.zeros(shape=(1, self.out_features)) # [1, 10]
                    return
            self.w1 = saved["w1"] # [784, 392]
            self.b1 = saved["b1"] # [1, 392]
            self.w2 = saved["w2"] #[392, 10]
            self.b2 = saved["b2"] # [1, 10]
        
            
            

    def softmax(self, layer):
        e_x = np.exp(layer - np.max(layer, axis=1, keepdims=True))
        return e_x / np.sum(e_x, axis=1, keepdims=True)
    
    def forward(self, X):
        # X must have a shape: [N, 784]
        self.first_layer = X @ self.w1 + self.b1 #[N, 784] @ [784, 392] + [1, 392] = [N, 392]
        self.a1 = np.maximum(0, self.first_layer) #[N, 392]

        self.second_layer = self.a1 @ self.w2 + self.b2 #[N, 392] @ [392, 10] + [1, 10] = [N, 10]
        self.a2 = self.softmax(self.second_layer)
        return self.a2

    def backward(self, X, OUT, lr, N):
        # X [N, 784] 
        out_one_hot = np.eye(10)[np.asarray(OUT)]
        for lap in range(N):
            self.prediction = self.forward(X)
            self.loss = - np.mean(np.sum(out_one_hot * np.log(self.prediction + 1e-12), axis=1))
            self.dZ2 = (self.prediction - out_one_hot) / X.shape[0]  #[N, 10] - [N, 10] / N = [N, 10]
            if lap % 50 == 0:

                print(f"Epoch: {lap}. Error: {self.loss}")
            self.grad_w2 = self.a1.T @ self.dZ2 # [392,N] @ [N, 10] = [392, 10]
            self.grad_b2 = np.sum(self.dZ2, axis=0)

            self.dZ1 = (self.dZ2 @ self.w2.T) * (self.first_layer > 0) # [N, 10] @ [10, 392] * [N, 392] = [N, 392]

            self.grad_w1 = X.T @ self.dZ1 # [784, N] @ [N, 392] = [784, 392]
            self.grad_b1 = np.sum(self.dZ1, axis=0)

            self.w1 -= lr * self.grad_w1
            self.w2 -= lr * self.grad_w2
            self.b2 -= lr * self.grad_b2
            self.b1 -= lr * self.grad_b1
        np.savez_compressed(config["PATH_SELW_B"], w1= self.w1, w2=self.w2, b1=self.b1, b2=self.b2)
        with open(config["PATH_ISTRAINED"], "w", encoding='utf-8') as bol:
            data = {
                "selftrained": True
            }
            json.dump(data, bol)
        

if __name__ == "__main__":
    S = NN()
    launch(S, train_fn= lambda X, y: S.backward(X, y, 0.1, 200))
