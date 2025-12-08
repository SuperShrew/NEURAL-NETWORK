import numpy as np
import time

class network:
    def __init__(self, size, bias):
        self.n = np.zeros((size), dtype=float) # neurones
        self.b = bias
    
    def train(self, pos, neg, iterations, step=False, speed=0.5, learning_rate=1.0):
        for it in range(0, iterations):
            for i in range(0, len(pos)):
                test = self.run(pos[i])
                if not test:
                    modify = np.multiply(pos[i], learning_rate)
                    self.n = np.add(modify, self.n)
                if step:
                    print("pos" + str(test))
                    print(self.n)
                    time.sleep(speed)
                test = self.run(neg[i])
                if test:
                    modify = np.multiply(neg[i], learning_rate)
                    self.n = np.subtract(self.n, modify)
                if step:
                    print("neg" + str(test))
                    print(self.n)
                    time.sleep(speed)
    
    def run(self, num):
        total = np.multiply(num, self.n).sum()
        if total > self.b:
            return True
        else:
            return False


lto = network(8, 128)
print(lto.n)
input("> ")

def binify(num):
    binary_str = format(num, '08b')
    return [int(bit) for bit in binary_str]

positives = np.array([
    binify(i) for i in np.random.choice(range(0, 128), size=100, replace=False)
])
negatives = np.array([
    binify(i) for i in np.random.choice(range(128, 256), size=100, replace=False)
])

lto.train(positives, negatives, int(input("its: ")), True, 0.001, float(input("learn: ")))

while True:
    arr = []
    byte = input("enter binary (byte): ")
    for i in byte:
        arr.append(int(i))
    print(lto.run(arr))