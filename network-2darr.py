import numpy as np
import time
from ai_rand_shapes import *

class network:
    def __init__(self, size, bias):
        self.n = np.zeros((size, size), dtype=int) # neurones
        self.b = bias
    
    def train(self, pos, neg, iterations, step=False, speed=0.5):
        for it in range(0, iterations):
            for image in pos:
                test = self.run(image)
                if not test:
                    self.n = np.add(image, self.n)
                if step:
                    print("pos" + str(test))
                    self.print_img(self.n)
                    time.sleep(speed)
            for image in neg:
                test = self.run(image)
                if test:
                    self.n = np.subtract(self.n, image)
                if step:
                    print("neg" + str(test))
                    self.print_img(self.n)
                    time.sleep(speed)


    def check_in(self, elem, arr):
        for i in arr:
            if arr[i] == elem:
                return True
        return False
    
    def run(self, image):
        total = 0

        for i, row in enumerate(image):
            mulrow = np.multiply(self.n[i], row)
            total += mulrow.sum()
        
        if total > self.b:
            return True
        else:
            return False
    
    def print_img(self, image):
        for row in image:
            for elem in row:
                print(elem, end=" ")
            print()
        print()

a = network(15, 20)
print(a.n)
input("continue > ")

circles = generate_random_shape_dataset(10, size=15, shape_type='circle', inverse=False)

rectangles = generate_random_shape_dataset(10, size=15, shape_type='rectangle', inverse=False)

a.print_img(circles[0])
input()
a.print_img(rectangles[0])
input()

for i in range(0, int(input("iterations: "))):
    a.train(circles, rectangles, 1, True, 0.01)
    circles = generate_random_shape_dataset(30, size=15, shape_type='circle', inverse=False)
    rectangles = generate_random_shape_dataset(30, size=15, shape_type='rectangle', inverse=False)

