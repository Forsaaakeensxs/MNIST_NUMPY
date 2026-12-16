from main import NN
from pathlib import Path
"""This code is just a demonstrarion of how the Neuronal Network was trained"""

N_BATCHES = 60000
PIXELS_PER_IMAGE = 784
SKIPPED_IMAGES = 0
if __name__ == "__main__":
    import numpy as np
    """
    Example: fine-tunes the pretrained network on a few MNIST images. This script IS NOT needed to use the app. 
    In the case that you run this script, it will create another .npz and you have to turn istrained.json to False. If you want to try it out, Go ahead.
    If you are a Linux/MacOS user you should change the paths slashes "\" to "/".
    """
    with open(r"data\MNIST\raw\train-labels-idx1-ubyte", "rb") as e:
        e.read(8)
        e.read(SKIPPED_IMAGES)
        leidos = e.read(N_BATCHES)
        d= []
        b = []
        for i in range(0, N_BATCHES):
            d.append(leidos[i])
        #print(d)



    
    with open(r"data\MNIST\raw\train-images-idx3-ubyte", "rb") as f:
        f.read(16)
        f.read(PIXELS_PER_IMAGE * SKIPPED_IMAGES)
        etc = f.read(N_BATCHES * PIXELS_PER_IMAGE)
        h = []
        for i in range(N_BATCHES):
            h.append(etc[i*PIXELS_PER_IMAGE:(i+1)*PIXELS_PER_IMAGE])
    pixels = []

    for j in h:
        pixels.append(list(j))

    clean_pixels = np.array(pixels, dtype=np.float32) / 255.0


    matrix_entry = clean_pixels.reshape(N_BATCHES, PIXELS_PER_IMAGE)
    matrix_output = d

    S = NN()
    #---Real Parameters---
    S.backward(matrix_entry, matrix_output, lr=0.04, N=1000)