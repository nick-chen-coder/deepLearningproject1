import mynn as nn
import numpy as np
from struct import unpack
import gzip
import matplotlib.pyplot as plt
import pickle
model = nn.models.Model_MLP()
#model = nn.models.Model_CNN()
#model = nn.models.Model_MLP_Drop()

model.load_model(r'.\best_models\mlp\best_model.pickle')
#model.load_model(r'.\best_models\cnn\best_model.pickle')
#model.load_model(r'.\best_models\mlp_drop\best_model.pickle')
#model.load_model(r'.\best_models\mlp20\best_model.pickle')
#model.load_model(r'.\best_models\mlp_aug\best_model.pickle')
#model.load_model(r'.\best_models\mlp_aug20\best_model.pickle')
#model.load_model(r'.\best_models\mlp_auglower\best_model.pickle')
#model.load_model(r'.\best_models\mlp_auglower20\best_model.pickle')

#跑drop时取消下面注释
#model.set_training(False)

test_images_path = r'.\dataset\MNIST\t10k-images-idx3-ubyte.gz'
test_labels_path = r'.\dataset\MNIST\t10k-labels-idx1-ubyte.gz'

with gzip.open(test_images_path, 'rb') as f:
        magic, num, rows, cols = unpack('>4I', f.read(16))
        test_imgs=np.frombuffer(f.read(), dtype=np.uint8).reshape(num, 28*28)
        #跑卷积时注释上面行，取消下面行
        #test_imgs = np.frombuffer(f.read(), dtype=np.uint8).reshape(num, 1, rows, cols)
    
with gzip.open(test_labels_path, 'rb') as f:
        magic, num = unpack('>2I', f.read(8))
        test_labs = np.frombuffer(f.read(), dtype=np.uint8)

test_imgs = test_imgs / test_imgs.max()

logits = model(test_imgs)
print(nn.metric.accuracy(logits, test_labs))