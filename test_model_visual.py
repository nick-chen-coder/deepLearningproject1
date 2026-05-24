import mynn as nn
import numpy as np
from struct import unpack
import gzip
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

model = nn.models.Model_MLP()
#model = nn.models.Model_CNN()
#model = nn.models.Model_MLP_Drop()

#model.load_model(r'.\best_models\mlp\best_model.pickle')
#model.load_model(r'.\best_models\cnn\best_model.pickle')
#model.load_model(r'.\best_models\mlp_drop\best_model.pickle')
model.load_model(r'.\best_models\mlp20\best_model.pickle')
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

test_imgs = test_imgs / 255.0

logits = model(test_imgs)
preds = np.argmax(logits, axis=1)

acc = np.mean(preds == test_labs)
print(f"Test Accuracy: {acc:.4f} ({acc*100:.2f}%)")

error_mask = (preds != test_labs)
error_indices = np.where(error_mask)[0]
print(f"Total errors: {len(error_indices)} / {len(test_labs)}")

cm = confusion_matrix(test_labs, preds)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=range(10))
disp.plot(cmap='Blues')
plt.title("Confusion Matrix - MLP_Aug")
plt.savefig("confusion_matrix_mlp_aug.png", dpi=150)
plt.show()

print("\nMost confused class pairs:")
for i in range(10):
    for j in range(10):
        if i != j and cm[i, j] > 0:
            print(f"  True {i} -> Pred {j}: {cm[i, j]} times")

n_samples = min(25, len(error_indices))
fig, axes = plt.subplots(5, 5, figsize=(10, 10))
axes = axes.ravel()
for idx, err_idx in enumerate(error_indices[:n_samples]):
    img = test_imgs[err_idx].reshape(28, 28)
    true_lab = test_labs[err_idx]
    pred_lab = preds[err_idx]
    axes[idx].imshow(img, cmap='gray')
    axes[idx].set_title(f"True:{true_lab} Pred:{pred_lab}", fontsize=9)
    axes[idx].axis('off')
for idx in range(n_samples, len(axes)):
    axes[idx].axis('off')
plt.tight_layout()
plt.savefig("error_samples_mlp_aug.png", dpi=150)
plt.show()