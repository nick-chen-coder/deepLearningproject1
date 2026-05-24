import numpy as np
import os
from tqdm import tqdm

class RunnerM():
    """
    This is an exmaple to train, evaluate, save, load the model. However, some of the function calling may not be correct
    due to the different implementation of those models.
    """
    def __init__(self, model, optimizer, metric, loss_fn, batch_size=32, scheduler=None):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.metric = metric
        self.scheduler = scheduler
        self.batch_size = batch_size

        self.train_scores = []
        self.dev_scores = []
        self.train_loss = []
        self.dev_loss = []

    def train(self, train_set, dev_set, **kwargs):

        num_epochs = kwargs.get("num_epochs", 0)
        log_iters = kwargs.get("log_iters", 100)
        save_dir = kwargs.get("save_dir", "best_model")

        os.makedirs(save_dir, exist_ok=True)

        best_score = 0
        last_dev_score = 0
        last_dev_loss = 0

        for epoch in range(num_epochs):
            X, y = train_set

            assert X.shape[0] == y.shape[0]

            idx = np.random.permutation(range(X.shape[0]))

            X = X[idx]
            y = y[idx]

            for iteration in range(int(X.shape[0] / self.batch_size) + 1):
                train_X = X[iteration * self.batch_size : (iteration+1) * self.batch_size]
                train_y = y[iteration * self.batch_size : (iteration+1) * self.batch_size]

                logits = self.model(train_X)
                trn_loss = self.loss_fn(logits, train_y)
                self.train_loss.append(trn_loss)

                trn_score = self.metric(logits, train_y)
                self.train_scores.append(trn_score)

                # the loss_fn layer will propagate the gradients.
                self.loss_fn.backward()

                self.optimizer.step()
                if self.scheduler is not None:
                    self.scheduler.step()

                if (iteration) % log_iters == 0:
                    last_dev_score, last_dev_loss = self.evaluate(dev_set)

                    print(f"epoch: {epoch}, iteration: {iteration}")
                    print(f"[Train] loss: {trn_loss}, score: {trn_score}")
                    print(f"[Dev] loss: {last_dev_loss}, score: {last_dev_score}")

                    if last_dev_score > best_score:
                        save_path = os.path.join(save_dir, 'best_model.pickle')
                        self.save_model(save_path)
                        print(f"best accuracy performence has been updated: {best_score:.5f} --> {last_dev_score:.5f}")
                        best_score = last_dev_score

                self.dev_scores.append(last_dev_score)
                self.dev_loss.append(last_dev_loss)

        # final evaluation at end of training
        dev_score, dev_loss = self.evaluate(dev_set)
        if dev_score > best_score:
            save_path = os.path.join(save_dir, 'best_model.pickle')
            self.save_model(save_path)
            print(f"best accuracy performence has been updated: {best_score:.5f} --> {dev_score:.5f}")
            best_score = dev_score
        self.best_score = best_score

    def evaluate(self, data_set):
        X, y = data_set
        batch_size = self.batch_size
        num_samples = X.shape[0]
        logits_list = []
        for i in range(0, num_samples, batch_size):
            batch_X = X[i:i+batch_size]
            logits_list.append(self.model(batch_X))
        all_logits = np.concatenate(logits_list, axis=0)
        loss = self.loss_fn(all_logits, y)
        score = self.metric(all_logits, y)
        return score, loss

    def save_model(self, save_path):
        self.model.save_model(save_path)

 