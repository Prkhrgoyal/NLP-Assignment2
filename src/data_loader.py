import pandas as pd

def data_load(train_path, test_path):
    train=pd.read_csv(train_path)
    test=pd.read_csv(test_path)
    return train , test

def prepare_train(train):
    #randomly take out 5k
    train=train.sample(n=5000,random_state=19)

    #validation set
    val=train.sample(n=500,random_state=19)
    train=train.drop(val.index)

    return val , train

