from collections import counter

class vocab:
    def __init__(self,min_freq=0.01):
        self.word2idx = {"<pad>":0,"<unk>":1}
        self.idx2word = {0:"<pad>",1:"<unk>"}
        self.min_freq=min_freq
    

    def build_vocab(self,texts):
        total_docs=len(texts)
        word_counts=counter()

        for text in texts:
            unique_words=set(text.split())
            word_counts.update(unique_words)

        for word, count in word_counts.items():
            if count/total_docs>= self.min_freq:
                idx=len(self.word2idx)
                self.word2idx[word]=idx
                self.idx2word[idx]=word
     def encode(self,text):
        return [
            self.word2idx.get(word,self.word2idx["<unk>"])
            for word in text.split()
        ]
    def decode(self,indices):
        return " ".join([self.idx2word.get(i,"<unk>") for i in indices])
    

    