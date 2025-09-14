words = open('names.txt','r').read().splitlines()

import torch
import torch.nn.functional as F

def cross_entropy(logits,Y): 
    logits_max = logits.max(1, keepdim=True)[0]
    logits_stable = logits - logits_max

    counts = logits_stable.exp()
    prob = counts/counts.sum(1,keepdim=True)

    return -(prob[torch.arange(len(Y)),Y]).log().mean()


#building dataset for block size 3
block_size = 4
chars = sorted(list(set(''.join(words))))
vocab_size = len(chars)

#creating a mapping of characters to integers
stoi = {s:i+1 for i,s in enumerate(chars)}
stoi['.'] = 0
itos = {i:s for s,i in stoi.items()}

x, y = [], []

for w in words:
    context = [0] * block_size
    for ch in w + '.':
        ix = stoi[ch]
        x.append(context)
        y.append(ix)
        # print(''.join(itos[i] for i in context), '->', itos[ix])
        context = context[1:] + [ix]

X = torch.tensor(x)
Y = torch.tensor(y)

# Create train/validation/test splits (80/10/10)
n = X.shape[0]
n_train = int(0.8 * n)
n_val = int(0.1 * n)

indices = torch.randperm(n)
Xtr, Ytr = X[indices[:n_train]], Y[indices[:n_train]]
Xval, Yval = X[indices[n_train:n_train+n_val]], Y[indices[n_train:n_train+n_val]]
Xtest, Ytest = X[indices[n_train+n_val:]], Y[indices[n_train+n_val:]]

print(f'Train: {Xtr.shape[0]} samples')
print(f'Val: {Xval.shape[0]} samples')
print(f'Test: {Xtest.shape[0]} samples')
C = torch.randn((27,3)) * 0.01
emb = C[X]

W1 = torch.randn((6,300)) * 0.01
b1 = torch.randn(300) * 0.01


W2 = torch.randn((300,27)) * 0.01
b2 = torch.randn(27) * 0.01


parameters = [C,W1,b1,W2,b2]

for p in parameters:
    p.requires_grad = True




# training loop
for i in range(10000):
    # forward pass on training set
    emb = C[Xtr]
    h = torch.tanh(emb.view(-1,6) @ W1 + b1)
    logits = h @ W2 + b2
    loss = cross_entropy(logits, Ytr)

    # backward pass
    for p in parameters:
        p.grad = None
    loss.backward()

    # update parameters
    for p in parameters:
        if i > 1000:
            p.data += -1*p.grad
        else:
            p.data += -0.5*p.grad

    # print progress
    if i % 1000 == 0:
        # evaluate on validation set
        with torch.no_grad():
            emb_val = C[Xval]
            h_val = torch.tanh(emb_val.view(-1,6) @ W1 + b1)
            logits_val = h_val @ W2 + b2
            val_loss = cross_entropy(logits_val, Yval)
        print(f'Step {i}: train loss {loss:.4f}, val loss {val_loss:.4f}') 


