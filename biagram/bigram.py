import os
import random
script_dir = os.path.dirname(os.path.abspath(__file__))
names_file = os.path.join(script_dir, 'names.txt')
words = open(names_file,'r').read().splitlines()
import torch

counts = torch.zeros(28,28)

chlist = sorted(set(c for w in words for c in w))
chlist = ['<S>'] + chlist + ['<E>']

lstoi = {c:i for i,c in enumerate(chlist)}
def stoi(c):
    return lstoi[c]

def itos(i):
    return chlist[i]


for w in words:
    chs = ['<S>'] + list(w) + ['<E>']
    for ch1, ch2 in zip(chs,chs[1:]):
        # print(ch1,ch2)
        counts[stoi(ch1),stoi(ch2)] += 1

# Convert counts to probabilities
P = counts.float()
P /= P.sum(dim=1, keepdim=True)  # Normalize each row to sum to 1

def sample(p):
    r = random.random()
    c = 0.0
    for i in range(len(p)):
        c += p[i]
        if r < c:
            return i
    return len(p) - 1

def generate_name():
    """Generate a new name using the bigram model"""
    name = []
    current_char = '<S>'  # Start token
    
    while True:
        current_idx = stoi(current_char)
        # Get probabilities for next character given current character
        probs = P[current_idx]
        # Sample next character
        next_idx = sample(probs)
        next_char = itos(next_idx)
        
        if next_char == '<E>':  # End token
            break
        
        name.append(next_char)
        current_char = next_char
    
    return ''.join(name)



# Generate some sample names
if __name__ == "__main__":
    print("Generated names from the bigram model:")
    for i in range(10):
        name = generate_name()
        print(f"{i+1}: {name}")


