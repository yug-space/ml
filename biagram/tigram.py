import os
import random
script_dir = os.path.dirname(os.path.abspath(__file__))
names_file = os.path.join(script_dir, 'names.txt')
words = open(names_file,'r').read().splitlines()
import torch

counts = torch.zeros(28,28,28)

chlist = sorted(set(c for w in words for c in w))
chlist = ['<S>'] + chlist + ['<E>']

lstoi = {c:i for i,c in enumerate(chlist)}
def stoi(c):
    return lstoi[c]

def itos(i):
    return chlist[i]


for w in words:
    chs = ['<S>'] + list(w) + ['<E>']
    for ch1, ch2, ch3 in zip(chs,chs[1:],chs[2:]):
        # print(ch1,ch2)
        counts[stoi(ch1),stoi(ch2),stoi(ch3)] += 1

# Convert counts to probabilities
P = counts.float()
# Avoid division by zero when normalizing
P_sum = P.sum(dim=2, keepdim=True)
P = torch.where(P_sum > 0, P / P_sum, torch.zeros_like(P))

def sample(p):
    """Sample from a probability distribution"""
    # Flatten the tensor to 1D if needed
    if len(p.shape) > 1:
        p = p.flatten()
    
    r = random.random()
    c = 0.0
    for i in range(len(p)):
        c += p[i]
        if r < c:
            return i
    return len(p) - 1

def generate_name():
    """Generate a new name using the trigram model"""
    name = []
    
    # First, generate the first character after <S>
    start_idx = stoi('<S>')
    # We need to look at all P[<S>, :, :] to find valid first characters
    # Sum over the second dimension to get P(<S>, first_char, anything)
    first_char_probs = P[start_idx].sum(dim=1)
    
    if first_char_probs.sum() == 0:
        return ""  # No valid first characters
    
    first_char_idx = sample(first_char_probs)
    first_char = itos(first_char_idx)
    
    if first_char == '<E>':
        return ""  # Name ends immediately
    
    name.append(first_char)
    
    # Now generate subsequent characters using trigram context
    prev_char = '<S>'
    current_char = first_char
    
    while True:
        prev_idx = stoi(prev_char)
        current_idx = stoi(current_char)
        # Get probabilities for next character given previous two characters
        probs = P[prev_idx, current_idx]
        
        # Check if probabilities sum to 0 (no valid transitions)
        if probs.sum() == 0:
            break
            
        # Sample next character
        next_idx = sample(probs)
        next_char = itos(next_idx)
        
        if next_char == '<E>':  # End token
            break
        
        name.append(next_char)
        prev_char = current_char
        current_char = next_char
        
        # Safety check to prevent infinite loops
        if len(name) > 50:
            break
    
    return ''.join(name)



# Generate some sample names
if __name__ == "__main__":
    print("Generated names from the bigram model:")
    for i in range(10):
        name = generate_name()
        print(f"{i+1}: {name}")


