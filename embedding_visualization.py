import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Create figure with subplots
fig = plt.figure(figsize=(14, 8))

# Create a simple example
vocab_size = 5
embedding_dim = 3
batch_size = 2
sequence_length = 3

# Create embedding matrix C
np.random.seed(42)
C = np.random.randn(vocab_size, embedding_dim).round(2)

# Create input indices X
X = np.array([[0, 2, 1],
              [3, 1, 4]])

# Perform embedding lookup
emb = C[X]

# Plot 1: Embedding Matrix C
ax1 = plt.subplot(2, 3, 1)
im1 = ax1.imshow(C, cmap='RdBu', aspect='auto', vmin=-2, vmax=2)
ax1.set_title('Embedding Matrix C\n(vocab_size × embedding_dim)', fontsize=12, fontweight='bold')
ax1.set_xlabel('Embedding Dimensions')
ax1.set_ylabel('Vocabulary\n(Token IDs)')
ax1.set_xticks(range(embedding_dim))
ax1.set_yticks(range(vocab_size))
ax1.set_yticklabels([f'Token {i}' for i in range(vocab_size)])

# Add values to the heatmap
for i in range(vocab_size):
    for j in range(embedding_dim):
        ax1.text(j, i, f'{C[i,j]:.1f}', ha='center', va='center', fontsize=9)

# Plot 2: Input Indices X
ax2 = plt.subplot(2, 3, 2)
im2 = ax2.imshow(X, cmap='viridis', aspect='auto', vmin=0, vmax=vocab_size-1)
ax2.set_title('Input Indices X\n(batch × sequence)', fontsize=12, fontweight='bold')
ax2.set_xlabel('Sequence Position')
ax2.set_ylabel('Batch')
ax2.set_xticks(range(sequence_length))
ax2.set_yticks(range(batch_size))
ax2.set_yticklabels([f'Example {i}' for i in range(batch_size)])

# Add values to the heatmap
for i in range(batch_size):
    for j in range(sequence_length):
        ax2.text(j, i, f'{X[i,j]}', ha='center', va='center', fontsize=11, color='white')

# Plot 3: Arrow showing the lookup operation
ax3 = plt.subplot(2, 3, 3)
ax3.axis('off')
ax3.arrow(0.1, 0.5, 0.7, 0, head_width=0.05, head_length=0.05, fc='black', ec='black')
ax3.text(0.45, 0.6, 'C[X]', fontsize=16, fontweight='bold', ha='center')
ax3.text(0.45, 0.35, 'Lookup Operation', fontsize=12, ha='center')
ax3.set_xlim(0, 1)
ax3.set_ylim(0, 1)

# Plot 4-6: Result embeddings for each position
for pos in range(3):
    ax = plt.subplot(2, 3, 4 + pos)
    result_slice = emb[:, pos, :]
    im = ax.imshow(result_slice, cmap='RdBu', aspect='auto', vmin=-2, vmax=2)
    ax.set_title(f'Position {pos}\nembeddings', fontsize=11)
    ax.set_xlabel('Embedding Dim')
    ax.set_ylabel('Batch')
    ax.set_xticks(range(embedding_dim))
    ax.set_yticks(range(batch_size))

    # Add values
    for i in range(batch_size):
        for j in range(embedding_dim):
            ax.text(j, i, f'{result_slice[i,j]:.1f}', ha='center', va='center', fontsize=9)

    # Add annotation showing which token was looked up
    tokens_at_pos = X[:, pos]
    ax.set_yticklabels([f'Token {tokens_at_pos[i]}' for i in range(batch_size)])

plt.suptitle('Embedding Lookup: emb = C[X]', fontsize=14, fontweight='bold', y=1.02)

# Add colorbar
plt.colorbar(im1, ax=fig.get_axes()[:1], orientation='horizontal', pad=0.1, fraction=0.05)

plt.tight_layout()
plt.savefig('embedding_lookup_visualization.png', dpi=150, bbox_inches='tight')
print("Figure saved as 'embedding_lookup_visualization.png'")

print("="*60)
print("EXPLANATION:")
print("="*60)
print(f"C shape: {C.shape} (5 tokens, 3-dimensional embeddings)")
print(f"X shape: {X.shape} (2 examples, 3 positions each)")
print(f"emb shape: {emb.shape} (2 examples, 3 positions, 3 dimensions)")
print("\nThe operation C[X] looks up each index in X and retrieves")
print("the corresponding row (embedding vector) from C.")
print("\nFor example:")
print(f"- X[0,0] = {X[0,0]} → retrieves C[{X[0,0]}] = {C[X[0,0]]}")
print(f"- X[0,1] = {X[0,1]} → retrieves C[{X[0,1]}] = {C[X[0,1]]}")
print(f"- X[1,0] = {X[1,0]} → retrieves C[{X[1,0]}] = {C[X[1,0]]}")