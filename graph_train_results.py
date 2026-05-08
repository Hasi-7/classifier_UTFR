import matplotlib.pyplot as plt
import re

# Parse the run2.txt file
epochs = []
train_losses = []
val_losses = []
val_accs = []

with open('run2.txt', 'r') as f:
    for line in f:
        # Extract data using regex
        match = re.search(r'Epoch (\d+)/\d+ \| Train Loss: ([\d.]+) \| Val Loss: ([\d.]+) \| Val Acc: ([\d.]+)', line)
        if match:
            epochs.append(int(match.group(1)))
            train_losses.append(float(match.group(2)))
            val_losses.append(float(match.group(3)))
            val_accs.append(float(match.group(4)))

# Create figure with 3 subplots
fig, axes = plt.subplots(3, 1, figsize=(10, 12))
fig.suptitle('Training Results - 300 Epochs', fontsize=16, fontweight='bold')

# Plot 1: Training Loss
axes[0].plot(epochs, train_losses, color='blue', linewidth=1.5)
axes[0].set_xlabel('Epoch', fontsize=12)
axes[0].set_ylabel('Train Loss', fontsize=12)
axes[0].set_title('Training Loss over Epochs', fontsize=14)
axes[0].grid(True, alpha=0.3)

# Plot 2: Validation Loss
axes[1].plot(epochs, val_losses, color='red', linewidth=1.5)
axes[1].set_xlabel('Epoch', fontsize=12)
axes[1].set_ylabel('Validation Loss', fontsize=12)
axes[1].set_title('Validation Loss over Epochs', fontsize=14)
axes[1].grid(True, alpha=0.3)

# Plot 3: Validation Accuracy
axes[2].plot(epochs, val_accs, color='green', linewidth=1.5)
axes[2].set_xlabel('Epoch', fontsize=12)
axes[2].set_ylabel('Validation Accuracy', fontsize=12)
axes[2].set_title('Validation Accuracy over Epochs', fontsize=14)
axes[2].grid(True, alpha=0.3)

# Adjust layout to prevent overlap
plt.tight_layout()

# Save the figure
plt.savefig('training_results.png', dpi=300, bbox_inches='tight')
print("Graph saved as 'training_results.png'")

# Show the plot
plt.show()
