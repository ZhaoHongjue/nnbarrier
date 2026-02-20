import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['figure.figsize'] = (8, 6)
plt.rcParams['font.size'] = 20
plt.rcParams['lines.linewidth'] = 2.4

def relu(x):
    return np.maximum(0, x)

def bent_relu(x, eps = 1e-4):
    return 0.5 * x + np.sqrt(0.25 * x**2 + eps)


if __name__ == "__main__":
    x = np.linspace(-0.10, 0.10, 100)
    y_relu = relu(x)
    y_bent_relu = bent_relu(x)

    plt.plot(x, y_relu, label='ReLU', color = 'tomato', linestyle = '--')
    plt.plot(x, y_bent_relu, label='Bent ReLU', color = 'cornflowerblue')
    plt.xlabel('$x$')
    plt.ylabel('$a(x)$')
    plt.legend()
    plt.xticks(np.arange(-0.10, 0.11, 0.05))
    plt.grid(color = 'gray', linestyle = ':', linewidth = 0.5)
    plt.savefig('activation_functions.png', bbox_inches='tight')
    plt.savefig('activation_functions.svg', bbox_inches='tight')