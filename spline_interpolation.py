import numpy as np
import matplotlib.pyplot as plt

# calculates natural cubic splines
def natural_cubic_spline(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    n = len(x) - 1
    h = np.diff(x)

    # start by creating a tridiagonal matrix
    A = np.zeros((n + 1, n + 1))
    b = np.zeros(n + 1)

    # end points based on natural boundary conditions
    A[0, 0] = 1
    A[n, n] = 1

    # fill in the equations
    for i in range(1, n):
        A[i, i - 1] = h[i - 1]
        A[i, i] = 2 * (h[i - 1] + h[i])
        A[i, i + 1] = h[i]

        b[i] = 3 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1])

    # calculate coefficients k
    k = np.linalg.solve(A, b)

    # calc (short for calculate) the coefficients for the spline
    a = y[:-1]
    b = np.zeros(n)
    c = np.zeros(n)

    # calculate spline equations
    for i in range(n):
        b[i] = (y[i + 1] - y[i]) / h[i] - h[i] * (2 * k[i] + k[i + 1]) / 3
        c[i] = (k[i + 1] - k[i]) / (3 * h[i])

    return a, b, k[:-1], c, x

# evaluates an array of splines at arbitrary points
def evaluate_spline(x_eval, coeffs):
    a, b, c, d, x_nodes = coeffs

    x_eval = np.asarray(x_eval)
    y_eval = np.zeros_like(x_eval, dtype=float)

    for j, x in enumerate(x_eval):

        # find value in array (not necessary since x vals should be strictly increasing... but still)
        i = np.searchsorted(x_nodes, x) - 1

        # clamp to ensure valid value
        i = max(0, min(i, len(a) - 1))

        dx = x - x_nodes[i] # dx from prev node to current x value (how far through the interval are we)

        y_eval[j] = a[i] + b[i] * dx + c[i] * dx**2 + d[i] * dx**3

    return y_eval

# constructs a singular spline equation
def create_spline(x_samples, y_samples):

    # create spline
    coeffs = natural_cubic_spline(x_samples, y_samples)

    # create denser set of points to plot
    x_plot = np.linspace(x_samples[0], x_samples[-1], 500)
    y_plot = evaluate_spline(x_plot, coeffs)

    return x_plot, y_plot


def plot_spline(f, x_min, x_max, num_samples):

    # create x and y samples
    x = np.linspace(x_min, x_max, num_samples)
    y = f(x)

    x_plot, y_plot = create_spline(x, y)

    y_exact = f(x_plot)

    fig = plt.figure("Fig 1c")

    plt.plot(x_plot, y_plot, label='Interpolated Polynomials', color='blue') # plot splines
    plt.plot(x_plot, y_exact, 'k--', label='Original Function') # plot original function for comparison
    plt.scatter(x, y, color='red', zorder=5, label='Sampled Points') # plot sampled points

    plt.title("Spline Interpolation")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.xlim(x_min, x_max)
    plt.legend()
    plt.grid()
    plt.show()

# test equations

f1 = lambda x: 4 * x**2 - 8 * x * np.sin(x) + np.exp(-x)
f2 = lambda x: np.exp(np.sin(x)) - np.cos(3 * x)
f3 = lambda x: np.cosh(x) - 5 * np.atan(x) + 5 * x

# test plots

plot_spline(f1, -2, 2, 9)
plot_spline(f2, -2, 2, 9)
plot_spline(f3, -2, 2, 9)