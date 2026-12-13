#
# Template for Task 4: Federated Learning (FedSGD vs. FedAvg)
#
import numpy as np
import matplotlib.pyplot as plt

# --- Your Task --- #
# import libraries as needed
# .......
# --- end of task --- #

# -------------------------------------
# load data
# each row is one house sale: [office, split, x, y]
#   office: 1 = office A, 2 = office B, 3 = office C
#   split:  1 = training example, 0 = testing example
#   x = (floor area in square feet) / 1,000,  y = (sale price in dollars) / 100,000
data = np.loadtxt('housing_data.csv', delimiter=',')
offices = [1, 2, 3]
sample_train = {}
label_train = {}
for k in offices:
    rows = data[(data[:, 0] == k) & (data[:, 1] == 1)]
    sample_train[k] = rows[:, 2]          # x values of office k (training)
    label_train[k] = rows[:, 3]           # y values of office k (training)
rows = data[data[:, 1] == 0]
sample_test = rows[:, 2]                  # x values of all 60 testing examples
label_test = rows[:, 3]                   # y values of all 60 testing examples
# count-weight of each office: n_k / N
N = sum(len(sample_train[k]) for k in offices)
weight = {k: len(sample_train[k]) / N for k in offices}
# -------------------------------------

# -------------------------------------
# fixed settings (do not change)
num_round = 30         # communication rounds
num_local = 5          # local updates per office in each FedAvg round
rate = 0.05            # learning rate
# -------------------------------------

# -------------------------------------
# given functions
def gradient(w, b, x, y):
    # full-batch gradient of the mean squared error at (w, b) on the examples (x, y)
    e = w * x + b - y
    gw = 2 * np.mean(e * x)
    gb = 2 * np.mean(e)
    return gw, gb

def rmse(w, b, x, y):
    # root mean squared error in dollars
    return np.sqrt(np.mean((w * x + b - y) ** 2)) * 100000
# -------------------------------------


# --- Your Task --- #
# implement ONE round of FedSGD
# input: the current shared model (w, b)
# every office computes the gradient on ITS OWN training examples at (w, b) and sends it
# the server forms the count-weighted average of the gradients (use weight[k])
# and applies ONE update:  new = old - rate * averaged gradient
# output: the new shared model (w, b)
def fedsgd_round(w, b):
    w_avg = 0.0
    b_avg = 0.0
    for k in offices:
        gw, gb = gradient(w, b, sample_train[k], label_train[k])
        # gradients weighted average
        w_avg += weight[k] * gw
        b_avg += weight[k] * gb
    #doing one round
    w = w - rate * w_avg
    b = b - rate * b_avg
    return w, b
# --- end of task --- #


# --- Your Task --- #
# implement ONE round of FedAvg
# input: the current shared model (w, b) and the number of local updates
# every office starts from (w, b) and performs `local_steps` local updates on ITS OWN training examples
# (each update: new = old - rate * gradient), then sends its parameters (w, b)
# the server forms the count-weighted average of the parameters (use weight[k])
# do NOT apply another update after averaging
# output: the new shared model (w, b)
def fedavg_round(w, b, local_steps):
    # accumulators for the server's count-weighted average of client parameters
    w_new = 0.0
    b_new = 0.0

    for k in offices:
        # start office k from a local copy of the shared model so we don't overwrite (w, b)
        wk, bk = w, b

        # run local gradient descent updates using only office k's training examples
        for _ in range(local_steps):
            gw, gb = gradient(wk, bk, sample_train[k], label_train[k])
            wk = wk - rate * gw
            bk = bk - rate * gb

        # add office k's updated parameters into the weighted average (weight[k] = n_k / N)
        w_new += weight[k] * wk
        b_new += weight[k] * bk

    # the weighted average becomes the new shared model
    return w_new, b_new
# --- end of task --- #


# -------------------------------------
# the following code runs both methods from (w, b) = (0, 0),
# evaluates the testing error after each round, prints the numbers
# for Table 1 and Table 2 and plots Figure 1
def run(method, rounds, local_steps=num_local):
    w, b = 0.0, 0.0
    er_test = []
    for r in range(rounds):
        if method == 'fedsgd':
            w, b = fedsgd_round(w, b)
        else:
            w, b = fedavg_round(w, b, local_steps)
        er_test.append(rmse(w, b, sample_test, label_test))
    return w, b, er_test

w_sgd, b_sgd, er_fedsgd = run('fedsgd', num_round)
w_avg, b_avg, er_fedavg = run('fedavg', num_round)

print("Table 1: testing RMSE in dollars after each round")
print("round   FedSGD   FedAvg")
for r in [1, 5, 10, 30]:
    print("%5d  %7.0f  %7.0f" % (r, er_fedsgd[r - 1], er_fedavg[r - 1]))
print()
print("Table 2: communication rounds and full-batch gradient evaluations per office")
print("FedSGD, main run:                 rounds =", num_round, "  gradient evaluations =", num_round)
print("FedAvg, main run:                 rounds =", num_round, "  gradient evaluations =", num_round * num_local)
# matched computation: FedSGD for num_round * num_local rounds
w_m, b_m, er_matched = run('fedsgd', num_round * num_local)
print("FedSGD, matched-computation run:  rounds =", num_round * num_local, "  gradient evaluations =", num_round * num_local, "  final RMSE = %.0f" % er_matched[-1])
print()
# check: FedAvg with ONE local update must equal FedSGD round for round
w_1, b_1, er_one = run('fedavg', num_round, local_steps=1)
print("FedAvg with ONE local update equals FedSGD:", np.allclose(er_one, er_fedsgd, atol=1e-6))
print("Per-office RMSE of the final FedAvg model:",
      {'ABC'[k - 1]: round(rmse(w_avg, b_avg, data[(data[:, 0] == k) & (data[:, 1] == 0), 2], data[(data[:, 0] == k) & (data[:, 1] == 0), 3])) for k in offices})

plt.figure()
plt.plot(range(1, num_round + 1), er_fedsgd, label='FedSGD (1 gradient evaluation per round)')
plt.plot(range(1, num_round + 1), er_fedavg, label='FedAvg (5 local updates per round)')
plt.xlabel('Communication Round')
plt.ylabel('Testing RMSE ($)')
plt.legend()
plt.tight_layout()
plt.savefig('hw_task4_fig1.png', dpi=150)   # Figure 1 for your report is saved in the same folder
try:
    plt.show()
except Exception:
    pass                                     # some IDE plot windows fail with new Matplotlib; the PNG above is already saved
# -------------------------------------
