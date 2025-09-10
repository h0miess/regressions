import numpy as np
import csv
import calc

np.set_printoptions(suppress=True)


x = np.array([[]])
y = np.array([[]])   

y_arr = []
x1_arr = []
x2_arr = []
x3_arr = []
x4_arr = []
x5_arr = []
x6_arr = []

with open('real_estate.csv', "r") as f:
    csv_file = csv.reader(f)
    
    for line in csv_file:
        num, x1, x2, x3, x4, x5, x6, y = line
        y_arr.append(float(y))
        x1_arr.append(float(x1))
        x2_arr.append(float(x2))
        x3_arr.append(float(x3))
        x4_arr.append(float(x4))
        x5_arr.append(float(x5))
        x6_arr.append(float(x6))

    y = np.array([y_arr]).T
    x1_arr = np.array([x1_arr]).T
    x2_arr = np.array([x2_arr]).T
    x3_arr = np.array([x3_arr]).T
    x4_arr = np.array([x4_arr]).T
    x5_arr = np.array([x5_arr]).T
    x6_arr = np.array([x6_arr]).T
    n = len(y_arr)
    print('Count of data:')
    print(n)
    x = np.hstack(
        [np.ones((n, 1)), x1_arr, x2_arr, x3_arr, x4_arr, x5_arr, x6_arr]
    )

x = calc.remove_dependent_columns(x)
beta = calc.many_regr(x, y)
print(' ')
print("beta:")
print(beta)

rss, tss, ess = calc.rss(x, y), calc.tss(y), calc.ess(x, y)
print(
    f"""
    \rRSS = {rss}
    \rTSS = {tss}
    \rESS = {ess}
    \rR² = {round(ess/tss, 4)}
    """
)

x1 = x[:, :3] # берем первые 3 столбца
x2 = x[:, 3:] # берем последние 4 столбца

alphas = calc.frishi(x1, x2, y)
print('alpha1')
print(alphas[0])
print('alpha2')
print(alphas[1])
