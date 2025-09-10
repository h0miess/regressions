import numpy as np
from fractions import Fraction

f = lambda x: round(x, 3)
f_vec = np.vectorize(f)

def remove_dependent_columns(x):
    U, S, Vt = np.linalg.svd(x)
    
    tolerance = 1e-10
    rank = np.sum(S > tolerance)

    independent_columns = x[:, :rank]
    
    return independent_columns

def get_centering_matrix(n):
    return np.ones(n) * (1/n)

def get_p_matrix(X):
    return X @ np.linalg.inv(X.T @ X) @ X.T

def rss(X, Y):
    n = Y.shape[0]
    return (f_vec(Y.T @ (np.eye(n) - get_p_matrix(X)) @ Y))[0][0]

def tss(Y):
    n = Y.shape[0]
    return (f_vec(Y.T @ (np.eye(n) - get_centering_matrix(n)) @ Y))[0][0]

def ess(X, Y):
    n = Y.shape[0]
    return (f_vec(Y.T @ (get_p_matrix(X) - get_centering_matrix(n)) @ Y))[0][0]


def many_regr(x, y):
    beta = np.linalg.inv(x.T @ x) @ (x.T @ y)
    return f_vec(beta)

def frishi(x1, x2, y):
    n = x1.shape[0]

    p1 = x1 @ np.linalg.inv(x1.T @ x1) @ x1.T
    m1 = np.eye(n) - p1
    m1x2 = m1 @ x2
    m1y = m1 @ y
    alpha2 = np.linalg.inv(m1x2.T @ m1x2) @ (m1x2.T @ m1y)

    p2 = x2 @ np.linalg.inv(x2.T @ x2) @ x2.T
    m2 = np.eye(n) - p2
    m2x1 = m2 @ x1
    m2y = m2 @ y
    alpha1 = np.linalg.inv(m2x1.T @ m2x1) @ (m2x1.T @ m2y)

    return (f_vec(alpha1), f_vec(alpha2))