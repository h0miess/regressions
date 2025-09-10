from math import e

linear = lambda b0, b1, x: b0 + b1*x

parabolic = lambda b0, b1, b2, x: b0 + b1*x + b2*x*x

exp = lambda b0, b1, x: e**(b0 + b1*x)

def rss(y, y_p):
    rss = 0
    for i in range(len(y)):
        rss += (y[i] - y_p[i]) ** 2

    return round(rss, 2)

def ess(y, y_p):
    ess = 0
    avg = sum(y) / len(y)
    for i in range(len(y)):
        ess += (y_p[i] - avg) ** 2

    return round(ess, 2)

def tss(y, y_p):
    return round(rss(y, y_p) + ess(y, y_p), 2)

def rr(y, y_p):
    return round(ess(y, y_p) / tss(y, y_p), 2)