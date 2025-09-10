from tkinter import *
from tkinter import ttk
from matplotlib.figure import Figure 
from matplotlib.backends.backend_tkagg import (FigureCanvasTkAgg,  
NavigationToolbar2Tk)
import numpy as np
from scipy.stats import t
import csv
from regression import *
import math

class App(Tk):
    def __init__(self):
        super().__init__()

        self.geometry('1880x1080')
        self.combo = None
        self.type = None
        self.text = None
        self.draw_ui()
        self.plot = self.display_plot()
        self.x = []
        self.y = []
        self.calculate()

    def draw_ui(self):
        values = ["Линейная", "Пораболическая", "Экспоненциальная"]
        self.type = StringVar(value=values[0])
        self.combobox = ttk.Combobox(values=values, textvariable=self.type, state="readonly")
        self.combobox.bind('<<ComboboxSelected>>', self.on_change)   
        self.combobox.grid(column=0, row=0, sticky=N, pady=30, padx=10)
     

        self.text = ttk.Label(self, text=f'''RSS = ? 
                                           \rTSS = ?
                                           \rESS = ?
                                           \rR² = ? ''')
        self.text.grid(row=1, column=0, pady=5)


    def display_plot(self):
        fig = Figure(figsize = (15, 10), dpi = 100) 
  
        plot1 = fig.add_subplot(111) 
  
        self.canvas = FigureCanvasTkAgg(fig, master = self)   
        self.canvas.draw()
  
        toolbar = NavigationToolbar2Tk(self.canvas, self, pack_toolbar=False) 
        toolbar.update()
        toolbar.grid(row=2, column=1, sticky=EW)
   
        self.canvas.get_tk_widget().grid(column=1, row=0, rowspan=2, sticky=E)
        return plot1

    def calculate(self):
        g = None
        match self.type.get():
            case 'Линейная':
                self.read_from_file('Salary_Data.csv')
                X, Y = self.collect_matrices()
                coef = self.solve_system(X, Y)
                g = [linear(coef[0], coef[1], i) for i in sorted(self.x)]
                ci_b0, ci_b1 = self.intervals(X, Y, coef, g)
                print(f'b0: {coef[0]}, b1: {coef[1]}')
                print(f"Доверительный интервал B_0: {ci_b0[0]} < B_0={round(coef[0], 3)} < {ci_b0[1]}, уровень значимости {ci_b0[2]}")
                print(f"Коэффициент { 'слабозначим' if 1 < ci_b0[2] <= 2 else 'значим' }")
                print()
                print(f"Доверительный интервал B_1: {ci_b1[0]} < B_1={round(coef[1], 3)} < {ci_b1[1]}, уровень значимости {ci_b1[2]}")
                print(f"Коэффициент { 'слабозначим' if ci_b1[2] <= 3 else 'значим' }")

            case 'Пораболическая':
                self.read_from_file('Ice_cream_selling_data.csv')
                X, Y = self.collect_matrices()
                coef = self.solve_system(X, Y)
                g = [parabolic(coef[0], coef[1], coef[2], i) for i in self.x]
                
            case 'Экспоненциальная':
                self.read_from_file('real_estate_longitude_price.csv')
                X, Y = self.collect_matrices()
                coef = self.solve_system(X, Y)
                g = [exp(coef[0], coef[1], i) for i in sorted(self.x)]

        self.plot.scatter(self.x, self.y)
        

        self.text.configure(text=f'''RSS = {rss(self.y, g)} 
                                           \rTSS = {tss(self.y, g)}
                                           \rESS = {ess(self.y, g)}
                                           \rR² = {rr(self.y, g)} ''')
        self.plot.plot(sorted(self.x), g, color='red')

    def intervals(self, X, Y, coef, g, alpha=0.05):
        n = len(self.x)
        count_of_beta = X.shape[1]

        sigma = rss(self.y, g) / (n - count_of_beta)
        avg = np.mean(X)
        z0 = math.sqrt(sigma*(1/n + (avg**2 / np.sum((X - avg) ** 2))))
        z1 = math.sqrt(sigma / np.sum((X - avg) ** 2))

        t_val = t.ppf(1 - alpha / 2, df=n - count_of_beta)  # Квантиль t-распределения

        b0, b1 = coef[0], coef[1]

        b0_low, b0_high, b1_low, b1_high = b0 - t_val * z0, b0 + t_val * z0, b1 - t_val * z1, b1 + t_val * z1

        s_b0 = math.sqrt((sigma * np.sum(X**2)) / (n * np.sum((X - avg) ** 2)))
        s_b1 = math.sqrt(sigma / np.sum((X - avg) ** 2))

        t_b0 = b0 / s_b0
        t_b1 = b1 / s_b1

        r = lambda v: round(v, 4)

        return (r(b0_low), r(b0_high), r(t_b0)), (r(b1_low), r(b1_high), r(t_b1))

    def read_from_file(self, filename):
        with open(filename, 'r') as f:
            csv_file = csv.reader(f)

            for line in csv_file:
                first, second = line
                self.x.append(float(first))
                self.y.append(float(second))
    
    def collect_matrices(self):
        arr = []
        arr.append(self.x)
        arr.append(self.y)
        arr = np.array(arr)
        arr = arr.T

        n, m = arr.shape
        m -= 1

        X = arr[:, :-1]
        y = arr[:, -1]

        if self.type.get() == 'Экспоненциальная':
            y = np.log(y)

        match self.type.get():
            case 'Линейная' | 'Экспоненциальная':
                X = np.hstack([np.ones((n, 1)), X])
            case 'Пораболическая':
                X = np.hstack([np.ones((n, 1)), X, X**2])

        return X, y
        

    def solve_system(self, X, y):
        A = X.T @ X
        b = X.T @ y

        beta = np.linalg.solve(A, b)

        return beta
    
    def on_change(self, event):
        self.plot.cla()
        self.canvas.draw()
        self.y = []
        self.x = []
        self.calculate()
        self.canvas.draw()

if __name__ == '__main__':
    app = App()
    app.resizable(False, False)
    app.title("Регрессии")
    app.mainloop()
