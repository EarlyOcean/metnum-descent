import numpy as np

X = np.array([
   #[   x1,  x2,  x3]
    [0.75,  0.6, 0.9], # i1
    [0.5,   0.6, 0.8], # i2
    [0.625, 0.2, 0.9]  # i3
])

y = np.array([0.92, 0.7, 0.85])

w = np.array([0.0, 0.0, 0.0])
b = 0.0

alpha = 0.01
epochs = 1000

n = len(y)

for epoch in range(epochs):
    y_pred = X.dot(w) + b
    
    #loss = np.mean((y - y_pred) ** 2)
    loss = np.sum((y - y_pred) ** 2)
    
    #dw = (-2/n) * X.T.dot(y - y_pred)
    #db = (-2/n) * np.sum(y - y_pred)
    dw = -2 * X.T.dot(y - y_pred)
    db = -2 * np.sum(y - y_pred)

    j = X.dot(dw) + db

    alpha = (np.sum(X.dot(j).dot(w)) + b * np.sum(j) - np.sum(y.T.dot(j))) / (np.sum(X.dot(j).dot(dw)) + db * np.sum(j))

    if epoch == 1:
        print("X[0,1]", X[0, 1])
        print("y_pred: ", y_pred)
        print("y: ", y)
        print("dw: ", dw)
        print("db: ", db)
    
    w -= alpha * dw
    b -= alpha * db
    
    if epoch <= 10 or epoch % 100 == 0:
        print(f"Epoch {epoch}, Loss: {loss:.6f}")
        print("Predicted y:", y_pred)

x_missing = np.array([0.675, 0.4, 0.85])
y_pred_missing = x_missing.dot(w) + b

print("\nFinal weights:", w)
print("Final bias:", b)
print("Predicted missing y:", y_pred_missing)