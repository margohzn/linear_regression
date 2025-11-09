from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
import numpy as np 
import matplotlib.pyplot as plt
"""
#data that will be used
X = np.array([[1],[2],[3],[4],[5]]) #2D list of the hours studied, indapendant variable 
Y = np.array([[30], [40], [50], [60], [70]]) #2D list of marks earned, dependant variable 

#creating and training a model 
model = LinearRegression() #object from class
model.fit(X,Y)

#predicting scores for 6 hours 
prediction1 = model.predict([[6]])
print(f"Predicted marks for 6 hour stidying: {prediction1}")

prediction2 = model.predict([[3.5]])
print(f"Predicted marks for 3 hours 30 minutes studying: {prediction2}")"""

X = np.arange(1,11)
#Y = np.random.randint(10,15,10)
Y = np.array([23, 26, 27, 34, 38, 39, 45, 47, 48, 50])

plt.scatter(X,Y, c = "blue")
plt.show()

#find line of best fit
#m = sum((xi-mean(x)) * (yi-mean(y))) / sum((xi – mean(x))^2)
#c = mean(y) – m * mean(x)

x_mean = np.mean(X)
y_mean = np.mean(Y)

m = np.sum((X-x_mean) * (Y-y_mean)) / np.sum((X-x_mean)**2)
c = y_mean - m * x_mean

print(f"The slop of the line is {m}")
print(f"The intercept of the line is {c}")

predicted_y = m*X + c

plt.plot(X, predicted_y, "g-o")
plt.scatter(X,Y, c = "blue")
plt.show()

#evaluating the model
#RMSE - Root Mean Squared Error sqrt( sum( (p – yi)^2 )/n )

rmse = np.sqrt(np.mean((predicted_y - Y)**2))
print(rmse)

X = X.reshape(-1,1)

model = LinearRegression() #object from class
model.fit(X,Y)

print(model.coef_)
print(model.intercept_)

predicted_y2 = model.predict(X)

rmse = root_mean_squared_error(Y, predicted_y2)
print(f"ML {rmse}")