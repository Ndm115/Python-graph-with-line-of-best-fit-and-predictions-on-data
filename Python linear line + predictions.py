import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression

years_of_experience = [1, 2, 3, 5, 7, 8, 10, 12, 15, 18]
education_level = [0, 0, 1, 1, 0, 2, 1, 2, 1, 2]  # 0: Bachelor, 1: Master, 2: PhD
salary = [50, 55, 65, 75, 80, 95, 90, 105, 110, 125]

plt.title("Scatter Plot for Students")
plt.xlabel("Years of Experience")
plt.ylabel("Salary (in thousands of USD)")
plt.scatter(years_of_experience, salary, label="Salary vs. Experience", color="red")
plt.scatter(years_of_experience, education_level, label="Education Level", color="blue")

number_bachelor = np.array(education_level) == 0
a_bachelor_level = np.array(years_of_experience)[number_bachelor].reshape(-1, 1)
b_bachelor_level = np.array(salary)[number_bachelor]
bachelor_model = LinearRegression().fit(a_bachelor_level, b_bachelor_level)
plt.plot(a_bachelor_level, bachelor_model.predict(a_bachelor_level), color='gold', label="Regression Line for Bachelor")
print(f"Bachelor's Coefficient: {bachelor_model.coef_[0]}, Intercept: {bachelor_model.intercept_}")

number_master = np.array(education_level) == 1
a_master_level = np.array(years_of_experience)[number_master].reshape(-1, 1)
b_master_level = np.array(salary)[number_master]
master_model = LinearRegression().fit(a_master_level, b_master_level)
plt.plot(a_master_level, master_model.predict(a_master_level), color='red', label="Regression Line for Master")
print(f"Master Coefficient: {master_model.coef_[0]}, Intercept: {master_model.intercept_}")

number_phd = np.array(education_level) == 2
a_phd_level = np.array(years_of_experience)[number_phd].reshape(-1, 1)
b_phd_level = np.array(salary)[number_phd]
phd_model = LinearRegression().fit(a_phd_level, b_phd_level)
plt.plot(a_phd_level, phd_model.predict(a_phd_level), color='green', label="Regression Line for PhD")
print(f"PhD Coefficient: {phd_model.coef_[0]}, Intercept: {phd_model.intercept_}")

a_years_experience = 6
predicted_a_salary = bachelor_model.coef_[0] * a_years_experience + bachelor_model.intercept_
plt.scatter(a_years_experience, predicted_a_salary, color="brown", marker="x", label="Predicted Salary for Bachelor")

b_years_experience = 9
predicted_b_salary = phd_model.coef_[0] * b_years_experience + phd_model.intercept_
plt.scatter(b_years_experience, predicted_b_salary, color="purple", marker="o", label="Predicted Salary for PhD")

plt.legend()
plt.grid()
plt.show()
