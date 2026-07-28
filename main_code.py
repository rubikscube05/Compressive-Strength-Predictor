import os  
import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt  
import tkinter as tk  
from tkinter import messagebox  

filename = 'concrete_data.csv'

if os.path.exists(filename):
  
    data = pd.read_csv(filename)
else:

    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/concrete/compressive/Concrete_Data.xls"
    
    data = pd.read_excel(url)
  
    data.columns = ['Cement', 'Blast_Furnace_Slag', 'Fly_Ash', 'Water', 
                    'Superplasticizer', 'Coarse_Aggregate', 'Fine_Aggregate', 
                    'Age', 'Compressive_Strength']
    
    data.to_csv(filename, index=False)

X_data = []
for row in data.values:
    ingredients = row[:-1]
    X_data.append(ingredients)
X_data = np.array(X_data)

Y_data = []
for row in data.values:
    strength = row[-1]
    Y_data.append(strength)
Y_data = np.array(Y_data).reshape(-1, 1)






np.random.seed(42)
total = len(X_data)

indices = list(range(total))
np.random.shuffle(indices)

split_point = int(total * 0.8)

train_idx = indices[:split_point]
test_idx = indices[split_point:]

X_train = []
Y_train = []
for i in train_idx:
    X_train.append(X_data[i])
    Y_train.append(Y_data[i])
X_train = np.array(X_train)
Y_train = np.array(Y_train)


X_test = []
Y_test = []
for i in test_idx:
    X_test.append(X_data[i])
    Y_test.append(Y_data[i])
X_test = np.array(X_test)
Y_test = np.array(Y_test)

print(f"Train samples: {len(X_train)}")
print(f"Test samples: {len(X_test)}")



means = []
for col in range(X_train.shape[1]):
    total = 0
    for row in range(X_train.shape[0]):
        total = total + X_train[row][col]
    mean = total / X_train.shape[0]
    means.append(mean)
means = np.array(means)

stds = []
for col in range(X_train.shape[1]):
    total = 0
    for row in range(X_train.shape[0]):
        diff = X_train[row][col] - means[col]
        total = total + (diff * diff)
    std = np.sqrt(total / X_train.shape[0])
    if std == 0:
        std = 0.00001
    stds.append(std)
stds = np.array(stds)

X_train_norm = np.zeros_like(X_train)
for i in range(X_train.shape[0]):
    for j in range(X_train.shape[1]):
        X_train_norm[i][j] = (X_train[i][j] - means[j]) / stds[j]


X_test_norm = np.zeros_like(X_test)
for i in range(X_test.shape[0]):
    for j in range(X_test.shape[1]):
        X_test_norm[i][j] = (X_test[i][j] - means[j]) / stds[j]



relationships = np.cov(X_train_norm, rowvar=False)

special_numbers, special_directions = np.linalg.eigh(relationships)

order = np.argsort(special_numbers)[::-1]
sorted_directions = special_directions[:, order]

data_2D = np.dot(X_train_norm, sorted_directions[:, :2])


def group_similar_recipes(data, how_many_groups=3):
    random_indices = np.random.choice(len(data), how_many_groups, replace=False)
    centers = data[random_indices]
    
    for attempt in range(100):
        groups = []
        
        for recipe in data:
            distances = []
            for center in centers:
                diff = recipe - center
                squared = diff * diff
                summed = np.sum(squared)
                distance = np.sqrt(summed)
                distances.append(distance)
            
            closest = np.argmin(distances)
            groups.append(closest)
        
        groups = np.array(groups)
        
        new_centers = []
        for i in range(how_many_groups):
            recipes_in_group = data[groups == i]
            
            if len(recipes_in_group) > 0:
                center = np.mean(recipes_in_group, axis=0)
                new_centers.append(center)
            else:
                new_centers.append(centers[i])
        
        new_centers = np.array(new_centers)
        
        if np.allclose(centers, new_centers):
            break
            
        centers = new_centers
    
    return groups


recipe_groups = group_similar_recipes(X_train_norm, how_many_groups=3)


def calculate_error_RMSE(real_values, predictions):
    differences = real_values - predictions
    squared_differences = differences ** 2
    average_squared_diff = np.mean(squared_differences)
    rmse = np.sqrt(average_squared_diff)
    return rmse

def calculate_error_MAE(real_values, predictions):
    differences = real_values - predictions
    absolute_differences = np.abs(differences)
    mae = np.mean(absolute_differences)
    return mae

def calculate_score_R2(real_values, predictions):
    real_average = np.mean(real_values)
    total_variation = np.sum((real_values - real_average) ** 2)
    
    prediction_errors = np.sum((real_values - predictions) ** 2)
    
    r2 = 1 - (prediction_errors / total_variation)
    return r2

def print_model_score(model_name, real_values, predictions):
    rmse = calculate_error_RMSE(real_values, predictions)
    mae = calculate_error_MAE(real_values, predictions)
    r2 = calculate_score_R2(real_values, predictions)
    print(f"{model_name}:")
    print(f"  RMSE = {rmse:.2f}")
    print(f"  MAE = {mae:.2f} ")
    print(f"  R2 = {r2:.4f} ")

print("\nTraining Model 1: Linear Regression.")

ones_column_train = np.ones((len(X_train_norm), 1))
X_train_with_ones = np.c_[ones_column_train, X_train_norm]

ones_column_test = np.ones((len(X_test_norm), 1))
X_test_with_ones = np.c_[ones_column_test, X_test_norm]


A = X_train_with_ones.T @ X_train_with_ones
B = X_train_with_ones.T @ Y_train
line_parameters = np.linalg.pinv(A) @ B


linear_predictions = X_test_with_ones @ line_parameters


print_model_score("Linear Regression", Y_test, linear_predictions)

print("\nTraining Model 2: K-Nearest Neighbors")

def find_similar_recipes(train_data, train_answers, test_data, k=5):
    predictions = []
  
    for test_recipe in test_data:
        distance_list = []
        
        for i in range(len(train_data)):
            train_recipe = train_data[i]
            
            distance = 0
            for j in range(len(test_recipe)):
                difference = train_recipe[j] - test_recipe[j]
                distance = distance + (difference * difference)
            distance = np.sqrt(distance)
            
            distance_list.append(distance)
        
        distance_list = np.array(distance_list)
        
        sorted_indices = np.argsort(distance_list)
        closest_5 = sorted_indices[:k]
        
        
        strength_sum = 0
        for index in closest_5:
            strength_sum = strength_sum + train_answers[index][0]
        
        
        average_strength = strength_sum / k
        predictions.append(average_strength)
    
    predictions = np.array(predictions)
    predictions = predictions.reshape(-1, 1)
    return predictions


knn_predictions = find_similar_recipes(X_train_norm, Y_train, X_test_norm, k=5)

print_model_score("K-Nearest Neighbors", Y_test, knn_predictions)

print("\nTraining Model 3: Neural Network ")


number_of_inputs = 8
number_of_neurons = 32
number_of_outputs = 1

np.random.seed(42)

weights_layer1 = np.random.randn(number_of_inputs, number_of_neurons) * 0.5
bias_layer1 = np.zeros((1, number_of_neurons))
weights_layer2 = np.random.randn(number_of_neurons, number_of_outputs) * 0.1
bias_layer2 = np.zeros((1, number_of_outputs))

def activate_neurons(x):
    return np.maximum(0, x)

def activation_slope(x):
    return (x > 0).astype(float)

learning_speed = 0.005
training_rounds = 5000
sample_count = len(Y_train)

print("Trainng")

for round in range(training_rounds):
    
    hidden_values = np.dot(X_train_norm, weights_layer1) + bias_layer1
    hidden_activated = activate_neurons(hidden_values)
 
    predictions = np.dot(hidden_activated, weights_layer2) + bias_layer2
    
  
    errors = predictions - Y_train
    
    
    gradient_w2 = np.dot(hidden_activated.T, errors) / sample_count
    gradient_b2 = np.sum(errors, axis=0, keepdims=True) / sample_count
    
    
    errors_hidden = np.dot(errors, weights_layer2.T)
    errors_hidden = errors_hidden * activation_slope(hidden_values)
    gradient_w1 = np.dot(X_train_norm.T, errors_hidden) / sample_count
    gradient_b1 = np.sum(errors_hidden, axis=0, keepdims=True) / sample_count
    
    
    weights_layer1 = weights_layer1 - learning_speed * gradient_w1
    bias_layer1 = bias_layer1 - learning_speed * gradient_b1
    weights_layer2 = weights_layer2 - learning_speed * gradient_w2
    bias_layer2 = bias_layer2 - learning_speed * gradient_b2
    
    
    if (round + 1) % 1000 == 0:
        print(f"  Completed {round + 1} traiing ")

print(" traning complate!")

test_hidden = np.dot(X_test_norm, weights_layer1) + bias_layer1
test_hidden_activated = activate_neurons(test_hidden)
neural_predictions = np.dot(test_hidden_activated, weights_layer2) + bias_layer2


print_model_score("Neural Network", Y_test, neural_predictions)

print("\nCombining all models...")


combined_predictions = (0.70 * neural_predictions + 
                        0.20 * knn_predictions + 
                        0.10 * linear_predictions)



def show_graphs():
    
    
    plt.figure(figsize=(12, 10))
   
    plt.subplot(2, 2, 1)
    plt.scatter(Y_test, linear_predictions, alpha=0.5, color='blue')
  
    min_val = Y_test.min()
    max_val = Y_test.max()
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfect Prediction')
    plt.title('Linear Regression Model')
    plt.xlabel('Real Strength (MPa)')
    plt.ylabel('Predicted Strength (MPa)')
    plt.legend()
   
    plt.subplot(2, 2, 2)
    plt.scatter(Y_test, knn_predictions, alpha=0.5, color='green')
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfect Prediction')
    plt.title('K-Nearest Neighbors Model')
    plt.xlabel('Real Strength (MPa)')
    plt.ylabel('Predicted Strength (MPa)')
    plt.legend()
    
  
    plt.subplot(2, 2, 3)
    plt.scatter(Y_test, neural_predictions, alpha=0.5, color='purple')
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfect Prediction')
    plt.title('Neural Network Model')
    plt.xlabel('Real Strength (MPa)')
    plt.ylabel('Predicted Strength (MPa)')
    plt.legend()
  
    plt.subplot(2, 2, 4)
    plt.scatter(Y_test, combined_predictions, alpha=0.5, color='orange')
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfect Prediction')
    plt.title('Combined Model (Best!)')
    plt.xlabel('Real Strength (MPa)')
    plt.ylabel('Predicted Strength (MPa)')
    plt.legend()
    
    plt.tight_layout()
  
    plt.show()

def create_prediction_window():
   
    
    print("\n" + "="*50)
  
    print("="*50)
    
    # Create the main window
    main_window = tk.Tk()
    main_window.title("Concrete Strength Calculator")
    main_window.geometry("500x600")
    main_window.configure(bg='#f0f0f0')  
    
   
    main_window.configure(padx=20, pady=20)

  
    ingredient_names_and_defaults = [
        ("Cement (kg/m³)", 300),
        ("Blast Furnace Slag (kg/m³)", 0),
        ("Fly Ash (kg/m³)", 0),
        ("Water (kg/m³)", 180),
        ("Superplasticizer (kg/m³)", 5),
        ("Coarse Aggregate (kg/m³)", 1000),
        ("Fine Aggregate (kg/m³)", 750),
        ("Age in Days", 28)
    ]
    
   
    min_max_values = [
        (100, 550),
        (0, 360),
        (0, 200),
        (120, 250),
        (0, 35),
        (800, 1200),
        (500, 1000),
        (1, 365)
    ]
    
 
    input_boxes = []
  
    title = tk.Label(main_window, 
                    text="Enter Your Concrete Recipe Below:",
                    font=("Arial", 16, "bold"),
                    bg='#f0f0f0')
    title.grid(row=0, column=0, columnspan=2, pady=(0, 20))
    
    
    def calculate_strength_live(*args):
        try:
            user_values = []
            
            for input_box in input_boxes:
                text_in_box = input_box.get().strip()
                
                if text_in_box == "":
                    result_display.config(
                        text="Waiting for all values...",
                        fg="gray"
                    )
                    return
                
                try:
                    number_value = float(text_in_box)
                    user_values.append(number_value)
                except ValueError:
                    result_display.config(
                        text="Please enter numbers only!",
                        fg="red"
                    )
                    return
            
            for i in range(8):
                value = user_values[i]
                min_allowed = min_max_values[i][0]
                max_allowed = min_max_values[i][1]
                ingredient = ingredient_names_and_defaults[i][0].split(' (')[0]
                
                if value < min_allowed or value > max_allowed:
                    error_message = f"ERROR: {ingredient} should be between {min_allowed} and {max_allowed}"
                    
                    if ingredient == "Cement" and value > max_allowed:
                        error_message += "\nThat's too much cement! Are you building a bunker?"
                    elif ingredient == "Water" and value > max_allowed:
                        error_message += "\nThat's too much water! You're making soup, not concrete!"
                    elif ingredient == "Age" and value > max_allowed:
                        error_message += "\nThat's over a year! The concrete is already built!"
                    
                    result_display.config(text=error_message, fg="red")
                    return

            user_recipe = np.array([user_values])
            
        
            user_recipe_normalized = (user_recipe - means) / stds
            
            user_with_ones = np.c_[np.ones((1, 1)), user_recipe_normalized]
            prediction_linear = user_with_ones @ line_parameters
            
            prediction_knn = find_similar_recipes(
                X_train_norm, Y_train, user_recipe_normalized, k=5
            )
            
            hidden = np.dot(user_recipe_normalized, weights_layer1) + bias_layer1
            hidden_activated = activate_neurons(hidden)
            prediction_neural = np.dot(hidden_activated, weights_layer2) + bias_layer2
            
            final_prediction = (
                0.70 * prediction_neural[0][0] +
                0.20 * prediction_knn[0][0] +
                0.10 * prediction_linear[0][0]
            )
            
            result_display.config(
                text=f"Predicted Strength: {final_prediction:.1f} MPa",
                fg="green",
                font=("Arial", 16, "bold")
            )
            
        except Exception as e:
            result_display.config(
                text=f"Error: {str(e)[:50]}...",
                fg="red"
            )

    for i in range(8):
        ingredient_name = ingredient_names_and_defaults[i][0]
        default_value = ingredient_names_and_defaults[i][1]
        
        label = tk.Label(main_window, 
                        text=ingredient_name,
                        font=("Arial", 11),
                        bg='#f0f0f0')
        label.grid(row=i+1, column=0, sticky="w", pady=8)
        
        text_variable = tk.StringVar(value=str(default_value))
        text_variable.trace_add('write', calculate_strength_live)
        
        text_box = tk.Entry(main_window,
                           font=("Arial", 11),
                           width=12,
                           textvariable=text_variable)
        text_box.grid(row=i+1, column=1, pady=8)
        
        input_boxes.append(text_variable)

    result_label_text = tk.Label(main_window,
                                 text="Predicted Strength:",
                                 font=("Arial", 12),
                                 bg='#f0f0f0')
    result_label_text.grid(row=9, column=0, columnspan=2, pady=(25, 5))
    
    result_display = tk.Label(main_window,
                             text="Waiting for input...",
                             font=("Arial", 16, "bold"),
                             fg="gray",
                             bg='#f0f0f0')
    result_display.grid(row=10, column=0, columnspan=2, pady=10)
    
   
    graph_button = tk.Button(main_window,
                            text="Show Performance Graphs",
                            command=show_graphs,
                            font=("Arial", 11),
                            bg='#4CAF50',
                            fg='white',
                            padx=20,
                            pady=10)
    graph_button.grid(row=11, column=0, columnspan=2, pady=20)
    
    calculate_strength_live()
    
    main_window.mainloop()


if __name__ == "__main__":
    print("\n" + "="*50)
  
    print("="*50 + "\n")
    
    create_prediction_window()