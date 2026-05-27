import numpy as np
import joblib
import pandas as pd

def load_model_and_scaler():
    model = joblib.load('diabetes_model.pkl')
    scaler = joblib.load('scaler.pkl')
    return model, scaler

def get_user_input():
    print("\nEnter the following health parameters:")
    pregnancies = float(input("Number of pregnancies: "))
    glucose = float(input("Plasma glucose concentration: "))
    blood_pressure = float(input("Diastolic blood pressure: "))
    skin_thickness = float(input("Triceps skin fold thickness: "))
    insulin = float(input("2-Hour serum insulin: "))
    bmi = float(input("Body mass index: "))
    dpf = float(input("Diabetes pedigree function: "))
    age = float(input("Age: "))
    
    return [pregnancies, glucose, blood_pressure, skin_thickness, 
            insulin, bmi, dpf, age]

def make_prediction():
    model, scaler = load_model_and_scaler()
    
    while True:
        try:
            # Get user input
            user_data = get_user_input()
            
            # Convert to numpy array and reshape
            user_data = np.array(user_data).reshape(1, -1)
            
            # Scale the data
            scaled_data = scaler.transform(user_data)
            
            # Make prediction
            prediction = model.predict(scaled_data)
            probability = model.predict_proba(scaled_data)
            
            # Print results
            print("\nPrediction Results:")
            if prediction[0] == 1:
                print("High risk of diabetes")
            else:
                print("Low risk of diabetes")
            
            print(f"Probability of diabetes: {probability[0][1]:.2%}")
            
            # Ask if user wants to make another prediction
            another = input("\nWould you like to make another prediction? (yes/no): ")
            if another.lower() != 'yes':
                break
                
        except ValueError:
            print("Please enter valid numerical values.")
        except Exception as e:
            print(f"An error occurred: {str(e)}")
            break

if __name__ == "__main__":
    print("Diabetes Risk Prediction System")
    print("===============================")
    make_prediction() 