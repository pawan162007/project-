from flask import Flask, render_template, request, jsonify, make_response, redirect, url_for, session
from flask_cors import CORS
import numpy as np
import joblib
import pandas as pd
import os
import traceback
from werkzeug.security import generate_password_hash, check_password_hash
import sqlite3
from functools import wraps
import requests
from datetime import datetime, timedelta
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Get configuration from environment variables
app.secret_key = os.getenv('FLASK_SECRET_KEY', 'your-secret-key-here')

# Database initialization
def init_db():
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  email TEXT UNIQUE NOT NULL,
                  password TEXT NOT NULL,
                  name TEXT NOT NULL)''')
    conn.commit()
    conn.close()

# Login required decorator
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

def load_model_and_scaler():
    try:
        # Check if files exist
        if not os.path.exists('diabetes_model.pkl'):
            raise FileNotFoundError("Model file not found")
        if not os.path.exists('scaler.pkl'):
            raise FileNotFoundError("Scaler file not found")
            
        model = joblib.load('diabetes_model.pkl')
        scaler = joblib.load('scaler.pkl')
        return model, scaler
    except Exception as e:
        print(f"Error loading model or scaler: {str(e)}")
        raise

@app.route('/')
@login_required
def home():
    return render_template('index.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'GET':
        return render_template('login.html')
    
    try:
        # Get and validate JSON data
        data = request.get_json()
        if not data:
            print("Login Error: No JSON data received")
            return jsonify({'error': 'Invalid request format'}), 400
            
        email = data.get('email')
        password = data.get('password')
        
        # Validate required fields
        if not email or not password:
            print(f"Login Error: Missing fields - Email: {'Yes' if email else 'No'}, Password: {'Yes' if password else 'No'}")
            return jsonify({'error': 'Email and password are required'}), 400
        
        # Database connection with error handling
        try:
            conn = sqlite3.connect('users.db')
            c = conn.cursor()
            
            # Check if user exists
            c.execute('SELECT id, password, email FROM users WHERE email = ?', (email,))
            user = c.fetchone()
            
            if not user:
                print(f"Login Error: No user found for email: {email}")
                return jsonify({'error': 'Invalid email or password'}), 401
            
            # Verify password
            if check_password_hash(user[1], password):
                session['user_id'] = user[0]
                print(f"Login Success: User {email} logged in successfully")
                return jsonify({'success': True, 'redirect': '/'})
            else:
                print(f"Login Error: Invalid password for email: {email}")
                return jsonify({'error': 'Invalid email or password'}), 401
                
        except sqlite3.Error as e:
            print(f"Database Error during login: {str(e)}")
            return jsonify({'error': 'Database error occurred'}), 500
        finally:
            if conn:
                conn.close()
            
    except Exception as e:
        print(f"Unexpected Error during login: {str(e)}")
        traceback.print_exc()  # Print full traceback
        return jsonify({'error': 'An unexpected error occurred. Please try again.'}), 500

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'GET':
        return render_template('register.html')
    
    data = request.get_json()
    email = data.get('email')
    password = data.get('password')
    name = data.get('name')
    
    if not all([email, password, name]):
        return jsonify({'error': 'All fields are required'}), 400
    
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    
    try:
        c.execute('INSERT INTO users (email, password, name) VALUES (?, ?, ?)',
                 (email, generate_password_hash(password), name))
        conn.commit()
        return jsonify({'success': True})
    except sqlite3.IntegrityError:
        return jsonify({'error': 'Email already registered'}), 400
    finally:
        conn.close()

@app.route('/logout')
def logout():
    session.pop('user_id', None)
    return redirect(url_for('login'))

@app.route('/healthcare')
@login_required
def healthcare():
    return render_template('healthcare.html')

@app.route('/finance')
@login_required
def finance():
    return render_template('finance.html')

@app.route('/weather')
@login_required
def weather():
    return render_template('weather.html')

@app.route('/education')
@login_required
def education():
    return render_template('education.html')

@app.route('/predict', methods=['POST'])
@login_required
def predict():
    try:
        # Get data from form
        data = request.form.to_dict()
        print("Received form data:", data)  # Debug print
        
        # Validate all required fields are present
        required_fields = ['pregnancies', 'glucose', 'blood_pressure', 'skin_thickness', 
                         'insulin', 'bmi', 'dpf', 'age']
        missing_fields = [field for field in required_fields if field not in data]
        if missing_fields:
            return jsonify({
                'error': f'Missing required fields: {", ".join(missing_fields)}'
            }), 400
        
        # Convert to float and validate medical ranges
        try:
            pregnancies = float(data['pregnancies'])
            glucose = float(data['glucose'])
            blood_pressure = float(data['blood_pressure'])
            skin_thickness = float(data['skin_thickness'])
            insulin = float(data['insulin'])
            bmi = float(data['bmi'])
            dpf = float(data['dpf'])
            age = float(data['age'])
            
            # Validate medical ranges
            if not (0 <= pregnancies <= 20):
                return jsonify({'error': 'Number of pregnancies must be between 0 and 20'}), 400
            if not (70 <= glucose <= 300):
                return jsonify({'error': 'Glucose level must be between 70 and 300 mg/dL'}), 400
            if not (60 <= blood_pressure <= 200):
                return jsonify({'error': 'Blood pressure must be between 60 and 200 mm Hg'}), 400
            if not (0 <= skin_thickness <= 100):
                return jsonify({'error': 'Skin thickness must be between 0 and 100 mm'}), 400
            if not (0 <= insulin <= 1000):
                return jsonify({'error': 'Insulin level must be between 0 and 1000 mu U/ml'}), 400
            if not (10 <= bmi <= 50):
                return jsonify({'error': 'BMI must be between 10 and 50 kg/m²'}), 400
            if not (0 <= dpf <= 2.5):
                return jsonify({'error': 'Diabetes pedigree function must be between 0 and 2.5'}), 400
            if not (20 <= age <= 100):
                return jsonify({'error': 'Age must be between 20 and 100 years'}), 400
                
            features = [pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]
            
        except ValueError as e:
            return jsonify({
                'error': 'Please enter valid numerical values for all fields.'
            }), 400
            
        print("Processed features:", features)  # Debug print
        
        # Load model and scaler
        model, scaler = load_model_and_scaler()
        
        # Prepare data for prediction
        features_array = np.array(features).reshape(1, -1)
        scaled_features = scaler.transform(features_array)
        
        # Make prediction
        prediction = model.predict(scaled_features)[0]
        probability = model.predict_proba(scaled_features)[0][1]
        
        # Generate risk level and recommendations based on medical guidelines
        risk_level = "Low"
        if probability >= 0.8:
            risk_level = "Very High"
        elif probability >= 0.6:
            risk_level = "High"
        elif probability >= 0.4:
            risk_level = "Moderate"
        elif probability >= 0.2:
            risk_level = "Low"
        else:
            risk_level = "Very Low"
            
        # Generate personalized recommendations
        recommendations = []
        
        # Glucose recommendations
        if glucose > 200:
            recommendations.append("Your glucose level is very high. Please consult a doctor immediately.")
        elif glucose > 140:
            recommendations.append("Your glucose level is elevated. Consider dietary changes and regular monitoring.")
            
        # Blood pressure recommendations
        if blood_pressure > 180:
            recommendations.append("Your blood pressure is dangerously high. Seek immediate medical attention.")
        elif blood_pressure > 140:
            recommendations.append("Your blood pressure is elevated. Consider lifestyle changes and regular monitoring.")
            
        # BMI recommendations
        if bmi > 30:
            recommendations.append("Your BMI indicates obesity. Consider weight management strategies.")
        elif bmi > 25:
            recommendations.append("Your BMI is slightly elevated. Consider maintaining a healthy weight.")
            
        # Age and family history considerations
        if age > 45 and dpf > 0.5:
            recommendations.append("Given your age and family history, regular diabetes screening is recommended.")
            
        # General lifestyle recommendations
        if len(recommendations) == 0:
            recommendations.append("Your current health parameters are within normal ranges. Maintain a healthy lifestyle.")
        else:
            recommendations.append("Regular exercise and a balanced diet can help manage these risk factors.")
            
        # Prepare response
        result = {
            'prediction': f'{risk_level} risk of diabetes',
            'probability': f'{probability:.2%}',
            'recommendations': recommendations
        }
        
        print("Prediction result:", result)
        return jsonify(result)
        
    except Exception as e:
        print(f"Error in prediction: {str(e)}")
        return jsonify({'error': 'An error occurred while making the prediction'}), 500

@app.route('/get_user_info')
@login_required
def get_user_info():
    conn = sqlite3.connect('users.db')
    c = conn.cursor()
    c.execute('SELECT name FROM users WHERE id = ?', (session['user_id'],))
    user = c.fetchone()
    conn.close()
    
    if user:
        return jsonify({'name': user[0]})
    return jsonify({'error': 'User not found'}), 404

@app.route('/predict_education', methods=['POST'])
@login_required
def predict_education():
    try:
        # Check if user is authenticated
        if 'user_id' not in session:
            return jsonify({'error': 'Authentication required'}), 401

        # Get form data
        study_hours = float(request.form.get('study_hours', 0))
        attendance = float(request.form.get('attendance', 0))
        previous_grades = float(request.form.get('previous_grades', 0))
        extracurricular = float(request.form.get('extracurricular', 0))
        sleep_hours = float(request.form.get('sleep_hours', 0))
        stress_level = float(request.form.get('stress_level', 0))

        # Validate input ranges
        if not (0 <= study_hours <= 168):  # 24*7
            return jsonify({'error': 'Study hours must be between 0 and 168'}), 400
        if not (0 <= attendance <= 100):
            return jsonify({'error': 'Attendance must be between 0 and 100'}), 400
        if not (0 <= previous_grades <= 100):
            return jsonify({'error': 'Previous grades must be between 0 and 100'}), 400
        if not (0 <= extracurricular <= 40):
            return jsonify({'error': 'Extracurricular hours must be between 0 and 40'}), 400
        if not (0 <= sleep_hours <= 24):
            return jsonify({'error': 'Sleep hours must be between 0 and 24'}), 400
        if not (1 <= stress_level <= 10):
            return jsonify({'error': 'Stress level must be between 1 and 10'}), 400

        # Calculate performance score (example calculation)
        performance_score = (
            (study_hours / 20) * 0.3 +  # Normalized study hours
            (attendance / 100) * 0.2 +   # Attendance percentage
            (previous_grades / 100) * 0.2 +  # Previous grades
            (min(extracurricular, 20) / 20) * 0.1 +  # Extracurricular activities
            (sleep_hours / 8) * 0.1 +  # Sleep hours (8 is optimal)
            ((10 - stress_level) / 9) * 0.1  # Stress level (inverted)
        ) * 100

        # Determine prediction and grade
        if performance_score >= 90:
            prediction = "Excellent performance expected"
            grade = "A"
        elif performance_score >= 80:
            prediction = "Very good performance expected"
            grade = "B"
        elif performance_score >= 70:
            prediction = "Good performance expected"
            grade = "C"
        elif performance_score >= 60:
            prediction = "Satisfactory performance expected"
            grade = "D"
        else:
            prediction = "Needs improvement"
            grade = "F"

        # Generate recommendations
        recommendations = []
        if study_hours < 10:
            recommendations.append("Consider increasing study hours")
        if attendance < 80:
            recommendations.append("Try to improve attendance")
        if sleep_hours < 7:
            recommendations.append("Get more sleep for better performance")
        if stress_level > 7:
            recommendations.append("Consider stress management techniques")
        if extracurricular > 20:
            recommendations.append("Balance extracurricular activities with studies")

        # Format recommendations
        recommendations_text = " ".join(recommendations) if recommendations else "Keep up the good work!"

        response = {
            'performance_score': round(performance_score, 2),
            'prediction': prediction,
            'predicted_grade': grade,
            'recommendations': recommendations_text
        }

        return jsonify(response)

    except ValueError as e:
        return jsonify({'error': 'Invalid input values'}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/get_weather', methods=['POST'])
@login_required
def get_weather():
    try:
        # Check if user is authenticated
        if 'user_id' not in session:
            return jsonify({'error': 'Authentication required'}), 401

        # Get form data
        location = request.form.get('location')
        days = int(request.form.get('days', 1))

        if not location:
            return jsonify({'error': 'Location is required'}), 400

        # First, try to get coordinates using Open-Meteo's geocoding API
        geocoding_url = f'https://geocoding-api.open-meteo.com/v1/search?name={location}&count=10&language=en&format=json'
        geocoding_response = requests.get(geocoding_url)
        
        if geocoding_response.status_code != 200:
            return jsonify({
                'error': 'Failed to search location',
                'message': 'Please try again with a different location name'
            }), 400

        geocoding_data = geocoding_response.json()
        
        # Check if we got any results
        if not geocoding_data.get('results'):
            return jsonify({
                'error': 'Location not found',
                'message': f'Could not find "{location}". Please try with a more specific city name (e.g., "Mumbai, India" or "Delhi, India").'
            }), 400

        # Get the first result (most relevant)
        location_data = geocoding_data['results'][0]
        latitude = location_data['latitude']
        longitude = location_data['longitude']
        
        # Build location name with available components
        location_components = []
        if 'name' in location_data:
            location_components.append(location_data['name'])
        if 'admin1' in location_data:
            location_components.append(location_data['admin1'])
        if 'country' in location_data:
            location_components.append(location_data['country'])
        location_name = ', '.join(filter(None, location_components))

        # Check if the location is in India
        is_india = 'India' in location_name or 'IN' in location_name

        if is_india:
            # For Indian cities, use Open-Meteo API directly
            weather_url = (
                f'https://api.open-meteo.com/v1/forecast?'
                f'latitude={latitude}&longitude={longitude}&'
                f'current=temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation,weather_code&'
                f'hourly=temperature_2m,relative_humidity_2m,wind_speed_10m,precipitation,weather_code&'
                f'timezone=auto'
            )
            weather_response = requests.get(weather_url)
            
            if weather_response.status_code != 200:
                return jsonify({
                    'error': 'Failed to fetch weather data',
                    'message': 'Weather service is currently unavailable. Please try again later.'
                }), 400

            weather_data = weather_response.json()

            # Weather code to condition mapping
            weather_codes = {
                0: 'Clear sky',
                1: 'Mainly clear',
                2: 'Partly cloudy',
                3: 'Overcast',
                45: 'Fog',
                48: 'Depositing rime fog',
                51: 'Light drizzle',
                53: 'Moderate drizzle',
                55: 'Dense drizzle',
                61: 'Slight rain',
                63: 'Moderate rain',
                65: 'Heavy rain',
                71: 'Slight snow',
                73: 'Moderate snow',
                75: 'Heavy snow',
                77: 'Snow grains',
                80: 'Slight rain showers',
                81: 'Moderate rain showers',
                82: 'Violent rain showers',
                85: 'Slight snow showers',
                86: 'Heavy snow showers',
                95: 'Thunderstorm',
                96: 'Thunderstorm with slight hail',
                99: 'Thunderstorm with heavy hail'
            }

            # Process current weather
            current_weather = {
                'location': location_name,
                'temperature': round(weather_data['current']['temperature_2m'], 1),
                'condition': weather_codes.get(weather_data['current']['weather_code'], 'Unknown'),
                'humidity': weather_data['current']['relative_humidity_2m'],
                'wind_speed': round(weather_data['current']['wind_speed_10m'] * 3.6, 1),  # Convert m/s to km/h
                'precipitation': weather_data['current']['precipitation']
            }

            # Process forecast
            forecast = []
            hourly_data = weather_data['hourly']
            for i in range(0, min(days * 24, len(hourly_data['time']))):
                forecast.append({
                    'date': hourly_data['time'][i],
                    'temperature': round(hourly_data['temperature_2m'][i], 1),
                    'condition': weather_codes.get(hourly_data['weather_code'][i], 'Unknown'),
                    'humidity': hourly_data['relative_humidity_2m'][i],
                    'precipitation': hourly_data['precipitation'][i]
                })

        else:
            # For non-Indian locations, use NWS API
            points_url = f'https://api.weather.gov/points/{latitude},{longitude}'
            points_response = requests.get(points_url, headers={'User-Agent': 'WeatherApp/1.0'})
            
            if points_response.status_code != 200:
                return jsonify({
                    'error': 'Failed to get weather data',
                    'message': 'Weather service is currently unavailable. Please try again later.'
                }), 400

            points_data = points_response.json()
            
            # Get forecast URL from points data
            forecast_url = points_data['properties']['forecast']
            forecast_response = requests.get(forecast_url, headers={'User-Agent': 'WeatherApp/1.0'})
            
            if forecast_response.status_code != 200:
                return jsonify({
                    'error': 'Failed to get forecast data',
                    'message': 'Weather service is currently unavailable. Please try again later.'
                }), 400

            forecast_data = forecast_response.json()
            
            # Get current conditions
            current_conditions_url = points_data['properties']['observationStations']
            stations_response = requests.get(current_conditions_url, headers={'User-Agent': 'WeatherApp/1.0'})
            
            if stations_response.status_code != 200:
                return jsonify({
                    'error': 'Failed to get current conditions',
                    'message': 'Weather service is currently unavailable. Please try again later.'
                }), 400

            stations_data = stations_response.json()
            
            # Get latest observation from the first station
            if stations_data['features']:
                latest_observation_url = f"{stations_data['features'][0]['id']}/observations/latest"
                observation_response = requests.get(latest_observation_url, headers={'User-Agent': 'WeatherApp/1.0'})
                
                if observation_response.status_code == 200:
                    observation_data = observation_response.json()
                    current_conditions = observation_data['properties']
                else:
                    current_conditions = None
            else:
                current_conditions = None

            # Process current weather
            current_weather = {
                'location': location_name,
                'temperature': round(current_conditions['temperature']['value'] * 9/5 + 32, 1) if current_conditions else None,
                'condition': current_conditions['textDescription'] if current_conditions else None,
                'humidity': round(current_conditions['relativeHumidity']['value']) if current_conditions else None,
                'wind_speed': round(current_conditions['windSpeed']['value'] * 2.23694, 1) if current_conditions else None,  # Convert m/s to mph
                'precipitation': current_conditions['precipitationLastHour']['value'] if current_conditions else 0
            }

            # Process forecast
            forecast = []
            for period in forecast_data['properties']['periods'][:days*2]:  # Each day has 2 periods (day and night)
                forecast.append({
                    'date': period['startTime'],
                    'temperature': period['temperature'],
                    'condition': period['shortForecast'],
                    'humidity': None,  # NWS doesn't provide humidity in forecast
                    'precipitation': None  # NWS doesn't provide precipitation in forecast
                })

        response = {
            'current': current_weather,
            'forecast': forecast
        }

        return jsonify(response)

    except requests.exceptions.RequestException as e:
        return jsonify({
            'error': 'Network error',
            'message': 'Please check your internet connection and try again'
        }), 500
    except Exception as e:
        return jsonify({
            'error': 'An unexpected error occurred',
            'message': str(e)
        }), 500

@app.route('/predict_stock', methods=['POST'])
@login_required
def predict_stock():
    try:
        # Check if user is authenticated
        if 'user_id' not in session:
            return jsonify({'error': 'Authentication required'}), 401

        # Get form data
        symbol = request.form.get('symbol')
        days = int(request.form.get('days', 1))

        if not symbol:
            return jsonify({'error': 'Stock symbol is required'}), 400

        # Use Alpha Vantage API for stock data
        api_key = os.getenv('ALPHA_VANTAGE_API_KEY')
        if not api_key or api_key == 'your_alpha_vantage_api_key_here':
            return jsonify({
                'error': 'API configuration error',
                'message': 'Please configure your Alpha Vantage API key in the .env file. Get a free API key from https://www.alphavantage.co/'
            }), 500

        # Map Indian indices to their Alpha Vantage symbols
        indian_indices = {
            'NIFTY': '^NSEI',  # NIFTY 50
            'SENSEX': '^BSESN',  # BSE SENSEX
            'BANKNIFTY': '^NSEBANK',  # NIFTY BANK
            'NIFTYIT': '^CNXIT',  # NIFTY IT
            'NIFTYMIDCAP': '^CNXMDCP',  # NIFTY MIDCAP
            'NIFTYSMALLCAP': '^CNXSC',  # NIFTY SMALLCAP
            'NIFTYAUTO': '^CNXAUTO',  # NIFTY AUTO
            'NIFTYFMCG': '^CNXFMCG',  # NIFTY FMCG
            'NIFTYPHARMA': '^CNXPHARMA',  # NIFTY PHARMA
            'NIFTYREALTY': '^CNXREALTY'  # NIFTY REALTY
        }

        # Check if the symbol is an Indian index
        if symbol.upper() in indian_indices:
            symbol = indian_indices[symbol.upper()]

        # Get historical data using the correct endpoint
        url = f'https://www.alphavantage.co/query?function=TIME_SERIES_DAILY&symbol={symbol}&apikey={api_key}&outputsize=compact'
        response = requests.get(url)
        
        if response.status_code != 200:
            return jsonify({
                'error': 'Failed to fetch stock data',
                'message': 'Stock market service is currently unavailable. Please try again later.'
            }), 400

        data = response.json()
        
        # Check for API errors
        if 'Error Message' in data:
            return jsonify({
                'error': 'Invalid stock symbol',
                'message': f'Could not find stock symbol: {symbol}. Please try a valid stock symbol (e.g., NIFTY, SENSEX, BANKNIFTY, or any valid stock symbol).'
            }), 400

        if 'Note' in data:
            return jsonify({
                'error': 'API rate limit exceeded',
                'message': 'Please wait a moment before trying again. The API has a rate limit of 5 calls per minute.'
            }), 429

        # Check for valid data format
        if 'Time Series (Daily)' not in data:
            # Try alternative data format
            if 'Global Quote' in data:
                quote = data['Global Quote']
                current_price = float(quote['05. price'])
                return jsonify({
                    'symbol': symbol,
                    'current_price': current_price,
                    'price_change': 0,
                    'prediction': 'Neutral',
                    'historical_data': [{
                        'date': datetime.now().strftime('%Y-%m-%d'),
                        'open': current_price,
                        'high': current_price,
                        'low': current_price,
                        'close': current_price,
                        'volume': 0
                    }],
                    'moving_average': current_price
                })
            return jsonify({
                'error': 'Invalid data format',
                'message': 'The stock market service returned unexpected data. Please try a different stock symbol or try again later.'
            }), 400

        # Process historical data
        time_series = data['Time Series (Daily)']
        if not time_series:
            return jsonify({
                'error': 'No data available',
                'message': 'No historical data available for this stock symbol. Please try a different symbol.'
            }), 400

        # Get the latest data points
        dates = sorted(time_series.keys(), reverse=True)[:days]
        
        historical_data = []
        for date in dates:
            daily_data = time_series[date]
            try:
                historical_data.append({
                    'date': date,
                    'open': float(daily_data['1. open']),
                    'high': float(daily_data['2. high']),
                    'low': float(daily_data['3. low']),
                    'close': float(daily_data['4. close']),
                    'volume': int(daily_data['5. volume'])
                })
            except (KeyError, ValueError) as e:
                return jsonify({
                    'error': 'Data processing error',
                    'message': 'Error processing stock data. Please try again later.'
                }), 400

        if not historical_data:
            return jsonify({
                'error': 'No valid data',
                'message': 'No valid historical data available for analysis. Please try a different time period.'
            }), 400

        # Calculate simple moving average (SMA) for prediction
        closes = [day['close'] for day in historical_data]
        sma = sum(closes) / len(closes)
        
        # Calculate price change percentage
        first_close = closes[0]
        last_close = closes[-1]
        price_change = ((last_close - first_close) / first_close) * 100

        # Generate prediction based on trend
        if price_change > 2:
            prediction = "Bullish"
        elif price_change < -2:
            prediction = "Bearish"
        else:
            prediction = "Neutral"

        # Prepare response
        response = {
            'symbol': symbol,
            'current_price': last_close,
            'price_change': round(price_change, 2),
            'prediction': prediction,
            'historical_data': historical_data,
            'moving_average': round(sma, 2)
        }

        return jsonify(response)

    except requests.exceptions.RequestException as e:
        return jsonify({
            'error': 'Network error',
            'message': 'Please check your internet connection and try again'
        }), 500
    except Exception as e:
        return jsonify({
            'error': 'An unexpected error occurred',
            'message': str(e)
        }), 500

if __name__ == '__main__':
    init_db()  # Initialize the database
    app.run(debug=True) 