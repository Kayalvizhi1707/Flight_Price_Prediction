from flask import Flask, render_template, request, jsonify, send_from_directory
import pandas as pd
import pickle
from datetime import datetime
import matplotlib.pyplot as plt
import os

app = Flask(__name__)

# Load model and encoders
model = pickle.load(open("model/model.pkl", "rb"))
le_source = pickle.load(open("model/source_encoder.pkl", "rb"))
le_destination = pickle.load(open("model/destination_encoder.pkl", "rb"))

# Load dataset
df = pd.read_csv("international_flight_dataset.csv")
df['Date_of_Journey'] = pd.to_datetime(df['Date_of_Journey'], dayfirst=True)
df['Journey_day'] = df['Date_of_Journey'].dt.day
df['Journey_month'] = df['Date_of_Journey'].dt.month

# Food menu with prices
FOOD_MENU = {
    "🥗 Vegetarian": [
        {"name": "🧀 Paneer Butter Masala", "price": 280},
        {"name": "🍚 Veg Pulao", "price": 320},
        {"name": "🥗 Vegetable Salad", "price": 180},
        {"name": "🥔 Aloo Gobi", "price": 250},
        {"name": "🌿 Palak Paneer", "price": 300},
        {"name": "🍛 Chole Bhature", "price": 350}
    ],
    "🍗 Non-Vegetarian": [
        {"name": "🍛 Butter Chicken", "price": 450},
        {"name": "🐟 Grilled Fish", "price": 500},
        {"name": "🥩 Mutton Kebab", "price": 550},
        {"name": "🍢 Chicken Tikka", "price": 400},
        {"name": "🍲 Fish Curry", "price": 470},
        {"name": "🦐 Prawn Masala", "price": 600}
    ],
    "🥤 Beverages": [
        {"name": "🥛 Lassi", "price": 150},
        {"name": "🍊 Fresh Orange Juice", "price": 120},
        {"name": "🥤 Soft Drink", "price": 100},
        {"name": "💧 Mineral Water", "price": 30},
        {"name": "🍵 Tea", "price": 50},
        {"name": "☕ Coffee", "price": 60}
    ]
}



@app.route('/')
def index():
    return render_template('index.html')

@app.route('/get-destinations')
def get_destinations():
    source = request.args.get('source', '').strip().lower()
    destinations = sorted(df[df['Source'].str.lower() == source]['Destination'].unique().tolist())
    return jsonify({'destinations': destinations})

@app.route('/predict', methods=['POST'])
def predict():
    try:
        source = request.form['source']
        destination = request.form['destination']
        start_date_str = request.form['start_date']
        end_date_str = request.form['end_date']
        
        if not all([source, destination, start_date_str, end_date_str]):
            return render_template('result.html', error="All fields are required")
            
        start_date = datetime.strptime(start_date_str, '%Y-%m-%d')
        end_date = datetime.strptime(end_date_str, '%Y-%m-%d')

        filtered_df = df[(
            df['Source'].str.strip().str.lower() == source.strip().lower()) & 
            (df['Destination'].str.strip().str.lower() == destination.strip().lower()) & 
            (df['Date_of_Journey'] >= start_date) & 
            (df['Date_of_Journey'] <= end_date)
        ]

        if filtered_df.empty:
            return render_template('result.html', error="No flights found for this route and date range.")

        source_enc = le_source.transform([source])[0]
        destination_enc = le_destination.transform([destination])[0]

        features_df = pd.DataFrame({
            'Source': [source_enc] * len(filtered_df),
            'Destination': [destination_enc] * len(filtered_df),
            'Journey_day': filtered_df['Journey_day'].values,
            'Journey_month': filtered_df['Journey_month'].values
        })

        filtered_df['Predicted_Price'] = model.predict(features_df)

        # Generate price trend graph
        plt.figure(figsize=(12,6))
        dates = filtered_df['Date_of_Journey'].dt.strftime('%d-%b')
        prices = filtered_df['Predicted_Price']
        plt.plot(dates, prices, 'o-', color='#ff66b2', linewidth=2, markersize=8)
        plt.title(f'Price Trend: {source} to {destination}', fontsize=14, pad=20)
        plt.xlabel('Date', fontsize=12)
        plt.ylabel('Price (₹)', fontsize=12)
        plt.grid(True, linestyle='--', alpha=0.7)
        plt.xticks(rotation=45, ha='right')  # Rotate dates for readability
        plt.tight_layout()
        
        graph_path = os.path.join('static', 'price_graph.png')
        plt.savefig(graph_path, dpi=100)
        plt.close()

        min_row = filtered_df.loc[filtered_df['Predicted_Price'].idxmin()]
        min_price = round(min_row['Predicted_Price'], 2)
        flight_name = min_row['Airline']
        arrival_time = min_row['Arrival_Time']
        journey_date = min_row['Date_of_Journey'].strftime('%d-%b-%Y')

        # Generate dummy weather based on month
        weather = generate_dummy_weather(start_date.month)

        return render_template(
            'result.html',
            min_price=min_price,
            flight_name=flight_name,
            arrival_time=arrival_time,
            journey_date=journey_date,
            source=source,
            destination=destination,
            start_date=start_date_str,
            end_date=end_date_str,
            weather=weather,
            graph_path='price_graph.png',
            food_menu=FOOD_MENU
        )
    except Exception as e:
        return render_template('result.html', error=f"An error occurred: {str(e)}")

def generate_dummy_weather(month):
    # Dummy weather data based on the month
    weather_data = {
        1: "❄️ Cold, Snowy, -5°C",
        2: "❄️ Cold, Snowy, -3°C",
        3: "🌸 Mild, Spring, 15°C",
        4: "☀️ Mild, Sunny, 20°C",
        5: "🌞 Warm, Sunny, 25°C",
        6: "🔥 Hot, Sunny, 30°C",
        7: "🥵 Hot, Sunny, 35°C",
        8: "☀️ Hot, Sunny, 33°C",
        9: "⛅ Mild, Cloudy, 25°C",
        10: "🌧️ Mild, Rainy, 18°C",
        11: "🌥️ Cold, Cloudy, 10°C",
        12: "❄️ Cold, Snowy, -2°C"
    }
    return weather_data.get(month, "Weather unavailable")

@app.route('/more-info', methods=['GET'])
def more_info():
    try:
        source = request.args.get('source', '')
        destination = request.args.get('destination', '')
        start_date_str = request.args.get('start_date', '')
        end_date_str = request.args.get('end_date', '')
        
        if not all([source, destination, start_date_str, end_date_str]):
            return render_template('all_flights.html', flights=[], error="Missing required parameters")
            
        start_date = datetime.strptime(start_date_str, '%Y-%m-%d')
        end_date = datetime.strptime(end_date_str, '%Y-%m-%d')
        sort_by = request.args.get('sort', 'price_asc')

        filtered_df = df[(
            df['Source'].str.strip().str.lower() == source.strip().lower()) & 
            (df['Destination'].str.strip().str.lower() == destination.strip().lower()) & 
            (df['Date_of_Journey'] >= start_date) & 
            (df['Date_of_Journey'] <= end_date)
        ]

        if filtered_df.empty:
            return render_template('all_flights.html', flights=[], error="No flights found.")

        source_enc = le_source.transform([source])[0]
        destination_enc = le_destination.transform([destination])[0]

        features_df = pd.DataFrame({
            'Source': [source_enc] * len(filtered_df),
            'Destination': [destination_enc] * len(filtered_df),
            'Journey_day': filtered_df['Journey_day'].values,
            'Journey_month': filtered_df['Journey_month'].values
        })

        filtered_df['Predicted_Price'] = model.predict(features_df)
        filtered_df['Journey_Date'] = filtered_df['Date_of_Journey'].dt.strftime('%d-%b-%Y')

        # Apply sorting
        if sort_by == 'price_asc':
            filtered_df = filtered_df.sort_values('Predicted_Price')
        elif sort_by == 'price_desc':
            filtered_df = filtered_df.sort_values('Predicted_Price', ascending=False)
        elif sort_by == 'date_asc':
            filtered_df = filtered_df.sort_values('Date_of_Journey')
        elif sort_by == 'date_desc':
            filtered_df = filtered_df.sort_values('Date_of_Journey', ascending=False)

        min_price = filtered_df['Predicted_Price'].min()
        all_flights = filtered_df[['Airline', 'Arrival_Time', 'Journey_Date', 'Predicted_Price']].to_dict(orient='records')

        return render_template('all_flights.html', 
                            flights=all_flights, 
                            min_price=min_price,
                            source=source,
                            destination=destination,
                            start_date=start_date_str,
                            end_date=end_date_str)
    except Exception as e:
        return render_template('all_flights.html', flights=[], error=f"An error occurred: {str(e)}")

@app.route('/static/<path:filename>')
def serve_static(filename):
    return send_from_directory('static', filename)

if __name__ == '__main__':
    if not os.path.exists('static'):
        os.makedirs('static')
    app.run(debug=True)

