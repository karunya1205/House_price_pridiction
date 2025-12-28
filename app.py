from flask import Flask, render_template, redirect, url_for, request, session, flash
import numpy as np
import pickle
import os

app = Flask(__name__)
app.secret_key = "lucky"

@app.route("/")
def home():
    return render_template("home.html")

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == "POST":
        session.permanent = True
        vals = []

        # Mappings
        location_map = {
            'Karjat': 0, 'Bhavnagar': 1, 'Rudrapur': 2, 'Palghar': 3, 'Junagadh': 4, 'Durgapur': 5, 'Ratnagiri': 6,
            'Bharuch': 7, 'Vapi': 8, 'Neemrana': 9, 'Bhiwadi': 10, 'Valsad': 11, 'Bhilai': 12, 'Navsari': 13, 'Asansol': 14,
            'Vizianagaram': 15, 'Jamnagar': 16, 'Haridwar': 17, 'Mathura': 18, 'Raigad': 19, 'Meerut': 20, 'Sindhudurg': 21,
            'Bilaspur': 22, 'Solan': 23, 'Dhanbad': 24, 'Bhopal': 25, 'Aurangabad': 26, 'Nellore': 27, 'Hubli': 28, 'Raipur': 29,
            'Amravati': 30, 'Ajmer': 31, 'Dharuhera': 32, 'Solapur': 33, 'Kolhapur': 34, 'Siliguri': 35, 'Gwalior': 36, 'Others': 37,
            'Ahmednagar': 38, 'Agra': 39, 'Udupi': 40, 'Aligarh': 41, 'Jodhpur': 42, 'Gandhinagar': 43, 'Guntur': 44, 'Anand': 45,
            'Bahadurgarh': 46, 'Belgaum': 47, 'Indore': 48, 'Jamshedpur': 49, 'Margao': 50, 'Rajkot': 51, 'Palakkad': 52, 'Madurai': 53,
            'Sonipat': 54, 'Kota': 55, 'Vijayawada': 56, 'Jabalpur': 57, 'Pondicherry': 58, 'Guwahati': 59, 'Jalandhar': 60, 'Allahabad': 61,
            'Tirupati': 62, 'Udaipur': 63, 'Secunderabad': 64, 'Vadodara': 65, 'Visakhapatnam': 66, 'Ghaziabad': 67, 'Jaipur': 68, 'Thrissur': 69,
            'Patna': 70, 'Faridabad': 71, 'Bhubaneswar': 72, 'Surat': 73, 'Shimla': 74, 'Varanasi': 75, 'Mysore': 76, 'Mangalore': 77, 'Dehradun': 78,
            'Nagpur': 79, 'Coimbatore': 80, 'Ernakulam': 81, 'Ludhiana': 82, 'Panchkula': 83, 'Lucknow': 84, 'Chandigarh': 85, 'Kolkata': 86,
            'Kanpur': 87, 'Kottayam': 88, 'Panaji': 89, 'Jalgaon': 90, 'Mohali': 91, 'Pune': 92, 'Kochi': 93, 'Ranchi': 94, 'Noida': 95,
            'Chennai': 96, 'Bangalore': 97, 'Goa': 98, 'Lalitpur': 99, 'Mumbai': 100, 'Maharashtra': 101, 'Gurgaon': 102
        }
        posted_map = {'Owner': 0, 'Dealer': 1, 'Builder': 2}
        yes_map = {"Yes": 1, "No": 0}

        try:
            # Collect form inputs
            posted = request.form.get("posted", "Owner")
            vals.append(posted_map.get(posted, 0))

            rera = request.form.get("rera", "No")
            vals.append(yes_map.get(rera, 0))

            rooms = request.form.get("rooms", "0")
            vals.append(float(rooms))

            square_foot = request.form.get("foot", "0")
            vals.append(float(square_foot))

            ready = request.form.get("ready_to_move", "No")
            vals.append(yes_map.get(ready, 0))

            resale = request.form.get("resale", "No")
            vals.append(yes_map.get(resale, 0))

            location = request.form.get("location", "Others")
            vals.append(location_map.get(location, 37))

            # Load model and scaler
            with open("my_model.pkl", "rb") as f:
                model = pickle.load(f)

            with open("my_scalar.pkl", "rb") as f:
                scaler = pickle.load(f)

            vals_scaled = scaler.transform([vals])
            prediction = model.predict(vals_scaled)
            price_predicted = int(prediction[0])  # in Lakhs

            flash(f"The Price of the House is around ₹{price_predicted} Lakhs", "info")

            # ========== RENT VS BUY CALCULATION ==========
            monthly_rent = float(request.form.get("monthly_rent", "0"))
            years = int(request.form.get("years_to_stay", "1"))

            # Constants
            emi_per_lakh = 8000       # ₹ per month for ₹1L
            maintenance_per_year = 20000
            rent_inflation_rate = 0.05
            resale_growth_rate = 0.04

            # Buy calculation
            monthly_emi = price_predicted * emi_per_lakh / 100
            resale_value = price_predicted * ((1 + resale_growth_rate) ** years)
            buy_cost = (monthly_emi * 12 * years) + (maintenance_per_year * years) - resale_value

            # Rent calculation (compound rent inflation)
            rent_cost = 0
            for i in range(years):
                rent_cost += monthly_rent * (1 + rent_inflation_rate) ** i
            rent_cost *= 12

            difference = abs(int(rent_cost - buy_cost))
            if rent_cost > buy_cost:
                msg = f"✅ Buying this house saves ₹{difference:,} over {years} years."
            else:
                msg = f"❗ Renting is cheaper by ₹{difference:,} over {years} years."

            flash(msg, "info")

            return render_template("index.html")

        except Exception as e:
            flash(f"Error occurred: {e}", "danger")
            return redirect(url_for("home"))

if __name__ == "__main__":
    app.run(debug=True)
