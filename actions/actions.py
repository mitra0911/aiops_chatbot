from typing import Any, Text, Dict, List
from rasa_sdk import Action, Tracker
from rasa_sdk.executor import CollectingDispatcher
from rasa_sdk.events import SlotSet
from rasa_sdk.events import Restarted, SessionStarted, ActionExecuted, EventType
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
import pandas as pd
import numpy as np
import os
import zipfile
import pickle
from prettytable import PrettyTable

# Global cache for models and scalers
model_cache = {}

# Configuration for S3 paths (replace with actual paths or load from config)
TRAIN_S3_PATH = "actions/AZURE_DATASET_TRAIN.xlsx"
TEST_S3_PATH = "actions/AZURE_DATASET_TEST.xlsx"

# Temporary directories
MODEL_DIR = ""
print(os.getcwd())
# Helper function to download and extract models from S3 once

class ActionRestart(Action):

  def name(self) -> Text:
      return "action_restart"

  async def run(
      self, dispatcher, tracker: Tracker, domain: Dict[Text, Any]
  ) -> List[Dict[Text, Any]]:

      dispatcher.utter_message(text="Restarting the conversation...")

      return [Restarted()]

class ActionSendExcelLink(Action):
    def name(self):
        return "action_send_excel_link"

    def run(self, dispatcher, tracker, domain):
        excel_url = "http://ec2-13-217-99-69.compute-1.amazonaws.com/excel/Predict_group_forecast.xlsx"
        message = f"Here is the link to your forecasted data: [Download Excel]({excel_url})"
        dispatcher.utter_message(text=message)
        return []


class ActionGenerateForecast(Action):
    def name(self) -> Text:
        return "action_generate_forecast"

    def run(self, dispatcher: CollectingDispatcher,
            tracker: Tracker,
            domain: Dict[Text, Any]) -> List[Dict[Text, Any]]:

        leader = tracker.get_slot("leader")
        start_month = tracker.get_slot("start_month")
        end_month = tracker.get_slot("end_month")
        format = tracker.get_slot("format")
        
        if not all([leader, start_month, end_month, format]):
            dispatcher.utter_message(text="Missing required information to generate forecast.")
            return []

        forecast_start = pd.to_datetime(f"01 {start_month} 2025", format="%d %B %Y").date()
        forecast_end = pd.to_datetime(f"01 {end_month} 2025", format="%d %B %Y").date()
        print(forecast_start)
        print(forecast_end)

        forecast_months = pd.date_range(start=forecast_start, end=forecast_end, freq='MS').strftime('%b %Y').tolist()
        month_keys = pd.date_range(start=forecast_start, end=forecast_end, freq='MS').strftime('%b').str.lower().tolist()

        # Initialize model cache if not already done
        # initialize_model_cache()

        # Download train and test files from S3
        train_df = pd.read_excel(TRAIN_S3_PATH, engine='openpyxl')
        test_df = pd.read_excel(TEST_S3_PATH, engine='openpyxl')

        # Filter by leader
        train_df = train_df[train_df["ExComm Leader"] == leader]
        test_df = test_df[test_df["ExComm Leader"] == leader]
        
        id_cols = ['ExComm Leader', 'Sector', 'Cloud Vendor']
        train_months = [col for col in train_df.columns if col not in id_cols]
        
        forecast_results = []

        for keys, group in train_df.groupby(id_cols):
            leader_val, sector, vendor = keys
            model_filename = f"actions/{leader}_{sector}_{vendor}_lstm_model.h5".replace(" ", "_")
            scaler_filename = f"actions/{leader}_{sector}_{vendor}_scaler.pkl".replace(" ", "_")
           
            train_values = group[train_months].values.flatten()
            train_dates = pd.to_datetime(train_months, format='%b %Y', errors='coerce')
            training_cutoff = forecast_start - pd.DateOffset(months=1)
            mask = (train_dates >= pd.to_datetime('2022-01-01')) & (train_dates <= training_cutoff)
            filtered_values = train_values[mask]

            if len(filtered_values) < 12:
                continue

            with open(scaler_filename, 'rb') as f:
                scaler = pickle.load(f)

            scaled_data = scaler.transform(filtered_values.reshape(-1, 1))

            X, y = [], []
            for i in range(3, len(scaled_data)):
                X.append(scaled_data[i-3:i])
                y.append(scaled_data[i])
            X, y = np.array(X), np.array(y)

            model = load_model(model_filename)
            model.fit(X, y, epochs=10, verbose=0)

            last_sequence = scaled_data[-3:]
            predictions = []
            current_input = last_sequence.copy()
            for _ in range(len(forecast_months)):
                pred = model.predict(current_input.reshape(1, 3, 1), verbose=0)
                predictions.append(pred[0][0])
                current_input = np.append(current_input[1:], pred, axis=0)

            y_pred = scaler.inverse_transform(np.array(predictions).reshape(-1, 1)).flatten()

            result = {'ExComm Leader': leader_val, 'Sector': sector, 'Cloud Vendor': vendor}
            actual_row = train_df[
                (train_df['ExComm Leader'] == leader_val) &
                (train_df['Sector'] == sector) &
                (train_df['Cloud Vendor'] == vendor)
            ]

            for key, month, pred_val in zip(month_keys, forecast_months, y_pred):
                actual_val = actual_row.iloc[0][month] if not actual_row.empty and month in actual_row.columns else None
                result[f"actual_{key}"] = actual_val
                result[f"predicted_{key}"] = pred_val

            forecast_results.append(result)

            # Full timeline for plotting
            full_months = pd.date_range(start='2022-01-01', end=forecast_end, freq='MS').strftime('%b %Y').tolist()

            # Actual values from Jan 2022 to forecast_end
            actual_values_full = []
            for m in full_months:
                val = actual_row.iloc[0][m] if not actual_row.empty and m in actual_row.columns else np.nan
                actual_values_full.append(val)

            # Predicted values aligned to forecast months, padded with NaN before forecast_start
            predicted_values_full = []
            for m in full_months:
                if m in forecast_months:
                    idx = forecast_months.index(m)
                    predicted_values_full.append(y_pred[idx])
                else:
                    predicted_values_full.append(np.nan)

            # Plotting
            plt.figure(figsize=(12, 6))
            plt.plot(full_months, actual_values_full, marker='o', label='Actual (from Jan 2022)', color='green')
            plt.plot(full_months, predicted_values_full, marker='o', label='Forecasted', color='blue')
            plt.title(f"{leader} | {sector} | {vendor}", fontsize=14)
            plt.xlabel("Month", fontsize=12)
            plt.ylabel("Cost (USD)", fontsize=12)
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.xticks(rotation=45)
            filename = f"actions/comparison_plots_lstm/{leader}_{sector}_{vendor}_Jan2022_to_{forecast_months[-1].replace(' ', '_')}_LSTM.png".replace(" ", "_")
            plt.savefig(filename)
            plt.close()

        print(forecast_results)
        forecast_df = pd.DataFrame(forecast_results)
        forecast_df.to_excel("actions/Predict_group_forecast.xlsx", index=False)
    
        if forecast_results:
            columns = ['ExComm Leader', 'Sector', 'Cloud Vendor']
            for key in month_keys:
                # columns.append(f'actual_{key}')
                columns.append(f'predicted_{key}')
            table = PrettyTable()
            table.field_names = ['Index'] + columns

            for idx, row in enumerate(forecast_results):
                table.add_row([idx] + [row.get(col, '') for col in columns])

            dispatcher.utter_message(text=f"```\n{table}\n```")
        else:
            dispatcher.utter_message(text="No forecast could be generated with the available data.")

        return []