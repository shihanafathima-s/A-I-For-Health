import os
import argparse
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

# Bandpass filter parameters
LOW = 0.17
HIGH = 0.4

def bandpass_filter(signal, fs):
    nyq = 0.5 * fs
    b, a = butter(4, [LOW / nyq, HIGH / nyq], btype='band')
    return filtfilt(b, a, signal)

def read_signal_file(file_path):
    """
    Read flow, thoracic, or SpO2 signals robustly.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    df = pd.read_csv(file_path, sep=None, engine='python', comment="#", on_bad_lines='skip')
    df = df.iloc[:, :2]  # keep only first 2 columns
    df.columns = ["timestamp", "value"]
    df["value"] = pd.to_numeric(df["value"], errors='coerce')
    df = df.dropna(subset=["value"])
    return df

def read_events_file(file_path):
    """
    Read flow_events.csv robustly.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    df = pd.read_csv(file_path, sep=None, engine='python', comment="#", on_bad_lines='skip')
    df = df.iloc[:, :3]
    df.columns = ['start', 'end', 'event']
    df['start'] = pd.to_datetime(df['start'])
    df['end'] = pd.to_datetime(df['end'])
    return df

def process_participant(path, fs=32, window_sec=30):
    """
    Process one participant folder and return windowed features with labels.
    """
    # File paths
    nasal_file = os.path.join(path, "flow.txt")
    thoracic_file = os.path.join(path, "thoracic.txt")
    spo2_file = os.path.join(path, "spo2.txt")
    events_file = os.path.join(path, "flow_events.csv")

    # Read all signals
    nasal = read_signal_file(nasal_file)
    thoracic = read_signal_file(thoracic_file)
    spo2 = read_signal_file(spo2_file)
    events = read_events_file(events_file)

    # Filter nasal & thoracic signals
    nasal_signal = bandpass_filter(nasal["value"].values, fs)
    thoracic_signal = bandpass_filter(thoracic["value"].values, fs)
    spo2_signal = spo2["value"].values

    # Windowing
    window_size = window_sec * fs
    step = window_size // 2

    data = []

    for start in range(0, len(nasal_signal) - window_size, step):
        end = start + window_size
        window_nasal = nasal_signal[start:end]
        window_thor = thoracic_signal[start:end]
        window_spo2 = spo2_signal[start:end]

        timestamp_start = pd.to_datetime(nasal["timestamp"].iloc[start])
        timestamp_end = pd.to_datetime(nasal["timestamp"].iloc[end - 1])

        label = "Normal"
        for _, event in events.iterrows():
            overlap = min(timestamp_end, event["end"]) - max(timestamp_start, event["start"])
            if overlap.total_seconds() > 15:
                label = event["event"]
                break

        features = np.concatenate([window_nasal, window_thor, window_spo2])
        data.append(np.append(features, label))

    return data

def main(in_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    all_data = []

    participants = [p for p in os.listdir(in_dir) if os.path.isdir(os.path.join(in_dir, p))]
    for participant in participants:
        path = os.path.join(in_dir, participant)
        print(f"Processing participant: {participant}")
        participant_data = process_participant(path)
        all_data.extend(participant_data)

    num_features = len(all_data[0]) - 1
    feature_columns = [f"f{i+1}" for i in range(num_features)]
    columns = feature_columns + ["label"]

    df = pd.DataFrame(all_data, columns=columns)
    df.to_csv(os.path.join(out_dir, "breathing_dataset.csv"), index=False)
    print(f"Dataset saved to {os.path.join(out_dir, 'breathing_dataset.csv')}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create breathing dataset including SpO2")
    parser.add_argument("-in_dir", required=True, help="Input directory with participant folders")
    parser.add_argument("-out_dir", required=True, help="Output directory to save CSV")
    args = parser.parse_args()
    main(args.in_dir, args.out_dir)