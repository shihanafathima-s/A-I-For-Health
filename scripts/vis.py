import os
import argparse
import pandas as pd
import matplotlib.pyplot as plt

def load_signal(file_path, col_name):
    df = pd.read_csv(file_path)
    df.columns = ["timestamp", col_name]
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df.set_index("timestamp", inplace=True)
    return df

def main(participant_path):

    participant_name = os.path.basename(participant_path)
    os.makedirs("Visualizations", exist_ok=True)

    nasal = load_signal(os.path.join(participant_path, "nasal_airflow.txt"), "nasal")
    thoracic = load_signal(os.path.join(participant_path, "thoracic_movement.txt"), "thoracic")
    spo2 = load_signal(os.path.join(participant_path, "spo2.txt"), "spo2")

    events = pd.read_csv(os.path.join(participant_path, "flow_events.csv"))
    events["start"] = pd.to_datetime(events["start"])
    events["end"] = pd.to_datetime(events["end"])

    fig, axs = plt.subplots(3, 1, figsize=(15, 10), sharex=True)

    axs[0].plot(nasal.index, nasal["nasal"])
    axs[0].set_title("Nasal Airflow")

    axs[1].plot(thoracic.index, thoracic["thoracic"])
    axs[1].set_title("Thoracic Movement")

    axs[2].plot(spo2.index, spo2["spo2"])
    axs[2].set_title("SpO2")

    for _, row in events.iterrows():
        for ax in axs:
            ax.axvspan(row["start"], row["end"], color="red", alpha=0.3)

    plt.tight_layout()
    save_path = f"Visualizations/{participant_name}_visualization.pdf"
    plt.savefig(save_path)
    print(f"Saved to {save_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-name", required=True)
    args = parser.parse_args()
    main(args.name)