import csv
import os


class DataCollector:

    def save_sample(self, landmarks, label):

        folder = os.path.join("data", label)
        os.makedirs(folder, exist_ok=True)

        sample_count = len([
            f for f in os.listdir(folder)
            if f.endswith(".csv")
        ])

        filename = os.path.join(
            folder,
            f"sample_{sample_count + 1}.csv"
        )

        with open(filename, "w", newline="") as file:

            writer = csv.writer(file)

            for point in landmarks:
                writer.writerow([
                    point.x,
                    point.y,
                    point.z
                ])

        print(f"Saved {filename}")

    def get_sample_count(self, label):

        folder = os.path.join("data", label)

        if not os.path.exists(folder):
            return 0

        return len([
            file
            for file in os.listdir(folder)
            if file.endswith(".csv")
        ])