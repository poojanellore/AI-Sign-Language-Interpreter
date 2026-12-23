import csv
import os


class DataCollector:

    def __init__(self, data_dir="data"):
        self.data_dir = data_dir

    def save_sample(self, landmarks, label):

        label = label.upper()
        folder = os.path.join(self.data_dir, label)
        os.makedirs(folder, exist_ok=True)

        sample_count = self.get_sample_count(label)
        number = sample_count + 1
        filename = os.path.join(folder, f"sample_{number}.csv")

        # Do not overwrite an existing sample if numbering has gaps.
        while os.path.exists(filename):
            number += 1
            filename = os.path.join(folder, f"sample_{number}.csv")

        with open(filename, "w", newline="") as file:

            writer = csv.writer(file)

            for point in landmarks:
                writer.writerow([
                    point.x,
                    point.y,
                    point.z
                ])

        print(f"Saved {filename}")
        return filename

    def get_sample_count(self, label):

        folder = os.path.join(self.data_dir, label.upper())

        if not os.path.exists(folder):
            return 0

        return len([
            file
            for file in os.listdir(folder)
            if file.endswith(".csv")
        ])
