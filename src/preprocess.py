import os
import pandas as pd
from sklearn.model_selection import train_test_split

def create_dataset_csv(dataset_root='leapGestRecog'):
    records = []
    for subject_folder in sorted(os.listdir(dataset_root)):
        subject_path = os.path.join(dataset_root, subject_folder)
        if not os.path.isdir(subject_path):
            continue
        # gesture label folders
        for gesture_name in sorted(os.listdir(subject_path)):
            gesture_path = os.path.join(subject_path, gesture_name)
            if not os.path.isdir(gesture_path):
                continue
            label = gesture_name  # Use gesture_name as the label
            for fname in os.listdir(gesture_path):
                if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    fpath = os.path.join(gesture_path, fname)
                    records.append({'path': fpath, 'label': label})
    df = pd.DataFrame(records)
    train_df, test_df = train_test_split(df, test_size=0.2, stratify=df['label'], random_state=42)
    train_df.to_csv('train.csv', index=False)
    test_df.to_csv('test.csv', index=False)
    print(f"Created train.csv and test.csv with {len(train_df)}, {len(test_df)} records.")

if __name__ == "__main__":
    create_dataset_csv('leapGestRecog')
